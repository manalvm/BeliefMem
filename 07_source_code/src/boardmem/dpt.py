"""Decision-Pretrained Transformer (DPT) backbone for BoardMem (roadmap Phase 3).

Follows our reading of Lee et al. (NeurIPS 2023): a transformer receives a query state and an
in-context dataset of transitions and is trained by supervised learning to predict an optimal
action for the query state. Implementation choices (to be checked against the official code,
github.com/jon--lee/decision-pretrained-transformer, in Phase 0 -- marked [VERIFY]):
* sequence = [query token, m_1, ..., m_k] in observation order, causal self-attention; the output
  at position j predicts the optimal action given the first j memories (all context sizes are
  trained at once);
* memory token = one-hot(s) + one-hot(a) + r + one-hot(s2) + age; query token = one-hot(query)
  plus a query flag;
* label = uniform distribution over the optimal action set A*(query) of the CURRENT regime
  (finite-horizon optimum, goal-reaching objective) -- ties are frequent because of overshoot.
Variants: "stationary" (single-regime histories) and "nonstationary" (DPT-NS baseline: with prob.
0.5 the history mixes layouts A then B at a random split; labels from the final layout).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from smart_dice import generate_layout_family

from .env import GOAL_REACHING_REWARDS, Regime, generate_history
from .planning import greedy_policy

COUNTS = {30: (3, 3), 50: (5, 5), 100: (8, 8)}
TRAIN_SEED_OFFSET = 100_000  # disjoint from val (200_000) and test (300_000)


@dataclass
class DPTConfig:
    n: int = 30
    max_ctx: int = 32
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    steps: int = 20_000
    n_train_boards: int = 4000
    slip_levels: tuple = (0.0, 0.1, 0.2)
    variant: str = "stationary"  # or "nonstationary"
    seed: int = 0
    # "set" (default): memories as an unordered set + query token LAST (attends to all memories);
    #   memory features include the nominal target square s+a and a "not-a-plain-landing" flag.
    #   Chosen after the pilot G2 check: the "causal" variant (query first, ordered prefix, DPT-style
    #   multi-position loss) learned a context-free policy (J_full == J_empty) after 4k steps.
    # "causal": original DPT-style layout, kept for reproducibility of that negative check.
    arch: str = "set"
    # Probability that the training query state is drawn from the squares s of the VALID context
    # memories (otherwise uniform). Increases the fraction of examples where context is informative.
    query_from_context: float = 0.5


def optimal_action_sets(P: np.ndarray, horizon: int) -> np.ndarray:
    """Binary mask A*[s, a-1] of optimal chosen dice (finite-horizon, goal-reaching)."""
    from .env import step_reward_vector
    n = P.shape[0] - 1
    _, V = greedy_policy(P, horizon)
    r = step_reward_vector(n)
    Q = P[:, 1:, :] @ (r + V)
    mask = np.isclose(Q, Q.max(axis=1, keepdims=True), atol=1e-9)
    mask[0] = mask[n] = False
    return mask


# ------------------------------------------------------------------ data
def make_task_pool(cfg: DPTConfig, rng: np.random.Generator):
    s, l = COUNTS[cfg.n]
    pool = []
    for i in range(cfg.n_train_boards):
        seed = TRAIN_SEED_OFFSET + i
        fam = generate_layout_family(cfg.n, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
        p = float(rng.choice(cfg.slip_levels))
        A, B = Regime(fam[0], p), Regime(fam[1], p)
        pool.append((A, B, optimal_action_sets(A.P, 4 * cfg.n), optimal_action_sets(B.P, 4 * cfg.n)))
    return pool


def sample_batch(pool, cfg: DPTConfig, rng: np.random.Generator, size: int):
    """Returns S, A, R, S2, AGE (size, K), query states, soft labels and n_valid (number of most-recent
    memories that are visible; all K for the causal arch)."""
    n, K = cfg.n, cfg.max_ctx
    S = np.zeros((size, K), np.int64); A_ = np.zeros((size, K), np.int64)
    S2 = np.zeros((size, K), np.int64); R = np.zeros((size, K), np.float32); AGE = np.zeros((size, K), np.float32)
    Qs = np.zeros(size, np.int64)
    Y = np.zeros((size, 6), np.float32)
    n_valid = rng.integers(0, K + 1, size=size) if cfg.arch == "set" else np.full(size, K)
    for b in range(size):
        A, Bl, maskA, maskB = pool[int(rng.integers(len(pool)))]
        if cfg.variant == "nonstationary" and rng.random() < 0.5:
            split = int(rng.integers(1, K))
            bank = generate_history([A, Bl], [split, K - split], rng)
            mask = maskB
        else:
            bank = generate_history([A], [K], rng)
            mask = maskA
        S[b], A_[b], S2[b], R[b] = bank.s, bank.a, bank.s2, bank.r
        AGE[b] = (bank.t.max() - bank.t) / (4 * n)
        k = int(n_valid[b])
        if k > 0 and rng.random() < cfg.query_from_context:
            Qs[b] = int(bank.s[K - k + int(rng.integers(k))])  # a square seen in the visible context
        else:
            Qs[b] = int(rng.integers(1, n))
        m = mask[Qs[b]].astype(np.float32)
        Y[b] = m / m.sum()
    return S, A_, R, S2, AGE, Qs, Y, n_valid


# ------------------------------------------------------------------ model
def build_model(cfg: DPTConfig):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    n = cfg.n

    if cfg.arch == "causal":
        in_dim = 2 * (n + 1) + 7 + 2 + 1  # s, s2 one-hots; a one-hot; r, age; query flag

        class DPTCausal(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(in_dim, cfg.d_model)
                self.pos = nn.Embedding(cfg.max_ctx + 1, cfg.d_model)
                layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=0.0, batch_first=True,
                                                   norm_first=True)
                self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
                self.out = nn.Linear(cfg.d_model, 6)

            def tokens(self, S, A, R, S2, AGE, Qs):
                Bsz, K = S.shape
                dev = self.inp.weight.device
                x = torch.zeros(Bsz, K + 1, in_dim, device=dev)
                ar = torch.arange(Bsz, device=dev)
                x[ar, 0, Qs] = 1.0
                x[:, 0, -1] = 1.0  # query flag
                for j in range(K):
                    x[ar, j + 1, S[:, j]] = 1.0
                    x[ar, j + 1, (n + 1) + S2[:, j]] = 1.0
                    x[ar, j + 1, 2 * (n + 1) + A[:, j]] = 1.0
                    x[:, j + 1, 2 * (n + 1) + 7] = R[:, j]
                    x[:, j + 1, 2 * (n + 1) + 8] = AGE[:, j]
                return x

            def forward(self, S, A, R, S2, AGE, Qs, n_valid=None):
                x = self.tokens(S, A, R, S2, AGE, Qs)
                L = x.shape[1]
                h = self.inp(x) + self.pos(torch.arange(L, device=x.device))[None]
                mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
                return self.out(self.enc(h, mask=mask))  # (B, K+1, 6): position j uses first j memories

        return DPTCausal()

    if cfg.arch != "set":
        raise ValueError(cfg.arch)
    mem_dim = (n + 1) + 7 + (n + 2) + (n + 1) + 3  # s, a, target x=s+a (N+1 = overshoot), s2, r, age, jump flag
    in_dim = mem_dim + 1  # + query flag

    class DPTSet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(in_dim, cfg.d_model)
            layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=0.0, batch_first=True,
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
            self.out = nn.Linear(cfg.d_model, 6)

        def tokens(self, S, A, R, S2, AGE, Qs):
            Bsz, K = S.shape
            X = torch.clamp(S + A, max=n + 1)
            jump = ((S2 != X) & (X <= n)).float()
            mem = torch.cat([F.one_hot(S, n + 1), F.one_hot(A, 7), F.one_hot(X, n + 2), F.one_hot(S2, n + 1),
                             R[..., None], AGE[..., None], jump[..., None],
                             torch.zeros(Bsz, K, 1, device=S.device)], -1).float()
            q = torch.zeros(Bsz, 1, in_dim, device=S.device)
            q[:, 0, :n + 1] = F.one_hot(Qs, n + 1).float()
            q[:, 0, -1] = 1.0
            return torch.cat([mem, q], 1)  # memories first, query LAST

        def forward(self, S, A, R, S2, AGE, Qs, n_valid=None):
            """n_valid[b] = number of valid (most recent, right-aligned) memories; None = all valid."""
            x = self.tokens(S, A, R, S2, AGE, Qs)
            Bsz, L, _ = x.shape
            K = L - 1
            pad = None
            if n_valid is not None and K > 0:
                pos = torch.arange(K, device=x.device)[None, :]
                pad = torch.cat([pos < (K - n_valid[:, None]), torch.zeros(Bsz, 1, dtype=torch.bool, device=x.device)], 1)
            h = self.enc(self.inp(x), src_key_padding_mask=pad)
            return self.out(h[:, -1:])  # (B, 1, 6): prediction for the query

    return DPTSet()


def _atomic_save(obj, path: Path) -> None:
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)  # atomic rename: a crash never leaves a half-written checkpoint


def checkpoint_paths(cfg: DPTConfig, out_dir: Path) -> tuple[Path, Path]:
    stem = f"dpt_{cfg.variant}_N{cfg.n}_seed{cfg.seed}"
    return out_dir / f"{stem}.pt", out_dir / f"{stem}_resume.pt"


def train_dpt(cfg: DPTConfig, out_dir: Path, device: str | None = None, log_every: int = 500,
              ckpt_every: int = 1000, _stop_after: int | None = None) -> Path:
    """Train with periodic, atomic, exactly-resumable checkpoints.

    * final model  -> dpt_<variant>_N<n>_seed<seed>.pt   (if it exists, training is skipped)
    * resume state -> dpt_<variant>_N<n>_seed<seed>_resume.pt, written every `ckpt_every` steps:
      model, optimizer, LR scheduler, step, log, NumPy and torch RNG states. Re-running the same call
      after a disconnect continues from the last checkpoint and reproduces an uninterrupted run.
    `_stop_after` simulates a crash (tests only)."""
    import torch
    out_dir.mkdir(parents=True, exist_ok=True)
    final, resume = checkpoint_paths(cfg, out_dir)
    if final.exists():
        print(f"[skip] {final.name} already trained", flush=True)
        return final
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    pool = make_task_pool(cfg, rng)  # deterministic from cfg.seed; rebuilt identically on resume
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps))))
    start, log = 0, []
    if resume.exists():
        st = torch.load(resume, map_location=device, weights_only=False)
        if st["cfg"] != asdict(cfg):
            raise ValueError(f"{resume} was created with a different config; delete it to restart")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, log = st["step"], st["log"]
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        if device.startswith("cuda") and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[resume] {resume.name} at step {start}", flush=True)

    def save_resume(step_done: int):
        _atomic_save({"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(),
                      "sched": sched.state_dict(), "step": step_done, "log": log,
                      "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None}, resume)

    for step in range(start, cfg.steps):
        if _stop_after is not None and step >= _stop_after:
            raise KeyboardInterrupt("simulated disconnect")
        S, A, R, S2, AGE, Qs, Y, nv = sample_batch(pool, cfg, rng, cfg.batch_size)
        t = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=device)
        n_valid = t(nv) if cfg.arch == "set" else None
        logits = model(t(S), t(A), t(R, torch.float32), t(S2), t(AGE, torch.float32), t(Qs), n_valid)
        logp = torch.log_softmax(logits, -1)
        loss = -(t(Y, torch.float32)[:, None, :] * logp).sum(-1).mean()  # all context sizes 0..K
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % log_every == 0 or step == cfg.steps - 1:
            with torch.no_grad():
                acc = (t(Y, torch.float32).gather(1, logits[:, -1].argmax(-1, keepdim=True)) > 0).float().mean().item()
            log.append({"step": step, "loss": loss.item(), "acc_full_ctx": acc, "elapsed_s": time.time() - t0})
            print(log[-1], flush=True)
        if (step + 1) % ckpt_every == 0 and step + 1 < cfg.steps:
            save_resume(step + 1)
    _atomic_save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "log": log}, final)
    resume.unlink(missing_ok=True)
    return final


# ------------------------------------------------------------------ frozen agent
class DPTAgent:
    """Frozen DPT as a memory -> stationary greedy policy map (deterministic, argmax; ties ->
    lowest die). Memories are fed in observation order (sorted by t), truncated to max_ctx."""

    def __init__(self, ckpt: str | Path, device: str | None = None):
        import torch
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg_d = blob["cfg"]
        cfg_d["slip_levels"] = tuple(cfg_d["slip_levels"])
        cfg_d.setdefault("arch", "causal")  # checkpoints written before the arch field existed
        cfg_d.setdefault("query_from_context", 0.0)
        self.cfg = DPTConfig(**cfg_d)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(self.cfg).to(self.device)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.n = self.cfg.n

    def key(self, mem, idx) -> tuple:
        return tuple(sorted(int(i) for i in idx))

    def action_logits(self, mem, idx) -> np.ndarray:
        import torch
        idx = sorted(int(i) for i in idx)
        idx = sorted(idx, key=lambda i: int(mem["t"][i]))[-self.cfg.max_ctx:]
        n, k = self.n, len(idx)
        q = np.arange(1, n)
        reps = len(q)
        S = np.tile(mem["s"][idx], (reps, 1)) if k else np.zeros((reps, 0), np.int64)
        A = np.tile(mem["a"][idx], (reps, 1)) if k else np.zeros((reps, 0), np.int64)
        S2 = np.tile(mem["s2"][idx], (reps, 1)) if k else np.zeros((reps, 0), np.int64)
        R = np.tile(mem["r"][idx], (reps, 1)).astype(np.float32) if k else np.zeros((reps, 0), np.float32)
        if k:
            tt = mem["t"][idx]
            AGE = np.tile((tt.max() - tt) / (4 * n), (reps, 1)).astype(np.float32)
        else:
            AGE = np.zeros((reps, 0), np.float32)
        t = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=self.device)
        with torch.no_grad():
            logits = self.model(t(S), t(A), t(R, torch.float32), t(S2), t(AGE, torch.float32), t(q))[:, -1]
        out = np.zeros((n + 1, 6))
        out[1:n] = logits.cpu().numpy()
        return out

    def logits_many(self, mem, subsets: list, chunk: int = 8192) -> np.ndarray:
        """Batched action logits for many subsets: array (len(subsets), n + 1, 6); rows 0 and n are 0.
        Subsets are grouped by context length; every (subset, query square) pair is one sequence."""
        import torch
        n = self.n
        q = np.arange(1, n)
        out = np.zeros((len(subsets), n + 1, 6), dtype=np.float32)
        ordered = [sorted(sorted(int(i) for i in sub), key=lambda i: int(mem["t"][i]))[-self.cfg.max_ctx:]
                   for sub in subsets]
        by_len: dict[int, list[int]] = {}
        for j, o in enumerate(ordered):
            by_len.setdefault(len(o), []).append(j)
        t = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=self.device)
        per = len(q)
        for k, js in by_len.items():
            step = max(1, chunk // per)
            for c in range(0, len(js), step):
                part = js[c:c + step]
                idx = np.array([ordered[j] for j in part], dtype=np.int64).reshape(len(part), k)
                rep = lambda a: np.repeat(a, per, axis=0)
                S, A, S2 = rep(mem["s"][idx]), rep(mem["a"][idx]), rep(mem["s2"][idx])
                R = rep(mem["r"][idx]).astype(np.float32)
                if k:
                    tt = mem["t"][idx]
                    AGE = rep((tt.max(1, keepdims=True) - tt) / (4 * n)).astype(np.float32)
                else:
                    AGE = np.zeros((len(part) * per, 0), np.float32)
                Q = np.tile(q, len(part))
                with torch.no_grad():
                    lg = self.model(t(S), t(A), t(R, torch.float32), t(S2), t(AGE, torch.float32), t(Q))[:, -1]
                out[part, 1:n] = lg.cpu().numpy().reshape(len(part), per, 6)
        return out

    def policies(self, mem, subsets: list, chunk: int = 8192) -> list[np.ndarray]:
        """Batched version of `policy` for many subsets at once (argmax, ties -> lowest die)."""
        lg = self.logits_many(mem, subsets, chunk)
        out = []
        for j in range(len(subsets)):
            pi = np.zeros(self.n + 1, dtype=np.int64)
            pi[1:self.n] = lg[j, 1:self.n].argmax(-1) + 1
            out.append(pi)
        return out

    def policy(self, mem, idx) -> np.ndarray:
        lg = self.action_logits(mem, idx)
        pi = np.argmax(lg, axis=1) + 1
        pi[0] = 0
        pi[self.n] = 0
        return pi
