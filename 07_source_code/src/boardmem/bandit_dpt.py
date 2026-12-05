"""G3-BANDIT: the BoardMem DPT recipe applied to the DPT bandit (unchanged hyper-parameters; only the token features and
the number of outputs follow the environment).

Recipe (as `dpt.DPTConfig` / `darkroom_dpt.DRConfig`): set-structured transformer, memories as an unordered set + query
token LAST, d_model 128, 4 layers, 4 heads, d_ff 256, AdamW lr 3e-4, weight decay 1e-4, batch 256, 20,000 steps,
warm-up 500 + cosine, grad clip 1.0, random visible-context size 0..K per example (the newest k memories are visible),
label = the arm with the highest current mean (the soft "uniform over optimal actions" label is one-hot here).
Variants: "stationary" (one regime per history) and "nonstationary" (with prob. 0.5 the means change from A to B at a
random split; label from B). Memory token: one-hot arm (5), reward, age = (t_max - t) / K, flag 0. Query token: flag 1
(a bandit has one state).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import bandit_env as E


@dataclass
class BConfig:
    max_ctx: int = 100
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    steps: int = 20_000
    variant: str = "stationary"
    seed: int = 0


IN_DIM = E.NA + 3


def sample_batch(cfg: BConfig, rng: np.random.Generator, size: int):
    K = cfg.max_ctx
    A = np.zeros((size, K), np.int64); R = np.zeros((size, K), np.float32); AGE = np.zeros((size, K), np.float32)
    Y = np.zeros(size, np.int64)
    n_valid = rng.integers(0, K + 1, size=size)
    for b in range(size):
        means = [rng.uniform(0, 1, E.NA) for _ in range(2)]
        p = E.rollin_probs(rng)
        if cfg.variant == "nonstationary" and rng.random() < 0.5:
            split = int(rng.integers(1, K)) if K > 1 else 1
            mem = E.generate(means, [0, 1], [split, K - split], p, rng); g = 1
        else:
            mem = E.generate(means, [0], [K], p, rng); g = 0
        A[b], R[b] = mem["a"], mem["r"]
        AGE[b] = (K - 1 - mem["t"]) / K
        Y[b] = int(np.argmax(means[g]))
    return A, R, AGE, Y, n_valid


def build_model(cfg: BConfig):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BSet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(IN_DIM, cfg.d_model)
            layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=0.0, batch_first=True,
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
            self.out = nn.Linear(cfg.d_model, E.NA)

        def forward(self, A, R, AGE, n_valid=None):
            Bsz, K = A.shape
            mem = torch.cat([F.one_hot(A, E.NA).float(), R[..., None], AGE[..., None],
                             torch.zeros(Bsz, K, 1, device=A.device)], -1)
            q = torch.zeros(Bsz, 1, IN_DIM, device=A.device); q[:, 0, -1] = 1.0
            x = torch.cat([mem, q], 1)
            pad = None
            if n_valid is not None and K > 0:
                pos = torch.arange(K, device=x.device)[None, :]
                pad = torch.cat([pos < (K - n_valid[:, None]), torch.zeros(Bsz, 1, dtype=torch.bool, device=x.device)], 1)
            h = self.enc(self.inp(x), src_key_padding_mask=pad)
            return self.out(h[:, -1])

    return BSet()


def ckpt_path(cfg: BConfig, out_dir: Path) -> tuple[Path, Path]:
    stem = f"bdpt_{cfg.variant}_K{cfg.max_ctx}_seed{cfg.seed}"
    return out_dir / f"{stem}.pt", out_dir / f"{stem}_resume.pt"


def train(cfg: BConfig, out_dir: Path, log_every: int = 500, ckpt_every: int = 1000) -> Path:
    import torch
    import torch.nn.functional as Fn
    out_dir.mkdir(parents=True, exist_ok=True)
    final, resume = ckpt_path(cfg, out_dir)
    if final.exists():
        print(f"[skip] {final.name}", flush=True); return final
    torch.manual_seed(cfg.seed); rng = np.random.default_rng([cfg.seed, 11])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps))))
    start, log, t0 = 0, [], time.time()
    if resume.exists():
        st = torch.load(resume, map_location=device, weights_only=False)
        assert st["cfg"] == asdict(cfg), "resume file has a different config"
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, log = st["step"], st["log"]; rng.bit_generator.state = st["np_rng"]; torch.set_rng_state(st["torch_rng"])
        print(f"[resume] step {start}", flush=True)
    T = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=device)
    for step in range(start, cfg.steps):
        A, R, AGE, Y, nv = sample_batch(cfg, rng, cfg.batch_size)
        logits = model(T(A), T(R, torch.float32), T(AGE, torch.float32), T(nv))
        loss = Fn.cross_entropy(logits, T(Y))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % log_every == 0 or step == cfg.steps - 1:
            acc = float((logits.argmax(-1) == T(Y)).float().mean())
            log.append({"step": step, "loss": float(loss.detach()), "acc": acc, "elapsed_s": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
        if (step + 1) % ckpt_every == 0 and step + 1 < cfg.steps:
            tmp = resume.with_suffix(".tmp")
            torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step + 1, "log": log, "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, tmp)
            tmp.replace(resume)
    tmp = final.with_suffix(".tmp")
    torch.save({"cfg": asdict(cfg), "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "log": log,
                "device": device}, tmp); tmp.replace(final)
    resume.unlink(missing_ok=True)
    return final


class BAgent:
    """Frozen bandit DPT: memory subset -> arm probabilities; greedy arm = argmax (ties -> lowest arm).
    Memories are fed sorted by t, truncated to the last max_ctx; ages relative to the newest memory of the FULL history
    (as in training, where the visible memories are the newest k)."""

    def __init__(self, ckpt, device: str | None = None):
        import torch
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.cfg = BConfig(**blob["cfg"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(self.cfg); self.model.load_state_dict(blob["state_dict"]); self.model.to(self.device).eval()

    def probs(self, mem: dict, subsets: list, chunk: int = 16384) -> np.ndarray:
        import torch
        out = np.zeros((len(subsets), E.NA), np.float32)
        tmax = int(mem["t"].max()) if len(mem["t"]) else 0
        K = self.cfg.max_ctx
        by_k = {}
        for i, sub in enumerate(subsets):
            idx = sorted((int(j) for j in sub), key=lambda j: int(mem["t"][j]))[-K:]
            by_k.setdefault(len(idx), []).append((i, idx))
        T = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=self.device)
        with torch.no_grad():
            for k, items in by_k.items():
                rows = np.array([i for i, _ in items])
                I = np.array([idx for _, idx in items], np.int64).reshape(len(items), k)
                A, R = mem["a"][I], mem["r"][I].astype(np.float32)
                AGE = ((tmax - mem["t"][I]) / K).astype(np.float32)
                step = min(chunk, max(256, int(16e6 // (k + 1) ** 2)))          # bounded attention memory
                ps = []
                for c in range(0, len(items), step):
                    sl = slice(c, c + step)
                    ps.append(torch.softmax(self.model(T(A[sl]), T(R[sl], torch.float32), T(AGE[sl], torch.float32)), -1).cpu().numpy())
                out[rows] = np.concatenate(ps)
        return out

    def choose(self, mem: dict, subsets: list) -> tuple[np.ndarray, np.ndarray]:
        """(greedy arm per subset, probability of that arm)."""
        p = self.probs(mem, subsets)
        a = p.argmax(1)
        return a, p[np.arange(len(a)), a]
