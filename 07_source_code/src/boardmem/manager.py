"""C3: learned memory manager (proposal §9.2-9.3).

A small MLP / DeepSets model over per-memory features with three heads on a SHARED encoder:
  * utility head  u_hat(e | H, B)   regressed on oracle Banzhaf signed utility u_B(e)      (Huber)
  * marginal head g_hat(e | S, H)   ranked against greedy-oracle marginal gains g_k(e|S_k) (ListNet)
  * validity head v_hat(e)          classified against consistency labels v(e)            (BCE)
Selection = greedy forward selection with the marginal head, always filled to exactly B
(same budget use as every heuristic).

Variants (the C3 manipulation is ONLY lambda_v; data, steps, seeds, selection rule identical):
  "U"      utility-only            lambda_v = 0
  "UV"     utility + validity aux  lambda_v = lambda*   (selection still by g_hat)
  "UVpen"  same model as UV, selection score g_hat - lambda_p * (1 - sigmoid(v_hat))
  "V"      validity-only           only the validity loss; keep the B most-likely-valid (recency tie-break)

Leakage rule: features depend only on the PUBLIC memory arrays (s, a, r, s2, t), the board size
and the frozen agent's own outputs -- never on the regime, labels, slip level or true board.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PUBLIC_KEYS = ("s", "a", "r", "s2", "t")


# ----------------------------------------------------------------------------- features
def feature_names(n: int) -> list[str]:
    return ([f"s={i}" for i in range(n + 1)] + [f"a={i}" for i in range(1, 7)] + [f"s2={i}" for i in range(n + 1)]
            + ["disp", "overshoot_stay", "surprise", "goal", "age", "recency_rank", "log_n_sa", "freq_s2_given_sa",
               "n_distinct_s2_sa", "newer_conflict", "older_conflict", "is_latest_sa", "newer_duplicate", "n_s",
               "re_changed", "re_kl", "on_policy"])


def item_features(mem: dict, n: int, agent=None) -> np.ndarray:
    """(|H|, F) float32 features for every item of the history `mem` (all items are candidates).
    Only PUBLIC fields are read; `agent` (frozen backbone) supplies removal-effect features."""
    if set(mem) - set(PUBLIC_KEYS):
        raise ValueError(f"manager features may only see public memory fields, got {sorted(mem)}")
    s, a, s2, t = (np.asarray(mem[k]).astype(np.int64) for k in ("s", "a", "s2", "t"))
    m = len(s)
    X = np.zeros((m, len(feature_names(n))), dtype=np.float32)
    X[np.arange(m), s] = 1
    X[np.arange(m), n + 1 + a - 1] = 1
    X[np.arange(m), n + 7 + s2] = 1
    o = 2 * n + 8
    plain = s + a
    X[:, o + 0] = (s2 - plain) / n
    X[:, o + 1] = (plain > n) & (s2 == s)                                          # stayed after overshoot
    X[:, o + 2] = (np.abs(s2 - plain) > 1) & ~((plain > n) & (s2 == s))             # cannot be a +-1 slip
    X[:, o + 3] = s2 == n
    X[:, o + 4] = (t.max() - t) / (4 * n)
    order = np.argsort(-t, kind="stable")
    rank = np.empty(m); rank[order] = np.arange(m)
    X[:, o + 5] = rank / max(m - 1, 1)
    for i in range(m):
        same = (s == s[i]) & (a == a[i])
        X[i, o + 6] = np.log1p(same.sum())
        X[i, o + 7] = (same & (s2 == s2[i])).sum() / same.sum()
        X[i, o + 8] = len(set(s2[same].tolist())) / 3.0
        X[i, o + 9] = np.any(same & (t > t[i]) & (s2 != s2[i]))
        X[i, o + 10] = np.any(same & (t < t[i]) & (s2 != s2[i]))
        X[i, o + 11] = not np.any(same & (t > t[i]))
        X[i, o + 12] = np.any(same & (t > t[i]) & (s2 == s2[i]))
        X[i, o + 13] = (s == s[i]).sum() / m
    if agent is not None and hasattr(agent, "logits_many"):
        cands = list(range(m))
        lg = agent.logits_many(mem, [cands] + [[c for c in cands if c != i] for i in cands])
        z = lg[:, 1:n]                                                              # (m+1, n-1, 6)
        lp = z - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)) - z.max(-1, keepdims=True)
        pf = np.exp(lp[0])
        act_full = z[0].argmax(-1)
        for i in range(m):
            X[i, o + 14] = np.mean(z[i + 1].argmax(-1) != act_full)
            X[i, o + 15] = np.mean((pf * (lp[0] - lp[i + 1])).sum(-1))
            X[i, o + 16] = 1 <= s[i] < n and act_full[s[i] - 1] + 1 == a[i]
    return X


# ----------------------------------------------------------------------------- model
@dataclass
class ManagerConfig:
    variant: str = "UV"            # U | UV | V   (UVpen uses a UV model)
    n_utility_boards: int = 100
    lambda_v: float = 1.0
    lambda_u: float = 1.0
    lambda_r: float = 1.0
    d: int = 64
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 3000
    batch_boards: int = 32
    seed: int = 0
    budgets: tuple = (8, 16)
    max_greedy_steps: int = 16
    d_set: int = 0                 # C4: set-conditional relation inputs to the marginal head (0 = C3 model)
    target: str = "c3"             # "c3": Huber(u) + ListNet(greedy gains); "rank" (C4): BCE on within-board percentile rank of u


def build_manager(d_in: int, cfg: ManagerConfig):
    import torch
    import torch.nn as nn

    d = cfg.d

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, d), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(d, o))

    class Manager(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(d, d), nn.ReLU())
            self.util = mlp(2 * d + 1, 1)
            self.marg = mlp(4 * d + 1 + cfg.d_set, 1)
            self.val = nn.Linear(d, 1)

        def encode(self, X):                       # X (Bt, m, F) -> z (Bt, m, d), h (Bt, d)
            z = self.enc(X)
            return z, z.mean(1)

        def utility(self, z, h, B):                # (Bt, m)
            Bf = torch.full(z.shape[:2] + (1,), B / 16.0, device=z.device)
            return self.util(torch.cat([z, h[:, None].expand_as(z), Bf], -1))[..., 0]

        def marginal(self, z, h, setmask, R=None):  # setmask (Bt, K, m) prefixes -> (Bt, K, m); R (Bt, K, m, d_set)
            cnt = setmask.sum(-1, keepdim=True)
            c = (setmask @ z) / cnt.clamp(min=1)    # (Bt, K, d)
            Bt, K, m = setmask.shape
            zz = z[:, None].expand(Bt, K, m, z.shape[-1])
            cc = c[:, :, None].expand_as(zz)
            hh = h[:, None, None].expand_as(zz)
            kk = (cnt / 16.0)[..., None].expand(Bt, K, m, 1)
            parts = [zz, hh, cc, zz * cc, kk] + ([R] if cfg.d_set else [])
            return self.marg(torch.cat(parts, -1))[..., 0]

        def validity(self, z):
            return self.val(z)[..., 0]

    return Manager()


# ----------------------------------------------------------------------------- training
def _stack(boards: list[dict], key: str):
    return np.stack([b[key] for b in boards])


def prepare_training_arrays(boards: list[dict], cfg: ManagerConfig) -> dict:
    """boards: dicts with X (m,F), valid (m,), and -- for utility-labelled boards -- u_<B> (m,),
    greedy_chosen (K,), greedy_gains (K, m) with NaN for already-chosen items."""
    out = {"X": _stack(boards, "X").astype(np.float32), "valid": _stack(boards, "valid").astype(np.float32)}
    if "greedy_chosen" in boards[0]:
        K = cfg.max_greedy_steps
        m = boards[0]["X"].shape[0]
        out["u"] = {B: _stack(boards, f"u_{B}").astype(np.float32) for B in cfg.budgets}
        if cfg.target == "rank":  # within-board percentile ranks (ties averaged): robust to heavy tails and scale
            from scipy.stats import rankdata
            out["u_rank"] = {B: np.stack([(rankdata(u) - 0.5) / len(u) for u in out["u"][B]]).astype(np.float32)
                             for B in cfg.budgets}
        prefix = np.zeros((len(boards), K, m), np.float32)
        gains = np.full((len(boards), K, m), np.nan, np.float32)
        for bi, b in enumerate(boards):
            ch = list(b["greedy_chosen"])[:K]
            for k in range(min(K, len(ch))):
                prefix[bi, k, ch[:k]] = 1
                gains[bi, k] = b["greedy_gains"][k]
        out["prefix"], out["gains"] = prefix, gains
        if cfg.d_set:  # set-conditional relations for every greedy prefix: R[b, k, e, f] = any_{j in S_k} pair[b, f, e, j]
            pair = np.stack([b["pair"] for b in boards]).astype(np.float32)          # (n, F, m, m)
            out["R"] = (np.einsum("bkj,bfej->bkef", prefix, pair) > 0).astype(np.float32)
    return out


def train_manager(cfg: ManagerConfig, util_boards: list[dict], valid_boards: list[dict], device: str = "cpu",
                  log_every: int = 500):
    """Deterministic (CPU) training. Returns (state_dict, log). `util_boards` carry utility labels
    (ignored for variant V); `valid_boards` carry validity labels (used when lambda_v > 0)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    d_in = valid_boards[0]["X"].shape[1] if valid_boards else util_boards[0]["X"].shape[1]
    model = build_manager(d_in, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_u = cfg.variant in ("U", "UV")
    lam_v = cfg.lambda_v if cfg.variant in ("UV", "V") else 0.0
    U = prepare_training_arrays(util_boards, cfg) if use_u else None
    Vd = prepare_training_arrays(valid_boards, ManagerConfig(budgets=())) if lam_v > 0 else None
    T = lambda x: torch.as_tensor(x, device=device)
    log = []
    model.train()
    for step in range(cfg.steps):
        loss = torch.zeros((), device=device)
        parts = {}
        if use_u:
            bi = rng.choice(len(U["X"]), size=min(cfg.batch_boards, len(U["X"])), replace=False)
            z, h = model.encode(T(U["X"][bi]))
            if cfg.target == "rank":
                lu = sum(F.binary_cross_entropy_with_logits(model.utility(z, h, B), T(U["u_rank"][B][bi]))
                         for B in cfg.budgets) / len(cfg.budgets)
            else:
                lu = sum(F.huber_loss(model.utility(z, h, B), T(U["u"][B][bi]), delta=1.0) for B in cfg.budgets) / len(cfg.budgets)
            g = T(U["gains"][bi])
            avail = ~torch.isnan(g)
            score = model.marginal(z, h, T(U["prefix"][bi]), T(U["R"][bi]) if cfg.d_set else None)
            gz = torch.nan_to_num(g, nan=0.0)
            mu = (gz * avail).sum(-1, keepdim=True) / avail.sum(-1, keepdim=True).clamp(min=1)
            sd = (((gz - mu) ** 2) * avail).sum(-1, keepdim=True) / avail.sum(-1, keepdim=True).clamp(min=1)
            tau = sd.sqrt() + 1e-3
            neg = torch.finfo(score.dtype).min / 4
            tgt = torch.softmax(torch.where(avail, gz / tau, torch.full_like(gz, neg)), -1)
            lsm = torch.log_softmax(torch.where(avail, score, torch.full_like(score, neg)), -1)
            rows = avail.any(-1)
            lr_ = -(tgt * torch.where(avail, lsm, torch.zeros_like(lsm))).sum(-1)[rows].mean()
            loss = loss + cfg.lambda_u * lu + cfg.lambda_r * lr_
            parts.update(L_util=float(lu.detach()), L_rank=float(lr_.detach()))
        if lam_v > 0:
            bj = rng.choice(len(Vd["X"]), size=min(cfg.batch_boards, len(Vd["X"])), replace=False)
            zv, _ = model.encode(T(Vd["X"][bj]))
            lv = F.binary_cross_entropy_with_logits(model.validity(zv), T(Vd["valid"][bj]))
            loss = loss + lam_v * lv
            parts["L_valid"] = float(lv.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == cfg.steps - 1:
            log.append({"step": step, "loss": float(loss.detach()), **parts})
    model.eval()
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, log


# ----------------------------------------------------------------------------- selection
class TrainedManager:
    def __init__(self, blob: dict):
        import torch
        cfgd = dict(blob["cfg"]); cfgd["budgets"] = tuple(cfgd["budgets"])
        self.cfg = ManagerConfig(**cfgd)
        self.model = build_manager(blob["d_in"], self.cfg)
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.torch = torch

    def select(self, X: np.ndarray, t: np.ndarray, B: int, rule: str = "greedy", lambda_p: float = 0.0,
               pair: np.ndarray | None = None, mu: float = 0.0) -> list[int]:
        """rule: 'greedy' (marginal head), 'greedy_pen' (minus lambda_p * P(invalid)), 'validity'
        (top-B by P(valid), recency tie-break), 'greedy_div' (C4: minus mu * redundancy with the selected
        set, redundancy = same observed jump or same (s, a); needs `pair`). Models with d_set > 0 need `pair`.
        Always returns exactly min(B, |H|) distinct indices."""
        torch = self.torch
        m = X.shape[0]
        B = min(B, m)
        rec = (np.asarray(t) - np.min(t)) / max(1, np.ptp(t)) * 1e-6
        d_set = self.cfg.d_set
        if (d_set or rule == "greedy_div") and pair is None:
            raise ValueError("this model / rule needs the pair relations of the history")
        with torch.no_grad():
            z, h = self.model.encode(torch.as_tensor(X[None], dtype=torch.float32))
            pv = torch.sigmoid(self.model.validity(z))[0].numpy()
            if rule == "validity":
                return [int(i) for i in np.argsort(-(pv + rec), kind="stable")[:B]]
            if rule == "pointwise":  # C4: top-B by the utility head (independent scoring)
                su = self.model.utility(z, h, B)[0].numpy().astype(np.float64)
                return [int(i) for i in np.argsort(-(su + rec), kind="stable")[:B]]
            chosen: list[int] = []
            for _ in range(B):
                mask = np.zeros((1, 1, m), np.float32); mask[0, 0, chosen] = 1
                Rk = None
                if d_set or rule == "greedy_div":
                    from .structure import set_features
                    Rnp = set_features(pair, chosen)
                    Rk = torch.as_tensor(Rnp[None, None]) if d_set else None
                sc = self.model.marginal(z, h, torch.as_tensor(mask), Rk)[0, 0].numpy().astype(np.float64)
                if rule == "greedy_pen":
                    sc = sc - lambda_p * (1 - pv)
                if rule == "greedy_div":
                    sc = sc - mu * np.maximum(Rnp[:, 0], Rnp[:, 1])
                sc = sc + rec
                sc[chosen] = -np.inf
                chosen.append(int(np.argmax(sc)))
        return chosen


def save_manager(path, cfg: ManagerConfig, d_in: int, state_dict, log) -> None:
    import os

    import torch
    tmp = str(path) + ".tmp"
    torch.save({"cfg": asdict(cfg), "d_in": d_in, "state_dict": state_dict, "log": log}, tmp)
    os.replace(tmp, path)


def load_manager(path) -> TrainedManager:
    import torch
    return TrainedManager(torch.load(path, map_location="cpu", weights_only=False))
