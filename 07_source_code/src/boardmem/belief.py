"""Experiment C Stage 0: beliefs about the CURRENT board from an observable (possibly stale) history.

Every belief exposes `samples(M) -> int array (M, N+1)` of destination vectors b (b[x] = x: plain; b[x] = y: jump x->y)
for x in 2..N-1. Methods (see C_BELIEF_STAGE0.md): point (P), legacy factorized BayesPlanner (R), Bayes with a shared
change-robust likelihood under a factorized prior (B-fact) or a layout-valid prior (B-valid), learned marginals sampled
factorized (L-fact) or layout-valid (L-valid), and the true board (O, evaluation only).
Only public history fields are read (enforced by `_arrays`).
"""

from __future__ import annotations

import numpy as np

from .env import DELTAS, slip_weights
from .manager import PUBLIC_KEYS

N_LADDERS = N_SNAKES = 3


def _arrays(mem):
    if set(mem) - set(PUBLIC_KEYS):
        raise ValueError(f"beliefs may only see public memory fields, got {sorted(mem)}")
    return tuple(np.asarray(mem[k]).astype(np.int64) for k in ("s", "a", "s2", "t"))


def board_vector(board, n: int) -> np.ndarray:
    b = np.arange(n + 1)
    for src, dst in {**board.ladders, **board.snakes}.items():
        b[src] = dst
    return b


def is_valid_layout(b: np.ndarray, n: int) -> bool:
    src = [x for x in range(2, n) if b[x] != x]
    lad = [x for x in src if b[x] > x]
    sna = [x for x in src if b[x] < x]
    ends = src + [int(b[x]) for x in src]
    return len(lad) == N_LADDERS and len(sna) == N_SNAKES and len(set(ends)) == len(ends) and all(2 <= e <= n - 1 for e in ends)


# ----------------------------------------------------------------------------- shared change-robust likelihood
class RobustLikelihood:
    """log L(H | b) = sum_i log[(1 - rho_i) sum_d w_d 1[s2_i = succ_b(s_i, a_i + d)] + rho_i / N]."""

    def __init__(self, mem: dict, n: int, p_hat: float, tau: float):
        s, a, s2, t = _arrays(mem)
        self.n, self.s, self.s2 = n, s, s2
        W = slip_weights(p_hat)
        self.X = np.stack([s + a + d for d in DELTAS], 1)                  # intended squares (m, 3)
        self.Wt = np.stack([W[a - 1, k] for k in range(len(DELTAS))], 1)  # (m, 3)
        age = (t.max() - t).astype(float) if len(t) else np.zeros(0)
        self.rho = np.zeros_like(age) if not np.isfinite(tau) else 1.0 - np.exp(-age / tau)
        self.touched = sorted({int(x) for x in self.X[self.Wt > 0].ravel() if 2 <= x <= n - 1})

    def loglik(self, b: np.ndarray) -> float:
        n, X = self.n, self.X
        succ = np.where(X > n, self.s[:, None], np.where(X == n, n, b[np.clip(X, 0, n)]))
        hit = (self.Wt * (succ == self.s2[:, None])).sum(1)
        return float(np.log((1 - self.rho) * hit + self.rho / n + 1e-300).sum())


def jump_evidence_pairs(mem: dict, n: int) -> list[tuple[int, int]]:
    s, a, s2, _ = _arrays(mem)
    x = s + a
    out = set()
    for xi, yi, si in zip(x.tolist(), s2.tolist(), s.tolist()):
        if 2 <= xi <= n - 1 and 2 <= yi <= n - 1 and abs(yi - xi) > 1 and yi != si:
            out.add((xi, yi))
    return sorted(out)


# ----------------------------------------------------------------------------- MCMC samplers
def _valid_pairs(free: list[int], kind: str) -> list[tuple[int, int]]:
    """(source, destination) pairs on free squares; ladder: dst > src; snake: dst < src."""
    out = []
    for i in free:
        for j in free:
            if (kind == "ladder" and j > i) or (kind == "snake" and j < i):
                out.append((i, j))
    return out


def mh_valid(logtarget, n: int, evidence: list[tuple[int, int]], rng, n_samples: int = 200, burn: int = 600,
             thin: int = 5) -> np.ndarray:
    """Metropolis-Hastings over layout-valid boards (3 ladders, 3 snakes, distinct endpoints in 2..n-1).
    Move: re-place one jump; proposal = 0.5 uniform over valid pairs + 0.5 uniform over valid evidence pairs."""
    squares = list(range(2, n))
    jumps: list[tuple[str, int, int]] = []
    used: set[int] = set()
    ev_l = [(x, y) for x, y in evidence if y > x]
    ev_s = [(x, y) for x, y in evidence if y < x]
    for kind, ev, cnt in (("ladder", ev_l, N_LADDERS), ("snake", ev_s, N_SNAKES)):   # greedy init from evidence
        for x, y in ev[::-1]:
            if sum(k == kind for k, _, _ in jumps) < cnt and x not in used and y not in used:
                jumps.append((kind, x, y)); used.update((x, y))
        while sum(k == kind for k, _, _ in jumps) < cnt:
            free = [q for q in squares if q not in used]
            x, y = _valid_pairs(free, kind)[int(rng.integers(len(_valid_pairs(free, kind))))]
            jumps.append((kind, x, y)); used.update((x, y))

    def vec(js):
        b = np.arange(n + 1)
        for _, x, y in js:
            b[x] = y
        return b

    def q_prob(pair, V, E):
        return (0.5 / len(V) + (0.5 / len(E) if pair in E else 0.0)) if E else 1.0 / len(V)

    cur = vec(jumps); cur_lt = logtarget(cur)
    out = []
    total = burn + n_samples * thin
    for it in range(total):
        j = int(rng.integers(len(jumps)))
        kind, ox, oy = jumps[j]
        others = {q for k, (_, x, y) in enumerate(jumps) if k != j for q in (x, y)}
        free = [q for q in squares if q not in others]
        V = _valid_pairs(free, kind)
        Vs = set(V)
        E = [p for p in (ev_l if kind == "ladder" else ev_s) if p in Vs]
        if E and rng.random() < 0.5:
            new = E[int(rng.integers(len(E)))]
        else:
            new = V[int(rng.integers(len(V)))]
        if new != (ox, oy):
            prop = list(jumps); prop[j] = (kind, *new)
            b = vec(prop); lt = logtarget(b)
            Es = set(E)
            log_acc = lt - cur_lt + np.log(q_prob((ox, oy), V, Es)) - np.log(q_prob(new, V, Es))
            if np.log(rng.random()) < log_acc:
                jumps, cur, cur_lt = prop, b, lt
        if it >= burn and (it - burn) % thin == thin - 1:
            out.append(cur.copy())
    return np.array(out)


def mh_factorized(lik: RobustLikelihood, n: int, evidence, rng, q_jump: float = 6 / 28, n_samples: int = 200,
                  burn: int = 600, thin: int = 5) -> np.ndarray:
    """Single-site MH on touched squares under an independent per-square prior (jump w.p. q_jump, uniform destination);
    untouched squares are drawn from the prior for every sample."""
    squares = list(range(2, n))
    logp_plain, logp_jump = np.log(1 - q_jump), np.log(q_jump / (n - 3))
    prior = lambda b, x: logp_plain if b[x] == x else logp_jump
    T = lik.touched
    ev_by_x: dict[int, list[int]] = {}
    for x, y in evidence:
        ev_by_x.setdefault(x, []).append(y)
    cur = np.arange(n + 1)
    for x, ys in ev_by_x.items():
        cur[x] = ys[-1]
    cur_ll = lik.loglik(cur)
    out = []
    total = burn + n_samples * thin
    for it in range(total):
        if T:
            x = T[int(rng.integers(len(T)))]
            opts = [y for y in squares if y != x]
            E = ev_by_x.get(x, [])
            if E and rng.random() < 0.5:
                y = E[int(rng.integers(len(E)))]
            elif rng.random() < 0.5:
                y = x
            else:
                y = opts[int(rng.integers(len(opts)))]
            if y != cur[x]:
                def q(yy):  # proposal probability of moving square x to yy (independent of the current value)
                    pe = (0.5 / len(E) * E.count(yy)) if E else 0.0
                    rest = 0.5 if E else 1.0
                    return pe + rest * (0.5 if yy == x else 0.5 / len(opts))
                b = cur.copy(); b[x] = y
                ll = lik.loglik(b)
                la = ll + prior(b, x) - cur_ll - prior(cur, x) + np.log(q(cur[x])) - np.log(q(y))
                if np.log(rng.random()) < la:
                    cur, cur_ll = b, ll
        if it >= burn and (it - burn) % thin == thin - 1:
            b = cur.copy()
            for x in squares:
                if x not in T:
                    if rng.random() < q_jump:
                        b[x] = [y for y in squares if y != x][int(rng.integers(n - 3))]
            out.append(b)
    return np.array(out)


def sample_factorized_marginals(marg: np.ndarray, n: int, rng, n_samples: int = 200) -> np.ndarray:
    """marg: (n+1, n+1) rows x = 2..n-1 give P(destination = y), y in 2..n-1 (y = x plain)."""
    out = np.tile(np.arange(n + 1), (n_samples, 1))
    for x in range(2, n):
        p = marg[x, 2:n] / marg[x, 2:n].sum()
        out[:, x] = 2 + rng.choice(n - 2, size=n_samples, p=p)
    return out


def marginals_from_samples(S: np.ndarray, n: int, alpha: float = 0.5) -> np.ndarray:
    M = np.zeros((n + 1, n + 1))
    for x in range(2, n):
        c = np.bincount(S[:, x], minlength=n + 1)[2:n].astype(float) + alpha
        M[x, 2:n] = c / c.sum()
    return M


# ----------------------------------------------------------------------------- learned belief model
def memory_tokens(mem: dict, n: int) -> np.ndarray:
    """(m, F) observable per-memory features."""
    s, a, s2, t = _arrays(mem)
    m = len(s)
    x = s + a
    F = np.zeros((m, (n + 1) + 6 + (n + 1) + (n + 2) + 5), np.float32)
    F[np.arange(m), s] = 1
    o = n + 1
    F[np.arange(m), o + a - 1] = 1; o += 6
    F[np.arange(m), o + s2] = 1; o += n + 1
    F[np.arange(m), o + np.minimum(x, n + 1)] = 1; o += n + 2
    age = (t.max() - t) / (4 * n) if m else np.zeros(0)
    over = (x > n) & (s2 == s)
    off = ~over & (np.abs(s2 - x) > 1) & (s2 != n)
    newer = np.array([np.any((x == x[i]) & (t > t[i]) & (s2 != s2[i])) for i in range(m)])
    older = np.array([np.any((x == x[i]) & (t < t[i]) & (s2 != s2[i])) for i in range(m)])
    F[:, o:o + 5] = np.stack([age, over, off, newer, older], 1)
    return F


def build_belief_net(n: int, d: int = 64, heads: int = 4, layers: int = 2, residual: bool = False):
    import torch
    import torch.nn as nn

    nsq = n - 2
    fin = (n + 1) + 6 + (n + 1) + (n + 2) + 5

    class BeliefNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(fin, d)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, batch_first=True), layers)
            self.q = nn.Parameter(torch.randn(nsq, d) * 0.1)
            self.prior_in = nn.Linear(nsq, d) if residual else None
            self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 2 * d, 0.0, batch_first=True), layers)
            self.out = nn.Linear(d, nsq)
            self.slip = nn.Linear(d, 3)
            self.residual = residual

        def forward(self, mem_tok, pad_mask, prior_logm=None):
            h = self.enc(self.inp(mem_tok), src_key_padding_mask=pad_mask)
            q = self.q[None].expand(mem_tok.shape[0], -1, -1)
            if self.residual:
                q = q + self.prior_in(prior_logm)
            z = self.dec(q, h, memory_key_padding_mask=pad_mask)
            logits = self.out(z)                                      # (B, nsq squares, nsq destinations)
            if self.residual:
                logits = logits + prior_logm
            pooled = (h * (~pad_mask)[..., None]).sum(1) / (~pad_mask).sum(1, keepdim=True).clamp(min=1)
            return logits, self.slip(pooled)

    return BeliefNet()


def learned_marginals(net, mem: dict, n: int, prior_logm: np.ndarray | None = None) -> np.ndarray:
    import torch
    tok = torch.as_tensor(memory_tokens(mem, n))[None]
    pad = torch.zeros(1, tok.shape[1], dtype=torch.bool)
    pl = torch.as_tensor(prior_logm[None], dtype=torch.float32) if prior_logm is not None else None
    with torch.no_grad():
        lg, _ = net(tok, pad, pl)
    P = torch.softmax(lg[0], -1).numpy()
    M = np.zeros((n + 1, n + 1))
    M[2:n, 2:n] = P
    return M


def legacy_log_marginals(mem: dict, n: int, n_jumps: int = 6, tau: float = 16.0) -> np.ndarray:
    """(n-2, n-2) log of the legacy factorized BayesPlanner posterior (Bayesian IMAGINE's belief); rows/cols = 2..n-1."""
    from .agents import BayesPlanner
    from .bayes_imagine import estimate_slip, weighted_posterior
    s, a, s2, t = _arrays(mem)
    bp = BayesPlanner(n, n_jumps, estimate_slip(mem, n))
    w = np.exp(-(t.max() - t) / tau) if len(t) else np.zeros(0)
    post = weighted_posterior(bp, s, a, s2, w)
    return np.log(np.maximum(post[2:n, 2:n], 1e-8)).astype(np.float32)
