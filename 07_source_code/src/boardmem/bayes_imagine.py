"""C5-B1 (pre-registered validation): change-aware Bayesian IMAGINE with risk-aware selection.

MODEL-BASED SELECTION, not learned memory management: the manager reconstructs a posterior over the current board
from the OBSERVABLE history only, imagines the return of the frozen DPT's policy induced by every candidate memory set
under posterior board samples, and keeps the candidate with the best (risk-adjusted) imagined return, falling back to
the default rule unless the gain exceeds a threshold.

Observable-only inputs: history arrays (s, a, r, s2, t), board size N and the public number of jumps (as for the C1
BayesPlanner). The slip level p is NOT given: it is estimated from the history (fraction of +-1 landings among plain
moves). Change-awareness: each observation's log-likelihood is tempered by w = exp(-age / tau) (age = steps before the
newest observation); tau = inf reproduces the time-agnostic C1 BayesPlanner posterior exactly.
"""

from __future__ import annotations

import numpy as np

from .agents import BayesPlanner
from .env import DELTAS, kernel_from_successors, successor_table_from_jumps
from .manager import PUBLIC_KEYS
from .planning import evaluate_policy


def _arrays(mem):
    if set(mem) - set(PUBLIC_KEYS):
        raise ValueError(f"Bayesian IMAGINE may only see public memory fields, got {sorted(mem)}")
    return tuple(np.asarray(mem[k]).astype(np.int64) for k in ("s", "a", "s2", "t"))


def estimate_slip(mem: dict, n: int, cap: float = 0.3) -> float:
    """p_hat = share of +-1 landings among non-overshoot moves that landed within +-1 of the intended square."""
    s, a, s2, _ = _arrays(mem)
    x = s + a
    ok = (x + 1 <= n - 1) & (x - 1 >= 2) & (np.abs(s2 - x) <= 1)
    if ok.sum() == 0:
        return 0.0
    return float(min(cap, np.mean(s2[ok] != x[ok])))


def weighted_posterior(bp: BayesPlanner, s, a, s2, w) -> np.ndarray:
    """BayesPlanner.posterior with each observation's log-likelihood multiplied by w_i (w = 1 -> identical)."""
    n = bp.n
    post = bp.prior.copy()
    obs = []
    for si, ai, ti, wi in zip(s.tolist(), a.tolist(), s2.tolist(), np.asarray(w, float).tolist()):
        cands = [(bp.W[ai - 1, k], si + ai + d) for k, d in enumerate(DELTAS) if bp.W[ai - 1, k] > 0]
        obs.append((si, ti, cands, wi))
    if not obs:
        return post

    def pred(x, si, ti, P):
        if x > n:
            return 1.0 if ti == si else 0.0
        if x == n:
            return 1.0 if ti == n else 0.0
        return P[x, ti]

    for _ in range(bp.sweeps):
        logpost = np.where(bp.prior > 0, np.log(np.maximum(bp.prior, 1e-300)), -np.inf)
        touched = set()
        for si, ti, cands, wi in obs:
            for j, (wgt, x) in enumerate(cands):
                if not 2 <= x <= n - 1:
                    continue
                c = sum(w2 * pred(x2, si, ti, post) for jj, (w2, x2) in enumerate(cands) if jj != j)
                lik = np.full(n + 1, c)
                if 2 <= ti <= n - 1:
                    lik[ti] += wgt
                if lik[2:n].max() <= 0:
                    continue
                with np.errstate(divide="ignore"):
                    logpost[x] += wi * np.log(lik)
                touched.add(x)
        new = post.copy()
        for x in touched:
            row = logpost[x, 2:n]
            if not np.isfinite(row).any():
                continue
            e = np.exp(row - row[np.isfinite(row)].max())
            e[~np.isfinite(row)] = 0.0
            new[x, :] = 0.0
            new[x, 2:n] = e / e.sum()
        post = new
    return post


def posterior_board_samples(mem: dict, n: int, n_jumps: int, tau: float, n_samples: int, rng) -> tuple[list, float]:
    """Kernels of `n_samples` boards sampled from the (mean-field) change-aware posterior, with estimated slip."""
    s, a, s2, t = _arrays(mem)
    p_hat = estimate_slip(mem, n)
    bp = BayesPlanner(n, n_jumps, p_hat)
    age = (t.max() - t).astype(float) if len(t) else np.zeros(0)
    w = np.ones_like(age) if not np.isfinite(tau) else np.exp(-age / tau)
    post = weighted_posterior(bp, s, a, s2, w)
    kernels = []
    for _ in range(n_samples):
        jumps = {}
        for x in range(2, n):
            y = int(rng.choice(n + 1, p=post[x] / post[x].sum()))
            if y != x:
                jumps[x] = y
        kernels.append(kernel_from_successors(successor_table_from_jumps(n, jumps), p_hat))
    return kernels, p_hat


def imagined_stats(kernels: list, policies: list, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) over posterior samples of the imagined return of every candidate policy."""
    J = np.array([[evaluate_policy(P, pi, horizon)[0] for P in kernels] for pi in policies])
    return J.mean(1), J.std(1)
