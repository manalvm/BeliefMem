"""Experiment C step 0: imagined teachers (observable information only). See C_TEACHER_TEST.md.

batched_values : exact return of one deterministic policy under K sampled kernels at once
imagined_beam  : beam search over the whole history scored by an imagined objective (mean or CVaR over samples)
"""

from __future__ import annotations

import numpy as np

from .env import step_reward_vector


def batched_values(Ks: np.ndarray, pi: np.ndarray, horizon: int, start: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Ks: (K, n+1, 7, n+1) kernels; pi: (n+1,) actions. Same semantics as planning.evaluate_policy, vectorised."""
    K, n1 = Ks.shape[0], Ks.shape[1]
    n = n1 - 1
    r = step_reward_vector(n)
    idx = np.arange(1, n)
    Ppi = np.zeros((K, n1, n1))
    Ppi[:, idx] = Ks[:, idx, pi[idx], :]
    Ppi[:, n, n] = 1.0
    rpi = Ppi @ r
    rpi[:, n] = 0.0
    d = np.zeros((K, n1)); d[:, start] = 1.0
    J = np.zeros(K)
    for _ in range(horizon):
        J += (d * rpi).sum(1)
        d = np.einsum("ks,kst->kt", d, Ppi)
    return J, d[:, n]


def cvar(x: np.ndarray, level: float = 0.2) -> float:
    k = max(1, int(np.ceil(level * len(x))))
    return float(np.sort(x)[:k].mean())


class ImaginedEvaluator:
    """Caches DPT policies and imagined sample returns of memory subsets."""

    def __init__(self, agent, mem, Ks: np.ndarray, horizon: int):
        self.agent, self.mem, self.Ks, self.T = agent, mem, Ks, horizon
        self.cache: dict[tuple, np.ndarray] = {}

    def samples(self, sets: list[tuple]) -> list[np.ndarray]:
        miss = [s for s in dict.fromkeys(sets) if s not in self.cache]
        if miss:
            pols = self.agent.policies(self.mem, [list(s) for s in miss])
            for s, pi in zip(miss, pols):
                self.cache[s] = batched_values(self.Ks, pi, self.T)[0]
        return [self.cache[s] for s in sets]


def imagined_beam(ev: ImaginedEvaluator, cands: list[int], B_list, objective, width: int = 4) -> dict:
    """Beam search over subsets of `cands` (sizes 1..max(B_list)); returns {B: best set of size <= B} under
    `objective(sample_returns) -> float`. The beam at depth k does not depend on B, so one search serves all B."""
    Bmax = max(B_list)
    beam: list[tuple] = [()]
    best = {B: (-np.inf, ()) for B in B_list}
    for depth in range(1, Bmax + 1):
        new = sorted({tuple(sorted(s + (c,))) for s in beam for c in cands if c not in s})
        if not new:
            break
        scores = [objective(x) for x in ev.samples(new)]
        order = np.argsort(scores)[::-1][:width]
        beam = [new[i] for i in order]
        top_score, top_set = scores[order[0]], new[order[0]]
        for B in B_list:
            if depth <= B and top_score > best[B][0] + 1e-12:
                best[B] = (top_score, top_set)
    return {B: v[1] for B, v in best.items()}
