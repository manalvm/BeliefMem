"""Frozen agents that act from a memory of transitions.

`BayesPlanner` (the non-neural pilot agent, roadmap Phase 2) knows the public game structure
(board size N, number of jumps, the +-1 slip model and p) but not the layout. For every interior
square x in {2..N-1} it maintains a posterior over the square's *destination* y (y = x means "plain
square"; y != x means a snake/ladder to y), with prior
    P(y = x) = 1 - q,  P(y) = q / (N - 3) for every other y in {2..N-1},  q = #jumps / (N - 2).
A memory (s, a, s2) is explained by the slip candidates x_d = s + a + d; its likelihood for the
hypothesis "destination of x_d is y" is  w_d 1[s2 = y] + sum_{d' != d} w_d' pred(s2 | x_d'),
where pred is the current posterior-predictive of the other candidate squares (mean-field,
3 sweeps). The agent plans with finite-horizon value iteration on the posterior-mean kernel.
At p = 0 every observation is conclusive and the agent infers the exact jump map of every square
it has evidence about. It is time-agnostic (stale and fresh memories count equally), so memory
selection fully determines its beliefs. It is an *information reference* agent, not a competitor
to learned managers.
"""

from __future__ import annotations

import numpy as np

from .env import DELTAS, N_ACTIONS, slip_weights
from .planning import greedy_policy


class BayesPlanner:
    def __init__(self, n: int, n_jumps: int, p: float, horizon: int | None = None, sweeps: int = 3):
        self.n, self.p = n, p
        self.q = n_jumps / max(1, n - 2)
        self.horizon = horizon or 4 * n
        self.sweeps = sweeps if p > 0 else 1
        self.W = slip_weights(p)
        prior = np.zeros((n + 1, n + 1))
        for x in range(2, n):
            prior[x, 2:n] = self.q / (n - 3)
            prior[x, x] = 1.0 - self.q
        self.prior = prior
        # landing-square index tables: X[s, a, k] = s + a + d_k (clipped info handled in kernel)
        self._policy_cache: dict[bytes, np.ndarray] = {}

    # --------------------------------------------------------------- inference
    def posterior(self, s: np.ndarray, a: np.ndarray, s2: np.ndarray) -> np.ndarray:
        n = self.n
        post = self.prior.copy()
        obs = []
        for si, ai, ti in zip(s.tolist(), a.tolist(), s2.tolist()):
            cands = []
            for k, d in enumerate(DELTAS):
                w = self.W[ai - 1, k]
                if w > 0:
                    cands.append((w, si + ai + d))
            obs.append((si, ti, cands))
        if not obs:
            return post

        def pred(x, si, ti, P):
            if x > n:
                return 1.0 if ti == si else 0.0
            if x == n:
                return 1.0 if ti == n else 0.0
            return P[x, ti]

        for _ in range(self.sweeps):
            logpost = np.where(self.prior > 0, np.log(np.maximum(self.prior, 1e-300)), -np.inf)
            touched = set()
            for si, ti, cands in obs:
                for j, (w, x) in enumerate(cands):
                    if not 2 <= x <= n - 1:
                        continue
                    c = sum(w2 * pred(x2, si, ti, post) for jj, (w2, x2) in enumerate(cands) if jj != j)
                    lik = np.full(n + 1, c)
                    if 2 <= ti <= n - 1:
                        lik[ti] += w
                    if lik[2:n].max() <= 0:
                        continue
                    with np.errstate(divide="ignore"):
                        logpost[x] += np.log(lik)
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

    # --------------------------------------------------------------- planning
    def kernel(self, post: np.ndarray) -> np.ndarray:
        n = self.n
        P = np.zeros((n + 1, N_ACTIONS + 1, n + 1))
        for s in range(1, n):
            for a in range(1, N_ACTIONS + 1):
                for k, d in enumerate(DELTAS):
                    w = self.W[a - 1, k]
                    if w <= 0:
                        continue
                    x = s + a + d
                    if x > n:
                        P[s, a, s] += w
                    elif x == n:
                        P[s, a, n] += w
                    else:
                        P[s, a] += w * post[x]
        P[n, :, n] = 1.0
        return P

    def key(self, mem: dict[str, np.ndarray], idx) -> bytes:
        idx = np.asarray(list(idx), dtype=np.int64)
        post = self.posterior(mem["s"][idx], mem["a"][idx], mem["s2"][idx])
        return np.round(post[2:self.n], 9).tobytes()

    def policy_from_key(self, k: bytes) -> np.ndarray:
        pi = self._policy_cache.get(k)
        if pi is None:
            post = self.prior.copy()
            post[2:self.n] = np.frombuffer(k, dtype=np.float64).reshape(self.n - 2, self.n + 1)
            pi, _ = greedy_policy(self.kernel(post), self.horizon)
            self._policy_cache[k] = pi
        return pi

    def policy(self, mem: dict[str, np.ndarray], idx) -> np.ndarray:
        return self.policy_from_key(self.key(mem, idx))

    def map_jumps(self, mem: dict[str, np.ndarray], idx) -> dict[int, int]:
        """Most probable destination per square (for inspection/tests)."""
        idx = np.asarray(list(idx), dtype=np.int64)
        post = self.posterior(mem["s"][idx], mem["a"][idx], mem["s2"][idx])
        out = {}
        for x in range(2, self.n):
            y = int(np.argmax(post[x]))
            if y != x and post[x, y] > post[x, x]:
                out[x] = y
        return out
