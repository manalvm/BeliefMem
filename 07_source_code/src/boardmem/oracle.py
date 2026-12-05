"""Memory-subset oracles (proposal §8.4) for a frozen agent.

Mathematical oracle:  M* = argmax_{M subset H, |M| <= B} J(M)   (J = exact expected return).
Computational oracles: exact enumeration (small H), greedy forward selection, beam search.
Signed utility labels: cardinality-restricted Banzhaf-style marginal values (proposal §8.6).

`J` is evaluated in the TRUE current regime (privileged simulator access) -- oracles are
upper-bound references and label generators, never deployable methods.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .planning import evaluate_policy


class SubsetEvaluator:
    """Exact J(M) for a frozen agent whose policy depends on M only through `agent.key`."""

    def __init__(self, agent, mem: dict[str, np.ndarray], P_true: np.ndarray, horizon: int):
        self.agent, self.mem, self.P, self.horizon = agent, mem, P_true, horizon
        self._cache: dict[tuple, tuple[float, float]] = {}
        self.n_calls = 0

    def value(self, idx) -> float:
        return self.value_and_success(idx)[0]

    def value_and_success(self, idx) -> tuple[float, float]:
        self.n_calls += 1
        k = self.agent.key(self.mem, list(idx))
        out = self._cache.get(k)
        if out is None:
            pi = self.agent.policy(self.mem, list(idx))  # any frozen agent: memory -> stationary policy
            out = evaluate_policy(self.P, pi, self.horizon)
            self._cache[k] = out
        return out

    def values(self, subsets: list) -> list[float]:
        """Batched J for many subsets; uses agent.policies(...) when the agent supports batching."""
        keys = [self.agent.key(self.mem, list(sub)) for sub in subsets]
        self.n_calls += len(subsets)
        miss = {}
        for k, sub in zip(keys, subsets):
            if k not in self._cache and k not in miss:
                miss[k] = list(sub)
        if miss:
            if hasattr(self.agent, "policies"):
                pis = self.agent.policies(self.mem, list(miss.values()))
            else:
                pis = [self.agent.policy(self.mem, sub) for sub in miss.values()]
            for k, pi in zip(miss, pis):
                self._cache[k] = evaluate_policy(self.P, pi, self.horizon)
        return [self._cache[k][0] for k in keys]

    def policy(self, idx) -> np.ndarray:
        return self.agent.policy(self.mem, list(idx))


def exact_oracle(ev: SubsetEvaluator, cands: list[int], B: int) -> tuple[float, tuple[int, ...]]:
    """Exhaustive search over all subsets of size <= B (ties -> fewest items, then lexicographic)."""
    best, best_set = ev.value(()), ()
    for k in range(1, min(B, len(cands)) + 1):
        combs = list(combinations(cands, k))
        for comb, v in zip(combs, ev.values(combs)):
            if v > best + 1e-12:
                best, best_set = v, comb
    return best, best_set


def greedy_oracle(ev: SubsetEvaluator, cands: list[int], B: int) -> tuple[float, tuple[int, ...], list]:
    """Forward selection by marginal gain; returns the best prefix (size <= B) and the trace of
    marginal gains (for ranking labels)."""
    chosen: list[int] = []
    cur = ev.value(())
    best, best_set = cur, ()
    trace = []
    remaining = list(cands)
    for _ in range(min(B, len(cands))):
        vals = ev.values([tuple(chosen + [c]) for c in remaining])
        gains = [(v - cur, c) for v, c in zip(vals, remaining)]
        g, c = max(gains, key=lambda x: (x[0], -x[1]))
        trace.append({c2: g2 for g2, c2 in gains})
        chosen.append(c)
        remaining.remove(c)
        cur += g
        if cur > best + 1e-12:
            best, best_set = cur, tuple(chosen)
    return best, best_set, trace


def beam_oracle(ev: SubsetEvaluator, cands: list[int], B: int, width: int = 4) -> tuple[float, tuple[int, ...]]:
    beam = [((), ev.value(()))]
    best, best_set = beam[0][1], ()
    for _ in range(min(B, len(cands))):
        keys = []
        for subset, _v in beam:
            for c in cands:
                if c in subset:
                    continue
                key = tuple(sorted(subset + (c,)))
                if key not in keys:
                    keys.append(key)
        if not keys:
            break
        expanded = dict(zip(keys, ev.values(keys)))
        beam = sorted(expanded.items(), key=lambda kv: -kv[1])[:width]
        if beam[0][1] > best + 1e-12:
            best, best_set = beam[0][1], beam[0][0]
    return best, best_set


def random_baseline(ev: SubsetEvaluator, cands: list[int], B: int, n_samples: int,
                    rng: np.random.Generator) -> float:
    if len(cands) <= B:
        return ev.value(tuple(cands))
    subs = [tuple(rng.choice(cands, size=B, replace=False)) for _ in range(n_samples)]
    return float(np.mean(ev.values(subs)))


def banzhaf_utilities(ev: SubsetEvaluator, cands: list[int], B: int, n_samples: int,
                      rng: np.random.Generator) -> dict[int, float]:
    """u_B(e) = E_{S subset H\\{e}, |S| = B-1}[J(S + e) - J(S)], Monte-Carlo over S
    (J itself is exact, so the only noise is the subset sampling)."""
    out = {}
    for e in cands:
        others = [c for c in cands if c != e]
        k = min(B - 1, len(others))
        Ss = [tuple(rng.choice(others, size=k, replace=False)) if k > 0 else () for _ in range(n_samples)]
        with_e = ev.values([S + (e,) for S in Ss])
        without = ev.values(Ss)
        out[e] = float(np.mean(np.array(with_e) - np.array(without)))
    return out
