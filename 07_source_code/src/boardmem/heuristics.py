"""Deployable (causal) memory-selection heuristics. Each takes ONLY the public memory arrays
(s, a, r, s2, t), the candidate indices and the budget B -- never regime ids, labels or the true
board -- and returns exactly min(B, |H|) indices."""

from __future__ import annotations

import numpy as np

from .env import DELTAS, slip_weights


def _recency_order(mem, cands):
    return sorted(cands, key=lambda i: -int(mem["t"][i]))


def fifo(mem, cands, B, **_):
    """Most recent B (= sliding window under strict retention)."""
    return _recency_order(mem, cands)[:B]


def dedup_latest(mem, cands, B, **_):
    """Newest observation per (s, a) first (by recency), then the remaining items by recency."""
    seen, first, rest = set(), [], []
    for i in _recency_order(mem, cands):
        key = (int(mem["s"][i]), int(mem["a"][i]))
        (rest if key in seen else first).append(i)
        seen.add(key)
    return (first + rest)[:B]


def _plain_landings(s, a, n, p):
    W = slip_weights(p)[a - 1]
    out = set()
    for k, d in enumerate(DELTAS):
        if W[k] > 0:
            x = s + a + d
            out.add(s if x > n else x)
    return out


def jump_priority(mem, cands, B, n=None, p=0.0, **_):
    """Items whose outcome cannot be explained by a plain board (i.e. reveal a snake/ladder)
    first, deduplicated per (s, a) and ordered by recency; then dedup_latest order.
    Uses only public structure (board size n and the slip model)."""
    order = dedup_latest(mem, cands, len(cands))
    surprising = [i for i in order
                  if int(mem["s2"][i]) not in _plain_landings(int(mem["s"][i]), int(mem["a"][i]), n, p)]
    rest = [i for i in order if i not in set(surprising)]
    return (surprising + rest)[:B]


def removal_effect(mem, cands, B, agent=None, **_):
    """Inspired by downstream-aware selection (Li et al. 2026; NOT their method): reference
    policy = agent with the full history; effect(e) = number of squares whose action changes
    when e alone is removed. Keep the B largest effects (recency tie-break). Uses only the
    agent's own outputs."""
    full = agent.policy(mem, cands)
    effects = []
    for i in cands:
        pol = agent.policy(mem, [c for c in cands if c != i])
        effects.append((int(np.sum(pol != full)), int(mem["t"][i]), i))
    effects.sort(key=lambda x: (-x[0], -x[1]))
    return [i for _, _, i in effects[:B]]


HEURISTICS = {
    "fifo": fifo,
    "dedup_latest": dedup_latest,
    "jump_priority": jump_priority,
    "removal_effect": removal_effect,
}
