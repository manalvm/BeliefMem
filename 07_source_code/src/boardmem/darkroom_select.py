"""G3: memory selection for the frozen Dark Room agent — the BoardMem methods, adapted only where the environment
requires it.

* exact evaluation of many memory sets at once (lazy, batched rollouts: only the states a policy actually visits are
  queried; deterministic, so exact),
* beliefs over the current goal: point (newest rewarded cell), change-robust Bayes (age-weighted likelihood, uniform
  prior), learned (`darkroom_belief`),
* selectors: fixed rules (FIFO, de-duplication, reward-first = BoardMem's jump-priority analogue, removal effect),
  point / Bayesian IMAGINE over the 8 rule candidates with fallback, imagined beam search over all memories
  (T-legacy, T-L-fact, lite), privileged greedy reference.
"""
from __future__ import annotations

import numpy as np

from . import darkroom as D


# ----------------------------------------------------------------------------- exact, batched evaluation
def visit_counts(agent, mem: dict, subsets: list, horizon: int = D.HORIZON) -> np.ndarray:
    """(len(subsets), NS) exact counts of next-states over `horizon` steps from START for each subset's policy."""
    n = len(subsets)
    keys = [tuple(sorted(int(i) for i in s)) for s in subsets]
    cache: dict[tuple, dict[int, int]] = {}
    counts = np.zeros((n, D.NS), np.int64)
    state = np.full(n, D.START)
    t = np.zeros(n, np.int64)
    seen = [dict() for _ in range(n)]
    seq = [[] for _ in range(n)]
    done = np.zeros(n, bool)
    while not done.all():
        need = {}
        for i in np.flatnonzero(~done):
            c = cache.setdefault(keys[i], {})
            while not done[i]:
                s = int(state[i])
                if s not in c:
                    need.setdefault(keys[i], set()).add(s)
                    break
                if s in seen[i]:                                  # cycle -> extrapolate exactly
                    cyc = seq[i][seen[i][s]:]
                    rem = horizon - int(t[i])
                    full, part = divmod(rem, len(cyc))
                    for st in cyc:
                        counts[i, D.NEXT[st, c[st]]] += full
                    for st in cyc[:part]:
                        counts[i, D.NEXT[st, c[st]]] += 1
                    done[i] = True
                    break
                seen[i][s] = int(t[i]); seq[i].append(s)
                s2 = int(D.NEXT[s, c[s]])
                counts[i, s2] += 1
                state[i] = s2; t[i] += 1
                if t[i] >= horizon:
                    done[i] = True
        if need:
            ks = list(need)
            pairs = [(k, s) for k in ks for s in sorted(need[k])]
            acts = agent.actions(mem, [p[0] for p in pairs], [p[1] for p in pairs])
            for (k, s), a in zip(pairs, acts):
                cache[k][s] = int(a)
    return counts


def true_J(counts: np.ndarray, goal: int) -> np.ndarray:
    return counts[..., goal]


# ----------------------------------------------------------------------------- beliefs over the current goal
def point_belief(mem: dict) -> np.ndarray:
    """Newest rewarded next-state is the goal; no reward observed -> all zeros (no information)."""
    q = np.zeros(D.NS)
    idx = np.flatnonzero(mem["r"] > 0)
    if len(idx):
        q[int(mem["s2"][idx[np.argmax(mem["t"][idx])]])] = 1.0
    return q


def bayes_belief(mem: dict, tau: float) -> np.ndarray:
    """Posterior over the goal with the change-robust likelihood (BoardMem Eq. 4 analogue):
    L_i(g) = (1 - rho_i) 1[r_i = 1[s'_i = g]] + rho_i P0(r_i),  rho_i = 1 - exp(-age_i / tau),  P0(r = 1) = 1 / NS;
    uniform prior."""
    s2, r, t = mem["s2"], mem["r"], mem["t"]
    age = (t.max() - t).astype(float) if len(t) else np.zeros(0)
    rho = np.zeros_like(age) if not np.isfinite(tau) else 1.0 - np.exp(-age / tau)
    logp = np.zeros(D.NS)
    g = np.arange(D.NS)
    for i in range(len(r)):
        match = (r[i] == (s2[i] == g).astype(float)).astype(float)
        p0 = 1.0 / D.NS if r[i] > 0 else 1.0 - 1.0 / D.NS
        logp += np.log((1 - rho[i]) * match + rho[i] * p0 + 1e-300)
    p = np.exp(logp - logp.max())
    return p / p.sum()


def sample_goals(q: np.ndarray, K: int, rng) -> np.ndarray:
    if q.sum() <= 0:
        return np.full(K, -1)                                     # no information
    return rng.choice(D.NS, size=K, p=q / q.sum())


def imagined(counts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """Mean imagined return of each subset over sampled goals (-1 = no information -> 0)."""
    ok = goals >= 0
    if not ok.any():
        return np.zeros(len(counts))
    return counts[:, goals[ok]].mean(1)


# ----------------------------------------------------------------------------- fixed rules
def rule_fifo(mem, k, agent=None):
    return list(np.argsort(-mem["t"])[:k])


def rule_dedup(mem, k, agent=None):
    out, seen = [], set()
    for i in np.argsort(-mem["t"]):
        key = (int(mem["s"][i]), int(mem["a"][i]))
        if key not in seen:
            seen.add(key); out.append(int(i))
        if len(out) == k:
            break
    return out


def rule_reward_first(mem, k, agent=None):
    order = sorted(range(len(mem["t"])), key=lambda i: (-float(mem["r"][i]), -int(mem["t"][i])))
    return order[:k]


_RE_CACHE: dict = {}


def rule_removal_effect(mem, k, agent):
    """Effect of a memory = number of states whose greedy action changes when it alone is removed (recency tie-break)."""
    key = (id(agent),) + tuple(np.asarray(mem[f]).tobytes() for f in ("s", "a", "s2", "r", "t"))
    if key in _RE_CACHE:
        return _RE_CACHE[key][:k]
    allm = list(range(len(mem["t"])))
    pols = agent.policies(mem, [allm] + [[j for j in allm if j != i] for i in allm])
    eff = (pols[1:] != pols[0][None]).sum(1)
    order = sorted(allm, key=lambda i: (-int(eff[i]), -int(mem["t"][i])))
    if len(_RE_CACHE) > 64:
        _RE_CACHE.clear()
    _RE_CACHE[key] = order
    return order[:k]


RULES = {"fifo": rule_fifo, "dedup_latest": rule_dedup, "reward_first": rule_reward_first, "removal_effect": rule_removal_effect}


# ----------------------------------------------------------------------------- imagined beam search (T-*)
def imagined_beam(agent, mem, goals: np.ndarray, B_list=(8, 16), width: int = 4) -> dict:
    """Beam search over subsets (sizes 1..max B); returns {B: best prefix of size <= B} by mean imagined return."""
    cands = list(range(len(mem["t"])))
    beam = [()]
    best = {B: (-np.inf, ()) for B in B_list}
    for depth in range(1, max(B_list) + 1):
        new = sorted({tuple(sorted(s + (c,))) for s in beam for c in cands if c not in s})
        if not new:
            break
        sc = imagined(visit_counts(agent, mem, [list(x) for x in new]), goals)
        order = np.argsort(-sc, kind="stable")[:width]
        beam = [new[i] for i in order]
        for B in B_list:
            if depth <= B and sc[order[0]] > best[B][0] + 1e-12:
                best[B] = (float(sc[order[0]]), new[order[0]])
    return {B: list(v[1]) for B, v in best.items()}


def greedy_true(agent, mem, goal: int, B_list=(8, 16)) -> dict:
    """Privileged reference: greedy forward selection on the TRUE return (best prefix of size <= B)."""
    cands = list(range(len(mem["t"])))
    cur, best = [], {B: (-1, []) for B in B_list}
    for depth in range(1, max(B_list) + 1):
        rest = [c for c in cands if c not in cur]
        if not rest:
            break
        J = true_J(visit_counts(agent, mem, [cur + [c] for c in rest]), goal)
        j = int(np.argmax(J)); cur = cur + [rest[j]]
        for B in B_list:
            if depth <= B and J[j] > best[B][0]:
                best[B] = (int(J[j]), list(cur))
    return {B: v[1] for B, v in best.items()}
