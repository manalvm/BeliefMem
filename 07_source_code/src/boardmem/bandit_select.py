"""G3-BANDIT: memory selection for the frozen bandit agent — the BoardMem methods, adapted only where the environment
requires it (pre-registration G3_BANDIT.md).

* Beliefs over the CURRENT arm means: point (newest reward per arm), change-robust Bayes (age-discounted Gaussian
  posterior), learned (`bandit_belief`). Unseen arms: the prior mean 0.5.
* Imagined value of a memory set = belief mean of the arm the agent chooses with it. This is the exact expectation of
  J under the belief (J is linear in the means), so no samples of means are needed. Because this value takes at most 5
  distinct levels, ties are broken by the agent's probability of its chosen arm (more robust sets first); the same
  tie-break is used by the privileged reference with the true means.
* Selectors: fixed rules (FIFO, per-arm round-robin = de-duplication analogue, reward-first, removal effect),
  point / Bayesian IMAGINE over the 8 rule candidates with fallback, imagined beam search over all memories
  (T-legacy, T-L-fact, lite), privileged greedy reference.
"""
from __future__ import annotations

import numpy as np

from . import bandit_env as E

M0, S0SQ = 0.5, 1.0 / 12.0


# ----------------------------------------------------------------------------- beliefs (estimated current means)
def point_mean(mem: dict) -> np.ndarray:
    m = np.full(E.NA, M0)
    for i in np.argsort(mem["t"], kind="stable"):                  # chronological: the newest overwrites
        m[int(mem["a"][i])] = float(mem["r"][i])
    return m


def bayes_mean(mem: dict, tau: float) -> np.ndarray:
    """Gaussian posterior mean per arm, prior N(0.5, 1/12), observation precision exp(-age / tau) / sigma^2."""
    a, r, t = mem["a"], mem["r"].astype(float), mem["t"]
    age = (t.max() - t).astype(float) if len(t) else np.zeros(0)
    w = np.ones_like(age) if not np.isfinite(tau) else np.exp(-age / tau)
    prec = np.full(E.NA, 1 / S0SQ); num = np.full(E.NA, M0 / S0SQ)
    np.add.at(prec, a, w / E.SIGMA ** 2); np.add.at(num, a, w * r / E.SIGMA ** 2)
    return num / prec


# ----------------------------------------------------------------------------- imagined / true value of sets
def scores(agent, mem: dict, subsets: list, means: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(value = means[chosen arm], tie-break = agent prob of that arm, chosen arm) per subset."""
    a, p = agent.choose(mem, subsets)
    return means[a], p, a


def _rank(v: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.lexsort((-p, -v))                                   # value first, then confidence


# ----------------------------------------------------------------------------- fixed rules
def rule_fifo(mem, k, agent=None):
    return list(np.argsort(-mem["t"], kind="stable")[:k])


def rule_roundrobin(mem, k, agent=None):
    """De-duplication analogue: the newest memory of each arm, then the second newest of each arm, ..."""
    order = np.argsort(-mem["t"], kind="stable")
    rank = {}
    keyed = []
    for i in order:
        a = int(mem["a"][i]); rank[a] = rank.get(a, -1) + 1
        keyed.append((rank[a], -int(mem["t"][i]), int(i)))
    return [i for _, _, i in sorted(keyed)][:k]


def rule_reward_first(mem, k, agent=None):
    return sorted(range(len(mem["t"])), key=lambda i: (-float(mem["r"][i]), -int(mem["t"][i])))[:k]


_RE_CACHE: dict = {}


def rule_removal_effect(mem, k, agent):
    """Effect of a memory = |change of the agent's probability of its full-history arm| when it alone is removed."""
    key = (id(agent),) + tuple(np.asarray(mem[f]).tobytes() for f in ("a", "r", "t"))
    if key not in _RE_CACHE:
        allm = list(range(len(mem["t"])))
        P = agent.probs(mem, [allm] + [[j for j in allm if j != i] for i in allm])
        a0 = int(P[0].argmax())
        eff = np.abs(P[1:, a0] - P[0, a0])
        if len(_RE_CACHE) > 64:
            _RE_CACHE.clear()
        _RE_CACHE[key] = sorted(allm, key=lambda i: (-float(eff[i]), -int(mem["t"][i])))
    return _RE_CACHE[key][:k]


RULES = {"fifo": rule_fifo, "roundrobin": rule_roundrobin, "reward_first": rule_reward_first,
         "removal_effect": rule_removal_effect}


# ----------------------------------------------------------------------------- imagined beam search (T-*)
def beam(agent, mem, means: np.ndarray, B_list=(8, 16), width: int = 4) -> dict:
    """Beam search over subsets (sizes 1..max B) by (value under `means`, agent confidence);
    returns {B: best prefix of size <= B}. With the true means this is a privileged reference."""
    cands = list(range(len(mem["t"])))
    beam_, best = [()], {B: ((-np.inf, -np.inf), ()) for B in B_list}
    for depth in range(1, max(B_list) + 1):
        new = sorted({tuple(sorted(s + (c,))) for s in beam_ for c in cands if c not in s})
        if not new:
            break
        v, p, _ = scores(agent, mem, [list(x) for x in new], means)
        order = _rank(v, p)[:width]
        beam_ = [new[i] for i in order]
        top = (float(v[order[0]]), float(p[order[0]]))
        for B in B_list:
            if depth <= B and top > best[B][0]:
                best[B] = (top, new[order[0]])
    return {B: list(x[1]) for B, x in best.items()}


def greedy_true(agent, mem, mu: np.ndarray, B_list=(8, 16)) -> dict:
    """Privileged reference: greedy forward selection on the TRUE value (best prefix of size <= B)."""
    return beam(agent, mem, mu, B_list, width=1)
