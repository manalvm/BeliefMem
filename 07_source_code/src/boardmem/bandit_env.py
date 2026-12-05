"""G3-BANDIT environment: the DPT paper's multi-armed bandit with an unannounced change of the arm means inside the
history (pre-registration G3_BANDIT.md). Re-implemented from the specification (the reference repository has no
license file, so no code is copied).

* 5 arms, arm means ~ U[0, 1], reward = mean + N(0, 0.3^2);
* history roll-in: one action distribution per history, p = (1 - w) Dirichlet(1) + w one-hot(random arm),
  w uniform on {0, 0.1, ..., 1} (DPT);
* the arm means of phase i are those of regime REGIMES[setting][i] (A, A->B, A->B->A); phase lengths are BoardMem's
  own (`c4.phases`);
* decision = one arm; value J = TRUE current mean of the chosen arm (exact); regret = best mean - J;
  failure = regret >= 0.25 (pre-registered).
"""
from __future__ import annotations

import numpy as np

NA = 5
SIGMA = 0.3
FAIL_REGRET = 0.25
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
REGIMES = {"S1": [0], "S1-NS": [0, 1], "S1-NS-short": [0, 1], "S1-REC": [0, 1, 0], "S1-REC-short": [0, 1, 0]}
_W = np.round(np.arange(11) / 10, 1)


def phases(H: int, setting: str) -> list[int]:
    """Memories per phase, last phase = current regime: BoardMem's own definition (c4.phases), unchanged."""
    from .c4 import phases as _ph
    return _ph(H, setting)


def rollin_probs(rng) -> np.ndarray:
    w = rng.choice(_W)
    return (1 - w) * rng.dirichlet(np.ones(NA)) + w * np.eye(NA)[rng.integers(NA)]


def generate(regime_means: list[np.ndarray], regimes: list[int], counts: list[int], p: np.ndarray, rng) -> dict:
    a_l, r_l, ph_l = [], [], []
    for i, (g, c) in enumerate(zip(regimes, counts)):
        a = rng.choice(NA, c, p=p)
        a_l.append(a); r_l.append(regime_means[g][a] + rng.normal(0, SIGMA, c)); ph_l.append(np.full(c, i))
    H = int(sum(counts))
    return {"a": np.concatenate(a_l).astype(np.int64), "r": np.concatenate(r_l).astype(np.float32),
            "t": np.arange(H, dtype=np.int64), "phase": np.concatenate(ph_l).astype(np.int64),
            "regime": np.repeat(regimes, counts).astype(np.int64)}


def build_instance(seed: int, setting: str, H: int) -> tuple[dict, np.ndarray]:
    """(memory with hidden fields, current arm means)."""
    rng = np.random.default_rng([seed, H, SETTINGS.index(setting), 41])
    means = [rng.uniform(0, 1, NA) for _ in range(2)]
    p = rollin_probs(rng)
    regs = REGIMES[setting]
    mem = generate(means, regs, phases(H, setting), p, rng)
    return mem, means[regs[-1]]


def public(mem: dict) -> dict:
    """What a selector may see: arm, reward, time. Phase / regime stay hidden."""
    return {k: mem[k] for k in ("a", "r", "t")}


def stale(mem: dict) -> np.ndarray:
    """Memories generated under a regime other than the current one (REC: phase 1 shares the current regime)."""
    return mem["regime"] != mem["regime"][-1]


def best_sampled(mem: dict, mu: np.ndarray) -> bool:
    """Was the current best arm pulled at least once under the current regime?"""
    cur = ~stale(mem)
    return bool((mem["a"][cur] == int(np.argmax(mu))).any())
