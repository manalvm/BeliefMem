"""BoardMem environment layer on top of the frozen `smart_dice` course project.

Reused unchanged from smart_dice: BoardSpec, board generator, GameRules, RewardConfig and the
canonical deterministic transition function `smart_dice.rules.transition`.

Added here (research-only extensions, decisions T3/T5/T6 of the proposal):
* dice slips: chosen die a, executed die a' = a + d, d in {-1, 0, +1}, P(d = +-1) = p/2 each,
  a slip that would leave {1..6} is cancelled (a' = a). The agent only ever sees its chosen a.
* goal-reaching objective: every move into a non-terminal square costs -1 (including ladder,
  snake and overshoot moves), reaching the goal gives 0; undiscounted; episode cap T = 4N.
* exact transition kernels P[s, a, s'] built from the canonical successor function.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from smart_dice import BoardSpec, GameRules, RewardConfig, transition

SMART_DICE_REQUIRED_VERSION = "1.0.0"
N_ACTIONS = 6
DELTAS = (-1, 0, 1)

# Decision T6: goal-reaching objective expressed with the course project's own RewardConfig.
GOAL_REACHING_REWARDS = RewardConfig(goal=0.0, ladder=-1.0, snake=-1.0, normal=-1.0, overshoot=-1.0)
CANONICAL_RULES = GameRules()  # stay on overshoot, no jump chaining, max_steps = 4N


def check_smart_dice_version() -> None:
    import smart_dice
    if smart_dice.__version__ != SMART_DICE_REQUIRED_VERSION:
        raise RuntimeError(f"boardmem is pinned to smart_dice {SMART_DICE_REQUIRED_VERSION}, "
                           f"found {smart_dice.__version__}")


def slip_weights(p: float) -> np.ndarray:
    """W[a-1, k] = P(executed die = a + DELTAS[k] | chosen die a)."""
    if not 0.0 <= p < 1.0:
        raise ValueError("slip probability p must be in [0, 1)")
    w = np.zeros((N_ACTIONS, 3))
    for a in range(1, N_ACTIONS + 1):
        lo = p / 2 if a - 1 >= 1 else 0.0
        hi = p / 2 if a + 1 <= N_ACTIONS else 0.0
        w[a - 1] = (lo, 1.0 - lo - hi, hi)
    return w


def board_successor_table(board: BoardSpec, rules: GameRules = CANONICAL_RULES) -> np.ndarray:
    """F[s, a'] = deterministic next square for executed die a' (canonical smart_dice rule).
    Shape (N + 1, 7); rows 0 and N and column 0 are unused (filled with -1 / N)."""
    n = board.board_size
    F = np.full((n + 1, N_ACTIONS + 1), -1, dtype=np.int64)
    F[n, :] = n
    for s in range(1, n):
        for a in range(1, N_ACTIONS + 1):
            F[s, a] = transition(board, rules, GOAL_REACHING_REWARDS, s, a).next_state
    return F


def successor_table_from_jumps(n: int, jumps: dict[int, int]) -> np.ndarray:
    """Same semantics as smart_dice.rules.transition with default GameRules (stay on overshoot,
    at most one jump, goal at n), for arbitrary (possibly agent-inferred) jump maps that need not
    satisfy BoardSpec validation. Equality with the canonical table is unit-tested."""
    F = np.full((n + 1, N_ACTIONS + 1), -1, dtype=np.int64)
    F[n, :] = n
    for s in range(1, n):
        for a in range(1, N_ACTIONS + 1):
            x = s + a
            if x > n:
                F[s, a] = s
            elif x == n:
                F[s, a] = n
            else:
                F[s, a] = jumps.get(x, x)
    return F


def kernel_from_successors(F: np.ndarray, p: float) -> np.ndarray:
    """P[s, a, s'] for chosen die a (1..6); goal row absorbing. Shape (N + 1, 7, N + 1)."""
    n = F.shape[0] - 1
    W = slip_weights(p)
    P = np.zeros((n + 1, N_ACTIONS + 1, n + 1))
    for s in range(1, n):
        for a in range(1, N_ACTIONS + 1):
            for k, d in enumerate(DELTAS):
                if W[a - 1, k] > 0:
                    P[s, a, F[s, a + d]] += W[a - 1, k]
    P[n, :, n] = 1.0
    return P


def step_reward_vector(n: int) -> np.ndarray:
    """r(s') for the goal-reaching objective: 0 when s' is the goal, -1 otherwise."""
    r = -np.ones(n + 1)
    r[n] = 0.0
    return r


@dataclass
class Regime:
    """One board layout (hidden from the agent) with its exact kernel."""
    board: BoardSpec
    p: float
    F: np.ndarray = field(init=False, repr=False)
    P: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.F = board_successor_table(self.board)
        self.P = kernel_from_successors(self.F, self.p)
        self.W = slip_weights(self.p)

    @property
    def n(self) -> int:
        return self.board.board_size

    def sample_next(self, s: int, a: int, rng: np.random.Generator) -> int:
        # same random stream as the original implementation (rng.choice with these weights)
        d = DELTAS[int(rng.choice(3, p=self.W[a - 1]))] if self.p > 0 else 0
        return int(self.F[s, a + d])


@dataclass
class TransitionBank:
    """Observed transitions in observation order. Public fields: s, a, r, s2, t (step index).
    `regime` (index of the generating layout) is PRIVATE ground truth: never pass it to agents,
    heuristics or managers (enforced by `public()` and tested)."""
    s: np.ndarray
    a: np.ndarray
    r: np.ndarray
    s2: np.ndarray
    t: np.ndarray
    regime: np.ndarray

    def __len__(self) -> int:
        return len(self.s)

    def public(self) -> dict[str, np.ndarray]:
        return {"s": self.s, "a": self.a, "r": self.r, "s2": self.s2, "t": self.t}


def generate_history(regimes: list[Regime], counts: list[int], rng: np.random.Generator) -> TransitionBank:
    """Uniform-random behaviour policy. `counts[i]` transitions are collected under regimes[i], in
    order (e.g. A then B). Episodes restart at square 1 on reaching the goal or after 4N steps;
    a regime switch happens between transitions (the walker is reset to square 1 at a switch so
    each phase starts from the start square)."""
    s_l, a_l, r_l, s2_l, t_l, g_l = [], [], [], [], [], []
    t = 0
    for gi, (reg, cnt) in enumerate(zip(regimes, counts)):
        n = reg.n
        s, steps = 1, 0
        for _ in range(cnt):
            a = int(rng.integers(1, N_ACTIONS + 1))
            s2 = reg.sample_next(s, a, rng)
            s_l.append(s), a_l.append(a), s2_l.append(s2), t_l.append(t), g_l.append(gi)
            r_l.append(0.0 if s2 == n else -1.0)
            t += 1
            steps += 1
            if s2 == n or steps >= 4 * n:
                s, steps = 1, 0
            else:
                s = s2
    arr = lambda x, dt=np.int64: np.asarray(x, dtype=dt)
    return TransitionBank(arr(s_l), arr(a_l), arr(r_l, float), arr(s2_l), arr(t_l), arr(g_l))


def consistency_labels(bank: TransitionBank, current: Regime) -> np.ndarray:
    """Validity auxiliary target (decision D9): 1 iff P_current(s2 | s, a) > 0."""
    return (current.P[bank.s, bank.a, bank.s2] > 0).astype(np.int64)
