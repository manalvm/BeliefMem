"""Dark Room (G3): the environment of the Decision-Pretrained Transformer paper (Lee et al., NeurIPS 2023), re-implemented
from its specification (no code copied; the reference repository has no license file):

* 10 x 10 grid, state (x, y), start (0, 0); 5 actions: 0 = x+1, 1 = x-1, 2 = y+1, 3 = y-1, 4 = stay; moves are clipped
  at the walls; reward 1 whenever the NEXT state is the goal, else 0; horizon H = 100.
* 100 goals ordered as [(j, i) for j in rows for i in cols], shuffled with RandomState(0); first 80 = train goals,
  last 20 = held-out goals ("darkroom_heldout").
* context data: "uniform" roll-in = each transition starts from a uniformly random state with a uniformly random action.
* optimal action (DPT label): move along x toward the goal, then along y, then stay. Our agent uses the SET of optimal
  actions as a soft label (the BoardMem recipe); DPT's own label is the x-first one.

BeliefMem mapping: the hidden "layout" is the goal cell; it can change, unannounced, inside the history (settings as in
BoardMem). A frozen agent with a fixed memory is a stationary deterministic policy, and the dynamics are deterministic,
so its return J (steps on the goal in H = 100 steps from (0, 0)) is computed EXACTLY by one rollout.
"""
from __future__ import annotations

import numpy as np

DIM = 10
NS = DIM * DIM            # states, index = x * DIM + y
NA = 5                    # actions
HORIZON = 100             # evaluation horizon (DPT: H = 100)
START = 0                 # (0, 0)
FAIL_J = 0                # pre-registered failure: the agent never reaches the current goal

_XY = np.array([(s // DIM, s % DIM) for s in range(NS)])
_DELTA = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)])


def _next_table() -> np.ndarray:
    nxt = np.zeros((NS, NA), np.int64)
    for s in range(NS):
        for a in range(NA):
            x, y = np.clip(_XY[s] + _DELTA[a], 0, DIM - 1)
            nxt[s, a] = x * DIM + y
    return nxt


NEXT = _next_table()       # (NS, NA) deterministic successor


def to_index(x: int, y: int) -> int:
    return int(x) * DIM + int(y)


def goal_split() -> tuple[np.ndarray, np.ndarray]:
    """DPT's train / held-out goal split (as state indices): ordering [(j, i)] then RandomState(0).shuffle, 80/20."""
    goals = np.array([[(j, i) for i in range(DIM)] for j in range(DIM)]).reshape(-1, 2)
    np.random.RandomState(seed=0).shuffle(goals)
    idx = np.array([to_index(x, y) for x, y in goals])
    k = int(0.8 * len(idx))
    return idx[:k], idx[k:]


def optimal_action_sets(goal: int) -> np.ndarray:
    """Boolean (NS, NA): actions that are optimal from each state for `goal` (shortest Manhattan path, stay on goal)."""
    gx, gy = _XY[goal]
    m = np.zeros((NS, NA), bool)
    for s in range(NS):
        x, y = _XY[s]
        if x == gx and y == gy:
            m[s, 4] = True
            continue
        if x < gx: m[s, 0] = True
        if x > gx: m[s, 1] = True
        if y < gy: m[s, 2] = True
        if y > gy: m[s, 3] = True
    return m


def dpt_opt_action(state: int, goal: int) -> int:
    """DPT's deterministic label (x first, then y, then stay)."""
    x, y = _XY[state]
    gx, gy = _XY[goal]
    if x < gx: return 0
    if x > gx: return 1
    if y < gy: return 2
    if y > gy: return 3
    return 4


# ----------------------------------------------------------------------------- histories
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]


def phases(H: int, setting: str) -> list[int]:
    """Transitions per goal phase, last phase = current goal: BoardMem's own definition (c4.phases), unchanged."""
    from .c4 import phases as _ph
    return _ph(H, setting)


def goals_for(setting: str, goal_pool: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Goal per phase: A, or A->B, or A->B->A, with A != B drawn from `goal_pool`."""
    a, b = (int(g) for g in rng.choice(goal_pool, 2, replace=False))
    return {"S1": [a], "S1-NS": [a, b], "S1-NS-short": [a, b], "S1-REC": [a, b, a], "S1-REC-short": [a, b, a]}[setting]


def generate_history(goals: list[int], counts: list[int], rng: np.random.Generator) -> dict:
    """Uniform roll-in (DPT): each transition from a uniform state with a uniform action; phase i uses goals[i]."""
    s_l, a_l, s2_l, r_l, g_l = [], [], [], [], []
    for gi, (g, c) in enumerate(zip(goals, counts)):
        s = rng.integers(0, NS, size=c)
        a = rng.integers(0, NA, size=c)
        s2 = NEXT[s, a]
        s_l.append(s); a_l.append(a); s2_l.append(s2); r_l.append((s2 == g).astype(np.float32)); g_l.append(np.full(c, gi))
    cat = lambda x, dt: np.concatenate(x).astype(dt)
    H = int(sum(counts))
    return {"s": cat(s_l, np.int64), "a": cat(a_l, np.int64), "s2": cat(s2_l, np.int64), "r": cat(r_l, np.float32),
            "t": np.arange(H, dtype=np.int64), "phase": cat(g_l, np.int64)}


def public(mem: dict) -> dict:
    """What a memory manager may see (no phase / goal labels)."""
    return {k: mem[k] for k in ("s", "a", "s2", "r", "t")}


def consistent(mem: dict, goal: int) -> np.ndarray:
    """Ground-truth validity of each memory under the current goal (its reward is what `goal` would give)."""
    return mem["r"] == (mem["s2"] == goal).astype(np.float32)


def build_instance(seed: int, setting: str, H: int, goal_pool: np.ndarray) -> tuple[dict, int]:
    rng = np.random.default_rng([seed, H, SETTINGS.index(setting), 31])
    goals = goals_for(setting, goal_pool, rng)
    mem = generate_history(goals, phases(H, setting), rng)
    return mem, goals[-1]


# ----------------------------------------------------------------------------- exact evaluation
def visits(policy: np.ndarray, horizon: int = HORIZON, start: int = START) -> np.ndarray:
    """Exact visit counts of NEXT states over `horizon` steps for a deterministic stationary policy (NS,) -> (NS,).
    Uses cycle detection (the state sequence is eventually periodic), so it is exact for any horizon."""
    counts = np.zeros(NS, np.int64)
    seen = {}
    seq = []
    s = start
    for t in range(horizon):
        if s in seen:                                   # cycle: states seq[c:] repeat
            c = seen[s]
            cyc = seq[c:]
            rem = horizon - t
            full, part = divmod(rem, len(cyc))
            for st in cyc:
                counts[NEXT[st, policy[st]]] += full
            for st in cyc[:part]:
                counts[NEXT[st, policy[st]]] += 1
            return counts
        seen[s] = t
        seq.append(s)
        s2 = NEXT[s, policy[s]]
        counts[s2] += 1
        s = s2
    return counts


def exact_return(policy: np.ndarray, goal: int, horizon: int = HORIZON) -> int:
    return int(visits(policy, horizon)[goal])


def optimal_return(goal: int, horizon: int = HORIZON) -> int:
    pol = np.array([dpt_opt_action(s, goal) for s in range(NS)])
    return exact_return(pol, goal, horizon)
