"""Value Iteration on the known deterministic board MDP (reward-objective reference ONLY).

Uses the canonical transition function and the configured reward table and discount gamma,
i.e. it solves exactly the objective that the RL agents optimise (max expected discounted
return). It is not used for training. Note this objective can differ from BFS's minimum-moves
objective, because ladders pay +20 and snakes cost -20.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..board import BoardSpec
from ..rewards import RewardConfig
from ..rules import ACTIONS, GameRules, transition


@dataclass(frozen=True)
class VIResult:
    q: np.ndarray  # shape (N, 6); row = state - 1, column = action - 1
    v: np.ndarray  # shape (N,)
    policy: np.ndarray  # greedy dice value per state (0 for terminal), lowest dice value on ties
    iterations: int
    greedy_rollout_states: tuple[int, ...]
    greedy_rollout_reward: float  # undiscounted episode reward of the VI policy from square 1
    greedy_rollout_discounted: float
    greedy_rollout_moves: int
    greedy_reaches_goal: bool  # within the episode step limit


def value_iteration(board: BoardSpec, rules: GameRules | None = None, rewards: RewardConfig | None = None,
                    gamma: float = 0.99, tol: float = 1e-10, max_iter: int = 100_000) -> VIResult:
    if not 0.0 <= gamma < 1.0:
        raise ValueError("value_iteration requires 0 <= gamma < 1 for guaranteed convergence")
    rules = rules or GameRules()
    rewards = rewards or RewardConfig()
    n = board.board_size
    # Precompute the deterministic model with the canonical transition function.
    nxt = np.zeros((n, len(ACTIONS)), dtype=np.int64)
    rew = np.zeros((n, len(ACTIONS)))
    term = np.zeros((n, len(ACTIONS)), dtype=bool)
    for s in range(1, n):
        for j, a in enumerate(ACTIONS):
            t = transition(board, rules, rewards, s, a)
            nxt[s - 1, j], rew[s - 1, j], term[s - 1, j] = t.next_state, t.reward, t.terminated
    v = np.zeros(n)
    q = np.zeros((n, len(ACTIONS)))
    it = 0
    for it in range(1, max_iter + 1):
        q[: n - 1] = rew[: n - 1] + gamma * np.where(term[: n - 1], 0.0, v[nxt[: n - 1] - 1])
        v_new = np.zeros(n)
        v_new[: n - 1] = q[: n - 1].max(axis=1)
        delta = np.max(np.abs(v_new - v))
        v = v_new
        if delta < tol:
            break
    policy = np.zeros(n, dtype=np.int64)
    policy[: n - 1] = np.argmax(q[: n - 1], axis=1) + 1
    # Greedy rollout from square 1 under the episode step limit.
    limit = rules.step_limit(n)
    s, states, total, disc, moves, reached = 1, [1], 0.0, 0.0, 0, False
    while moves < limit:
        t = transition(board, rules, rewards, s, int(policy[s - 1]))
        total += t.reward
        disc += (gamma ** moves) * t.reward
        moves += 1
        s = t.next_state
        states.append(s)
        if t.terminated:
            reached = True
            break
    return VIResult(q, v, policy, it, tuple(states), total, disc, moves, reached)
