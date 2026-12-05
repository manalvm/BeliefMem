"""Greedy policy evaluation: epsilon = 0, NO Q-table updates, NO epsilon decay.

Evaluation runs in its own fresh static environment on an explicitly given layout and uses its
own RNG (only for tie-breaking), so it never perturbs the training environment or the agent's
training RNG stream. Because the board and the greedy policy are deterministic, repeated greedy
evaluation episodes can only differ through random tie-breaking among equal Q-values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..agents.base import TabularAgent
from ..board import BoardSpec
from ..environment import SmartDiceEnv
from ..rewards import RewardConfig
from ..rules import GameRules


@dataclass
class EvalSummary:
    n_episodes: int
    success_rate: float
    mean_moves: float
    mean_moves_success: float  # NaN if no successful episode
    mean_reward: float
    std_reward: float
    mean_discounted_return: float
    trajectories: list[list[int]]  # visited squares per episode

    def as_row(self) -> dict:
        return {"n_eval_episodes": self.n_episodes, "success_rate": self.success_rate,
                "mean_moves": self.mean_moves, "mean_moves_success": self.mean_moves_success,
                "mean_reward": self.mean_reward, "std_reward": self.std_reward,
                "mean_discounted_return": self.mean_discounted_return}


def evaluate_policy(agent: TabularAgent, board: BoardSpec, rules: GameRules, rewards: RewardConfig,
                    n_episodes: int, rng: np.random.Generator, gamma: float = 0.99,
                    keep_trajectories: bool = False) -> EvalSummary:
    env = SmartDiceEnv(board, rules=rules, rewards=rewards)
    q_before = agent.q.copy()
    eps_before = agent.epsilon
    moves, rewards_, disc, succ, trajs = [], [], [], [], []
    for _ in range(n_episodes):
        s, _ = env.reset()
        total, d, t, traj = 0.0, 0.0, 0, [s]
        done = False
        while not done:
            a = agent.greedy(s, rng)
            s, r, term, trunc, _ = env.step(a)
            total += r
            d += (gamma ** t) * r
            t += 1
            done = term or trunc
            if keep_trajectories:
                traj.append(s)
        moves.append(t)
        rewards_.append(total)
        disc.append(d)
        succ.append(bool(term))
        if keep_trajectories:
            trajs.append(traj)
    # hard guarantee that evaluation is read-only
    assert agent.epsilon == eps_before and np.array_equal(agent.q, q_before), "evaluation modified the agent"
    moves_a, succ_a = np.asarray(moves, float), np.asarray(succ)
    return EvalSummary(
        n_episodes=n_episodes, success_rate=float(succ_a.mean()), mean_moves=float(moves_a.mean()),
        mean_moves_success=float(moves_a[succ_a].mean()) if succ_a.any() else float("nan"),
        mean_reward=float(np.mean(rewards_)), std_reward=float(np.std(rewards_)),
        mean_discounted_return=float(np.mean(disc)), trajectories=trajs)
