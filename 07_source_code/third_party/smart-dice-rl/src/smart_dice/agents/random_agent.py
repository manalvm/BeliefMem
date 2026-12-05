"""Uniform-random baseline. Never learns; its 'greedy' action is also uniformly random."""

from __future__ import annotations

import numpy as np

from .base import AgentConfig, TabularAgent


class RandomAgent(TabularAgent):
    name = "random"
    learns = False

    def __init__(self, n_states: int, config: AgentConfig | None = None, seed: int | None = 0):
        super().__init__(n_states, config, seed)
        self.epsilon = 1.0

    def select_action(self, state: int) -> int:
        return int(self.rng.integers(1, 7))

    def greedy(self, state: int, rng: np.random.Generator) -> int:
        return int(rng.integers(1, 7))

    def step(self, s, a, r, s2, terminated, truncated):
        return None if (terminated or truncated) else self.select_action(s2)

    def end_episode(self) -> None:
        pass
