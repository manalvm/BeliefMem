"""Shared tabular machinery: Q-table, epsilon-greedy with reproducible random tie-breaking,
epsilon decay, and the common TD-update skeleton.

Conventions (identical for every algorithm):
* Q-table shape ``(N, 6)``; row ``state - 1``, column ``action - 1`` (action = dice value 1..6).
* The terminal row (state N) is never updated and stays 0.
* Epsilon decays multiplicatively once per training episode:
  ``eps <- max(epsilon_min, eps * epsilon_decay)`` (called by the trainer via ``end_episode``).
* TD target on TRUE termination: ``r`` (zero bootstrap).
* TD target on TRUNCATION (step limit hit, s' non-terminal): by default the algorithm's normal
  bootstrap from s' is used (``bootstrap_on_truncation=True``) because the step limit is not part of
  the observed state (time-limit truncation is not a real MDP terminal). Setting it to False treats
  truncation like termination. The same convention applies to all three algorithms.
* For SARSA at truncation, a' is sampled from the behaviour policy at s' but never executed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..rules import N_ACTIONS


@dataclass(frozen=True)
class AgentConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    q_init: float = 0.0
    bootstrap_on_truncation: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError("need 0 <= epsilon_min <= epsilon_start <= 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AgentConfig":
        return cls(**(d or {}))


def greedy_action(q_row: np.ndarray, rng: np.random.Generator) -> int:
    """Dice value of a greedy action; ties broken uniformly at random using ``rng``."""
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[0] if best.size == 1 else rng.choice(best)) + 1


def epsilon_greedy_probs(q_row: np.ndarray, epsilon: float) -> np.ndarray:
    """pi(a|s) of epsilon-greedy with uniform tie-breaking among maximal actions."""
    probs = np.full(N_ACTIONS, epsilon / N_ACTIONS)
    best = q_row == q_row.max()
    probs[best] += (1.0 - epsilon) / best.sum()
    return probs


class TabularAgent:
    """Base class. Subclasses implement :meth:`_td_target`."""

    name = "base"
    learns = True

    def __init__(self, n_states: int, config: AgentConfig | None = None, seed: int | None = 0):
        self.n_states = int(n_states)
        self.config = config or AgentConfig()
        self.rng = np.random.default_rng(seed)
        self.q = np.full((self.n_states, N_ACTIONS), self.config.q_init, dtype=np.float64)
        self.q[self.n_states - 1] = 0.0  # terminal row
        self.epsilon = self.config.epsilon_start
        self.updates = 0

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def idx(state: int) -> int:
        return int(state) - 1

    def reset_learning(self) -> None:
        """Explicit fresh start (used ONLY by the reset-on-change baseline)."""
        self.q[:] = self.config.q_init
        self.q[self.n_states - 1] = 0.0
        self.epsilon = self.config.epsilon_start

    # ----------------------------------------------------------------- policy
    def select_action(self, state: int) -> int:
        """Epsilon-greedy behaviour policy (training only)."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(1, N_ACTIONS + 1))
        return greedy_action(self.q[self.idx(state)], self.rng)

    def greedy(self, state: int, rng: np.random.Generator) -> int:
        """Greedy action for evaluation; uses the caller's rng so evaluation never perturbs training."""
        return greedy_action(self.q[self.idx(state)], rng)

    def action_probs(self, state: int, epsilon: float | None = None) -> np.ndarray:
        return epsilon_greedy_probs(self.q[self.idx(state)], self.epsilon if epsilon is None else epsilon)

    def greedy_policy(self) -> np.ndarray:
        """Deterministic summary policy (lowest dice value among ties); 0 for terminal."""
        pol = np.argmax(self.q, axis=1) + 1
        pol[self.n_states - 1] = 0
        return pol

    # ----------------------------------------------------------------- learning
    def start_episode(self, state: int) -> int:
        return self.select_action(state)

    # SARSA sets this True: a' is drawn from the behaviour policy BEFORE the update and both used in
    # the target and executed next. Q-Learning / Expected SARSA choose the next action AFTER the update.
    samples_next_action_before_update = False

    def td_target(self, r: float, s2: int, terminated: bool, truncated: bool, next_action: int | None) -> float:
        if terminated or (truncated and not self.config.bootstrap_on_truncation):
            return float(r)  # zero bootstrap
        return float(r) + self.config.gamma * self._bootstrap(s2, next_action)

    def step(self, s: int, a: int, r: float, s2: int, terminated: bool, truncated: bool) -> int | None:
        """Update Q from one transition and return the next action to execute (None if episode over)."""
        done = terminated or truncated
        next_action = None
        if self.samples_next_action_before_update and not terminated:
            next_action = self.select_action(s2)
        target = self.td_target(r, s2, terminated, truncated, next_action)
        i, j = self.idx(s), a - 1
        self.q[i, j] += self.config.alpha * (target - self.q[i, j])
        self.updates += 1
        if done:
            return None
        return next_action if next_action is not None else self.select_action(s2)

    def _bootstrap(self, s2: int, next_action: int | None) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def end_episode(self) -> None:
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
