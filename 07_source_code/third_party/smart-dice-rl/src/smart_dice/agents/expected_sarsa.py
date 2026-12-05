"""Expected SARSA:  Q(s,a) <- Q(s,a) + alpha [r + gamma sum_a' pi(a'|s') Q(s',a') - Q(s,a)],
with pi the current epsilon-greedy behaviour policy; the greedy mass (1 - eps) is split uniformly
among ALL actions tied for the maximum, matching the tie-breaking used for action selection."""

from __future__ import annotations

import numpy as np

from .base import TabularAgent, epsilon_greedy_probs


class ExpectedSarsaAgent(TabularAgent):
    name = "expected_sarsa"

    def _bootstrap(self, s2: int, next_action: int | None) -> float:
        row = self.q[self.idx(s2)]
        return float(np.dot(epsilon_greedy_probs(row, self.epsilon), row))
