"""Q-Learning (off-policy TD control):  Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]."""

from __future__ import annotations

from .base import TabularAgent


class QLearningAgent(TabularAgent):
    name = "q_learning"

    def _bootstrap(self, s2: int, next_action: int | None) -> float:
        return float(self.q[self.idx(s2)].max())
