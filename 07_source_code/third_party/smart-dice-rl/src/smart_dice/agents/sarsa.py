"""SARSA (on-policy TD control):  Q(s,a) <- Q(s,a) + alpha [r + gamma Q(s',a') - Q(s,a)],
where a' is the action actually selected by the epsilon-greedy behaviour policy at s' (and then
executed). On truncation a' is still sampled from the behaviour policy (but not executed)."""

from __future__ import annotations

from .base import TabularAgent


class SarsaAgent(TabularAgent):
    name = "sarsa"
    samples_next_action_before_update = True

    def _bootstrap(self, s2: int, next_action: int | None) -> float:
        if next_action is None:
            raise RuntimeError("SARSA bootstrap requires the selected next action a'")
        return float(self.q[self.idx(s2), next_action - 1])
