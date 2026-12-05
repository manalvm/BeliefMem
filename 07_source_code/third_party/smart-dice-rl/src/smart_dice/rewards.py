"""Reward configuration.

Exactly ONE mutually exclusive event reward is given per action (e.g. reaching the goal yields
+100, not +100 - 1). Defaults are the professor's initial reward table (assignment Section 3.C).
No shaping, normalisation or progress bonuses are applied anywhere in the code base.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class EventType(str, Enum):
    NORMAL = "normal"
    LADDER = "ladder"
    SNAKE = "snake"
    GOAL = "goal"
    OVERSHOOT = "overshoot"


@dataclass(frozen=True)
class RewardConfig:
    goal: float = 100.0
    ladder: float = 20.0
    snake: float = -20.0
    normal: float = -1.0
    overshoot: float = -10.0

    def for_event(self, event: EventType) -> float:
        return {
            EventType.GOAL: self.goal,
            EventType.LADDER: self.ladder,
            EventType.SNAKE: self.snake,
            EventType.NORMAL: self.normal,
            EventType.OVERSHOOT: self.overshoot,
        }[event]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "RewardConfig":
        return cls(**(d or {}))


PROFESSOR_REWARDS = RewardConfig()
