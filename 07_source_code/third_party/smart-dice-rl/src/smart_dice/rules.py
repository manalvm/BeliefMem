"""The single canonical transition function.

Training, evaluation, BFS, Value Iteration and visualisation ALL call :func:`transition`.
No other module implements movement, overshoot or jump logic.

Provisional conventions (not specified by the professor; configurable, documented in README):

* ``overshoot_rule="stay"`` – a move past N leaves the player on its square, gives the overshoot
  reward (-10) and counts as one step.  Alternative: ``"bounce_back"`` (opt-in only).
* ``chain_jumps=False`` – at most one snake/ladder jump is applied per action.
* ``max_steps_factor=4`` – episode step limit is ``4 * N`` unless ``max_steps`` is given.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .board import BoardSpec
from .rewards import EventType, RewardConfig

ACTIONS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
N_ACTIONS = len(ACTIONS)
OVERSHOOT_RULES = ("stay", "bounce_back")


@dataclass(frozen=True)
class GameRules:
    overshoot_rule: str = "stay"
    chain_jumps: bool = False
    max_steps: int | None = None  # explicit limit; overrides max_steps_factor when set
    max_steps_factor: int = 4

    def __post_init__(self) -> None:
        if self.overshoot_rule not in OVERSHOOT_RULES:
            raise ValueError(f"overshoot_rule must be one of {OVERSHOOT_RULES}, got {self.overshoot_rule!r}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")

    def step_limit(self, board_size: int) -> int:
        return int(self.max_steps) if self.max_steps is not None else int(self.max_steps_factor * board_size)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "GameRules":
        return cls(**(d or {}))


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    target_square: int  # state + action (may exceed N on overshoot)
    next_state: int
    reward: float
    event_type: EventType
    terminated: bool
    jump_path: tuple[int, ...] = field(default=())  # squares visited through jumps (diagnostic)


def transition(board: BoardSpec, rules: GameRules, rewards: RewardConfig, state: int, action: int) -> Transition:
    """Apply dice value ``action`` (1..6) at square ``state`` (1..N-1)."""
    n = board.board_size
    if action not in ACTIONS:
        raise ValueError(f"action must be a dice value in 1..6, got {action!r}")
    if not 1 <= state < n:
        raise ValueError(f"state must be a non-terminal square in 1..{n - 1}, got {state!r}")

    target = state + action
    jump_path: list[int] = []
    if target > n:
        if rules.overshoot_rule == "stay":
            return Transition(state, action, target, state, rewards.overshoot, EventType.OVERSHOOT, False)
        # bounce_back (opt-in): reflect off N, then apply normal landing rules below
        landing = n - (target - n)
        overshoot_bounce = True
    else:
        landing = target
        overshoot_bounce = False

    pos = landing
    event = EventType.NORMAL
    if pos == n:
        event = EventType.GOAL
    elif pos in board.jumps:
        event = EventType.LADDER if pos in board.ladders else EventType.SNAKE
        pos = board.jumps[pos]
        jump_path.append(pos)
        if rules.chain_jumps:
            # bounded: a chain can visit each source at most once
            visited = {landing}
            while pos in board.jumps and pos not in visited:
                visited.add(pos)
                pos = board.jumps[pos]
                jump_path.append(pos)
    if overshoot_bounce and event == EventType.NORMAL:
        event = EventType.OVERSHOOT  # bounce moves still carry the overshoot reward
    terminated = pos == n
    if terminated:
        event = EventType.GOAL
    return Transition(state, action, target, pos, rewards.for_event(event), event, terminated, tuple(jump_path))
