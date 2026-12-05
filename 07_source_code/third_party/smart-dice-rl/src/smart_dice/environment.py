"""Gymnasium environment for the Smart Dice board game (static and dynamic board modes).

Observation: the player's current square (int in 1..N) -- nothing else. The active layout,
board id, step counter etc. are reported in ``info`` for logging only; training code must pass
only the observation to the agent.

Action: dice value 1..6 (``gymnasium.spaces.Discrete(6, start=1)``), so external action == dice
value with no remapping. Q-tables use column index ``action - 1`` and row index ``state - 1``.

Modes:
* ``static``  -- one fixed BoardSpec for the whole lifetime of the env.
* ``dynamic`` -- layouts follow an explicit schedule:
    - :class:`EpisodeBoundarySchedule` (required Challenge 3 mode): the layout is switched only in
      ``reset()``, according to the number of episodes started so far.
    - :class:`StepBoundarySchedule` (optional, disabled by default): the layout is switched
      atomically *between* actions at configured global step indices; the player is not moved.
  Every layout in a schedule must share N and the exact snake/ladder counts.

Because the observation excludes the layout, Dynamic mode is in general NON-MARKOVIAN from the
agent's point of view (partially observable): the same square can have different consequences
under different hidden layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import gymnasium as gym
from gymnasium import spaces

from .board import BoardSpec
from .rewards import RewardConfig
from .rules import GameRules, transition


class EpisodeEndedError(RuntimeError):
    """Raised when step() is called after termination/truncation without reset()."""


def _check_layout_family(layouts: Sequence[BoardSpec]) -> None:
    if not layouts:
        raise ValueError("a schedule needs at least one layout")
    ref = layouts[0]
    for b in layouts[1:]:
        if (b.board_size, b.n_snakes, b.n_ladders) != (ref.board_size, ref.n_snakes, ref.n_ladders):
            raise ValueError(
                "dynamic layouts must preserve board size and exact snake/ladder counts: "
                f"{ref.board_id} vs {b.board_id}")


class LayoutSchedule:
    """Base class. ``layouts[i]`` is layout version i."""

    boundary_type = "none"

    def __init__(self, layouts: Sequence[BoardSpec]):
        _check_layout_family(layouts)
        self.layouts = list(layouts)

    def layout_for_episode(self, episode_index: int) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def layout_for_step(self, global_step: int, current: int) -> int:
        return current


class StaticSchedule(LayoutSchedule):
    boundary_type = "none"

    def __init__(self, board: BoardSpec):
        super().__init__([board])

    def layout_for_episode(self, episode_index: int) -> int:
        return 0


class EpisodeBoundarySchedule(LayoutSchedule):
    """Layout i is active for episodes in segment i. ``segment_lengths[i]`` episodes each;
    after the last segment the final layout stays active."""

    boundary_type = "episode"

    def __init__(self, layouts: Sequence[BoardSpec], segment_lengths: Sequence[int]):
        super().__init__(layouts)
        if len(segment_lengths) != len(self.layouts) or any(int(x) < 1 for x in segment_lengths):
            raise ValueError("need one positive segment length per layout")
        self.segment_lengths = [int(x) for x in segment_lengths]
        self.boundaries = []  # episode indices (0-based) at which a new layout starts
        acc = 0
        for length in self.segment_lengths[:-1]:
            acc += length
            self.boundaries.append(acc)

    @property
    def total_episodes(self) -> int:
        return sum(self.segment_lengths)

    def layout_for_episode(self, episode_index: int) -> int:
        v = 0
        for b in self.boundaries:
            if episode_index >= b:
                v += 1
        return v


class StepBoundarySchedule(LayoutSchedule):
    """Optional within-lifetime test: layout changes before the action with global step index
    ``change_steps[i]`` (0-based count of actions taken in the env's lifetime)."""

    boundary_type = "step"

    def __init__(self, layouts: Sequence[BoardSpec], change_steps: Sequence[int]):
        super().__init__(layouts)
        steps = [int(x) for x in change_steps]
        if len(steps) != len(self.layouts) - 1 or steps != sorted(steps) or len(set(steps)) != len(steps) \
                or any(x < 1 for x in steps):
            raise ValueError("change_steps must be strictly increasing positive ints, one per layout change")
        self.change_steps = steps

    def layout_for_episode(self, episode_index: int) -> int | None:
        return None  # episode boundaries never trigger changes in this schedule

    def layout_for_step(self, global_step: int, current: int) -> int:
        v = 0
        for c in self.change_steps:
            if global_step >= c:
                v += 1
        return max(v, current)


@dataclass
class LayoutChangeEvent:
    change_index: int
    boundary_type: str
    from_layout_version: int
    to_layout_version: int
    from_board_id: str
    to_board_id: str
    episode_index: int  # 0-based index of the episode in which the new layout is first active
    global_step: int  # number of actions taken in the env lifetime before the change
    step_in_episode: int  # 0 for episode-boundary changes

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class _EpisodeState:
    position: int = 1
    steps: int = 0
    done: bool = True
    total_reward: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class SmartDiceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, board: BoardSpec | None = None, *, schedule: LayoutSchedule | None = None,
                 mode: str = "static", rules: GameRules | None = None, rewards: RewardConfig | None = None):
        if mode not in ("static", "dynamic"):
            raise ValueError("mode must be 'static' or 'dynamic'")
        if mode == "static":
            if board is None or schedule is not None:
                raise ValueError("static mode takes exactly one fixed `board` and no schedule")
            schedule = StaticSchedule(board)
        else:
            if schedule is None or isinstance(schedule, StaticSchedule):
                raise ValueError("dynamic mode requires an EpisodeBoundarySchedule or StepBoundarySchedule")
        self.mode = mode
        self.schedule = schedule
        self.rules = rules or GameRules()
        self.rewards = rewards or RewardConfig()
        self.board_size = schedule.layouts[0].board_size
        self.max_steps = self.rules.step_limit(self.board_size)
        self.observation_space = spaces.Discrete(self.board_size, start=1)
        self.action_space = spaces.Discrete(6, start=1)
        self._layout_idx = 0
        self._episode_index = -1  # 0-based index of the current episode
        self._global_step = 0
        self._ep = _EpisodeState()
        self.layout_change_events: list[LayoutChangeEvent] = []

    # ---------------------------------------------------------------- accessors
    @property
    def board(self) -> BoardSpec:
        return self.schedule.layouts[self._layout_idx]

    @property
    def layout_version(self) -> int:
        return self._layout_idx

    @property
    def position(self) -> int:
        return self._ep.position

    @property
    def episode_index(self) -> int:
        return self._episode_index

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def steps_in_episode(self) -> int:
        return self._ep.steps

    @property
    def done(self) -> bool:
        return self._ep.done

    def _switch_layout(self, new_idx: int, boundary_type: str) -> None:
        if new_idx == self._layout_idx:
            return
        old, old_idx = self.board, self._layout_idx
        self._layout_idx = new_idx
        self.layout_change_events.append(LayoutChangeEvent(
            change_index=len(self.layout_change_events), boundary_type=boundary_type,
            from_layout_version=old_idx, to_layout_version=new_idx,
            from_board_id=old.board_id, to_board_id=self.board.board_id,
            episode_index=self._episode_index, global_step=self._global_step,
            step_in_episode=self._ep.steps if boundary_type == "step" else 0))

    def _info(self) -> dict[str, Any]:
        return {"board_id": self.board.board_id, "layout_version": self.layout_version, "mode": self.mode,
                "episode_index": self._episode_index, "step": self._ep.steps, "global_step": self._global_step}

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # environment is deterministic; seed kept for API compatibility
        self._episode_index += 1
        new_idx = self.schedule.layout_for_episode(self._episode_index)
        if new_idx is not None:
            self._switch_layout(new_idx, "episode")
        self._ep = _EpisodeState(position=1, steps=0, done=False)
        return 1, self._info()

    def step(self, action):
        if self._ep.done:
            raise EpisodeEndedError("episode has ended (terminated or truncated); call reset() first")
        action = int(action)
        # Optional step-boundary layout change: applied atomically BEFORE this action.
        self._switch_layout(self.schedule.layout_for_step(self._global_step, self._layout_idx), "step")
        t = transition(self.board, self.rules, self.rewards, self._ep.position, action)
        self._ep.position = t.next_state
        self._ep.steps += 1
        self._ep.total_reward += t.reward
        self._global_step += 1
        terminated = bool(t.terminated)
        truncated = (not terminated) and self._ep.steps >= self.max_steps
        self._ep.done = terminated or truncated
        info = self._info()
        info.update({"target_square": t.target_square, "event_type": t.event_type.value,
                     "jump_path": t.jump_path, "success": terminated, "episode_reward": self._ep.total_reward})
        return t.next_state, float(t.reward), terminated, truncated, info
