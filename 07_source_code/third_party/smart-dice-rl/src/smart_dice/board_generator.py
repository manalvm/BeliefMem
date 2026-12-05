"""Deterministic, seed-controlled board generator with bounded generate-and-validate.

The same (board_size, snake_count, ladder_count, seed, options) always yields the same board.
A board is accepted only if it passes :meth:`BoardSpec.validate` and the goal is reachable
from square 1 under the canonical rules (checked with BFS). Optionally (``require_goal_aligned``)
it also rejects boards whose reward-optimal policy (Value Iteration with ``alignment_gamma``)
does not reach the goal, e.g. because a ladder->ladder->snake loop yields positive reward.
That option is a board-*selection* constraint, never a change to game mechanics; it is
documented in the README and recorded in every board JSON's generation metadata.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .board import GENERATION_VERSION, BoardSpec, BoardValidationError
from .planning.bfs import bfs_shortest_path
from .planning.value_iteration import value_iteration
from .rewards import RewardConfig
from .rules import GameRules


class BoardGenerationError(RuntimeError):
    """Raised when no valid board can be generated within the attempt budget."""


@dataclass(frozen=True)
class GeneratorOptions:
    max_attempts: int = 1000
    max_jump_retries: int = 200  # per individual snake/ladder placement
    require_goal_aligned: bool = True
    alignment_gamma: float = 0.99


def _sample_layout(rng: np.random.Generator, n: int, n_snakes: int, n_ladders: int,
                   opts: GeneratorOptions) -> tuple[dict[int, int], dict[int, int]] | None:
    used: set[int] = set()
    ladders: dict[int, int] = {}
    snakes: dict[int, int] = {}
    # interior squares are 2..N-1; ladders need src < dst, snakes need dst < src
    for kind, count in (("ladder", n_ladders), ("snake", n_snakes)):
        for _ in range(count):
            for _retry in range(opts.max_jump_retries):
                a, b = (int(x) for x in rng.integers(2, n, size=2))  # in [2, N-1]
                if a == b or a in used or b in used:
                    continue
                lo, hi = min(a, b), max(a, b)
                if kind == "ladder":
                    ladders[lo] = hi
                else:
                    snakes[hi] = lo
                used.update((a, b))
                break
            else:
                return None
    return snakes, ladders


def generate_board(board_size: int, snake_count: int, ladder_count: int, seed: int,
                   rules: GameRules | None = None, rewards: RewardConfig | None = None,
                   options: GeneratorOptions | None = None, layout_version: int = 0,
                   exclude_layouts: list[BoardSpec] | None = None) -> BoardSpec:
    """Generate a valid board deterministically from ``seed``.

    ``exclude_layouts``: layouts that must not be reproduced (used for dynamic schedules so
    that consecutive layouts genuinely differ). Raises BoardGenerationError after
    ``options.max_attempts`` failed attempts instead of looping forever.
    """
    rules = rules or GameRules()
    rewards = rewards or RewardConfig()
    opts = options or GeneratorOptions()
    n_interior = board_size - 2
    if 2 * (snake_count + ladder_count) > n_interior:
        raise BoardGenerationError(
            f"cannot place {snake_count} snakes + {ladder_count} ladders with distinct endpoints on "
            f"{n_interior} interior squares")
    rng = np.random.default_rng(seed)
    reasons: dict[str, int] = {}
    for _attempt in range(opts.max_attempts):
        sampled = _sample_layout(rng, board_size, snake_count, ladder_count, opts)
        if sampled is None:
            reasons["placement"] = reasons.get("placement", 0) + 1
            continue
        snakes, ladders = sampled
        try:
            board = BoardSpec(board_size, snakes, ladders, generation_seed=seed,
                              generation_version=GENERATION_VERSION, layout_version=layout_version)
        except BoardValidationError:
            reasons["validation"] = reasons.get("validation", 0) + 1
            continue
        if exclude_layouts and any(board.same_layout(x) for x in exclude_layouts):
            reasons["duplicate_layout"] = reasons.get("duplicate_layout", 0) + 1
            continue
        if not bfs_shortest_path(board, rules, rewards).reachable:
            reasons["unreachable"] = reasons.get("unreachable", 0) + 1
            continue
        if opts.require_goal_aligned:
            vi = value_iteration(board, rules, rewards, gamma=opts.alignment_gamma)
            if not vi.greedy_reaches_goal:
                reasons["reward_goal_misaligned"] = reasons.get("reward_goal_misaligned", 0) + 1
                continue
        return board
    raise BoardGenerationError(
        f"no valid board for N={board_size}, snakes={snake_count}, ladders={ladder_count}, seed={seed} "
        f"after {opts.max_attempts} attempts; rejection counts: {reasons}")


def generate_layout_family(board_size: int, snake_count: int, ladder_count: int, seeds: list[int],
                           rules: GameRules | None = None, rewards: RewardConfig | None = None,
                           options: GeneratorOptions | None = None) -> list[BoardSpec]:
    """Layouts A, B, C, ... for a dynamic schedule: same N and exact counts, distinct positions.

    Layout i is generated from ``seeds[i]`` with ``layout_version=i`` and must differ from all
    previously generated layouts in the family.
    """
    family: list[BoardSpec] = []
    for i, seed in enumerate(seeds):
        family.append(generate_board(board_size, snake_count, ladder_count, seed, rules, rewards, options,
                                     layout_version=i, exclude_layouts=family))
    return family
