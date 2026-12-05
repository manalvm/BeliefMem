"""Breadth-first search over the board transition graph (evaluation reference ONLY).

Edges are produced by the canonical :func:`smart_dice.rules.transition`, so BFS obeys exactly
the same movement, overshoot and jump rules as the RL environment. BFS minimises the number
of moves; it is never used to train or guide the agents.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..board import BoardSpec
from ..rewards import RewardConfig
from ..rules import ACTIONS, GameRules, transition


@dataclass(frozen=True)
class BFSResult:
    reachable: bool
    min_moves: int | None  # None when the goal is unreachable
    path: tuple[int, ...]  # squares visited after each action, starting with 1
    actions: tuple[int, ...]  # dice values along the optimal path


def bfs_shortest_path(board: BoardSpec, rules: GameRules | None = None, rewards: RewardConfig | None = None,
                      start: int = 1) -> BFSResult:
    rules = rules or GameRules()
    rewards = rewards or RewardConfig()  # rewards do not affect BFS, but transition() needs them
    n = board.board_size
    parent: dict[int, tuple[int, int] | None] = {start: None}
    queue = deque([start])
    while queue:
        s = queue.popleft()
        if s == n:
            break
        for a in ACTIONS:  # deterministic action order -> deterministic tie-breaking
            t = transition(board, rules, rewards, s, a)
            if t.next_state not in parent:
                parent[t.next_state] = (s, a)
                queue.append(t.next_state)
    if n not in parent:
        return BFSResult(False, None, (start,), ())
    path, actions = [n], []
    node = n
    while parent[node] is not None:
        prev, a = parent[node]
        path.append(prev)
        actions.append(a)
        node = prev
    path.reverse()
    actions.reverse()
    return BFSResult(True, len(actions), tuple(path), tuple(actions))


def bfs_distances_to_goal(board: BoardSpec, rules: GameRules | None = None) -> dict[int, int]:
    """Minimum number of moves from every square that can reach the goal (by forward BFS per state)."""
    rules = rules or GameRules()
    out: dict[int, int] = {board.board_size: 0}
    for s in range(1, board.board_size):
        r = bfs_shortest_path(board, rules, start=s)
        if r.reachable:
            out[s] = r.min_moves
    return out
