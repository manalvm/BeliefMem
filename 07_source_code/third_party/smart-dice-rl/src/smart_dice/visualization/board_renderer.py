"""Matplotlib board renderer and episode animator.

The renderer contains NO game rules: it draws ``env.board`` / ``env.position`` and the values
returned by ``env.step``. Episodes are produced by stepping a real :class:`SmartDiceEnv`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

from ..board import BoardSpec  # noqa: E402
from ..environment import SmartDiceEnv  # noqa: E402

LADDER, SNAKE, PLAYER, TRAIL = "#008300", "#e34948", "#2a78d6", "#9cc0ec"
SQUARE, SQUARE_ALT, EDGE, INK, INK2, SURFACE = "#f4f3ef", "#ebeae4", "#d4d3cd", "#0b0b0b", "#52514e", "#fcfcfb"


def grid_shape(n: int) -> tuple[int, int]:
    cols = 6 if n <= 36 else 10
    return cols, math.ceil(n / cols)


def square_xy(sq: int, n: int) -> tuple[float, float]:
    """Centre of square ``sq`` on a boustrophedon grid (square 1 bottom-left)."""
    cols, _ = grid_shape(n)
    r, c = divmod(sq - 1, cols)
    if r % 2 == 1:
        c = cols - 1 - c
    return c + 0.5, r + 0.5


def draw_board(ax, board: BoardSpec, position: int | None = None, trail: list[int] | None = None,
               title: str | None = None) -> None:
    n = board.board_size
    cols, rows = grid_shape(n)
    ax.clear()
    ax.set_facecolor(SURFACE)
    for sq in range(1, n + 1):
        x, y = square_xy(sq, n)
        face = SQUARE if (sq % 2) else SQUARE_ALT
        if sq == n:
            face = "#fdebc8"
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor=EDGE, linewidth=0.8))
        ax.text(x - 0.42, y + 0.40, str(sq), fontsize=6.5 if n > 50 else 7.5, color=INK2, va="top", ha="left")
    ax.text(*np.add(square_xy(1, n), (0, -0.18)), "START", ha="center", fontsize=6, color=INK2)
    ax.text(*np.add(square_xy(n, n), (0, -0.18)), "GOAL", ha="center", fontsize=6, color=INK2, fontweight="bold")
    for src, dst in board.ladders.items():
        (x0, y0), (x1, y1) = square_xy(src, n), square_xy(dst, n)
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=LADDER,
                                     linewidth=2.4, alpha=0.85, zorder=3))
        ax.text(x0, y0 - 0.3, f"L{src}->{dst}", fontsize=5.5, color=LADDER, ha="center", zorder=4)
    for src, dst in board.snakes.items():
        (x0, y0), (x1, y1) = square_xy(src, n), square_xy(dst, n)
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=SNAKE,
                                     linewidth=2.4, alpha=0.85, connectionstyle="arc3,rad=0.35", zorder=3))
        ax.text(x0, y0 - 0.3, f"S{src}->{dst}", fontsize=5.5, color=SNAKE, ha="center", zorder=4)
    if trail and len(trail) > 1:
        pts = np.array([square_xy(s, n) for s in trail])
        ax.plot(pts[:, 0], pts[:, 1], color=TRAIL, linewidth=1.4, zorder=4, alpha=0.9)
    if position is not None:
        x, y = square_xy(position, n)
        ax.add_patch(Circle((x, y), 0.28, facecolor=PLAYER, edgecolor="white", linewidth=2, zorder=6))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="bold")


@dataclass
class Frame:
    position: int
    action: int | None
    reward: float | None
    event: str
    step: int
    total_reward: float
    layout_version: int
    board: BoardSpec
    layout_changed: bool = False
    done: bool = False
    success: bool = False


def record_episode(env: SmartDiceEnv, policy: Callable[[int], int]) -> list[Frame]:
    """Run one episode in the REAL environment and record frames for rendering."""
    prev_layout = env.layout_version if env.episode_index >= 0 else None
    s, info = env.reset()
    changed = prev_layout is not None and info["layout_version"] != prev_layout
    frames = [Frame(s, None, None, "layout changed" if changed else "start", 0, 0.0, env.layout_version, env.board,
                    layout_changed=changed)]
    total = 0.0
    while not env.done:
        a = policy(s)
        s, r, term, trunc, info = env.step(a)
        total += r
        frames.append(Frame(s, a, r, info["event_type"], info["step"], total, env.layout_version, env.board,
                            done=term or trunc, success=term))
    return frames


def _panel_text(fr: Frame, header: str, mode: str, max_steps: int) -> str:
    act = "-" if fr.action is None else str(fr.action)
    rew = "-" if fr.reward is None else f"{fr.reward:+.0f}"
    status = "GOAL REACHED" if fr.success else ("TRUNCATED" if fr.done else "")
    return (f"{header}\nmode: {mode} | N={fr.board.board_size} | layout v{fr.layout_version}"
            f"{'  << LAYOUT CHANGED' if fr.layout_changed else ''}\n"
            f"step {fr.step}/{max_steps} | square {fr.position} | dice {act} | reward {rew} ({fr.event}) | "
            f"return {fr.total_reward:+.0f} {status}")


def animate_episodes(episodes: list[tuple[str, list[Frame]]], path: str | Path, mode: str, max_steps: int,
                     fps: int = 3) -> Path:
    """Animate one or more recorded episodes sequentially into a GIF."""
    seq = [(hdr, i, fr) for hdr, frames in episodes for i, fr in enumerate(frames)]
    fig, ax = plt.subplots(figsize=(6.4, 6.4 * 0.95))
    fig.patch.set_facecolor(SURFACE)

    def update(k):
        hdr, i, fr = seq[k]
        frames = dict(episodes)[hdr]
        trail = [f.position for f in frames[: i + 1]]
        draw_board(ax, fr.board, fr.position, trail)
        ax.set_title(_panel_text(fr, hdr, mode, max_steps), fontsize=7.8, loc="left", color=SNAKE
                     if fr.layout_changed else INK)
        return []

    anim = FuncAnimation(fig, update, frames=len(seq), interval=1000 // fps, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def episode_snapshot(episodes: list[tuple[str, list[Frame]]], path: str | Path, mode: str, max_steps: int,
                     suptitle: str) -> Path:
    """Side-by-side static PNG of the final state + full trail of each episode."""
    k = len(episodes)
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k, 5.6), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (hdr, frames) in zip(axes[0], episodes):
        fr = frames[-1]
        draw_board(ax, fr.board, fr.position, [f.position for f in frames])
        dice = " ".join(str(f.action) for f in frames[1:][:30]) + (" ..." if len(frames) > 31 else "")
        ax.set_title(_panel_text(fr, hdr, mode, max_steps) + f"\ndice sequence: {dice}", fontsize=7.2, loc="left")
    fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def board_figure(boards: list[BoardSpec], path: str | Path, suptitle: str) -> Path:
    fig, axes = plt.subplots(1, len(boards), figsize=(5.0 * len(boards), 5.2), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, b in zip(axes[0], boards):
        draw_board(ax, b, title=f"{b.board_id}\nN={b.board_size}, {b.n_snakes} snakes (red), "
                                f"{b.n_ladders} ladders (green), layout v{b.layout_version}")
    fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
