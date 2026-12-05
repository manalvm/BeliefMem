"""Experience logging with ONE schema shared by static and dynamic modes.

Tables written per run:
* transitions  (CSV.gz)  -- every training interaction
* episodes     (CSV.gz)  -- one row per training episode
* evaluations  (CSV.gz)  -- one row per greedy evaluation checkpoint (no learning)
* layout_changes (CSV)   -- one row per board-layout change event
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

TRANSITION_FIELDS = ["run_id", "board_id", "layout_version", "mode", "condition", "algorithm", "seed", "episode_id",
                     "step_id", "global_step", "state", "action", "target_square", "next_state", "reward",
                     "event_type", "terminated", "truncated", "success", "epsilon", "updates_enabled"]

EPISODE_FIELDS = ["run_id", "board_id", "layout_version", "mode", "condition", "algorithm", "seed", "board_size",
                  "episode_id", "episodes_since_change", "steps", "total_reward", "discounted_return", "success",
                  "terminated", "truncated", "epsilon", "n_ladders", "n_snakes", "n_overshoots", "updates_enabled"]

EVAL_FIELDS = ["run_id", "board_id", "layout_version", "mode", "condition", "algorithm", "seed", "board_size",
               "checkpoint_episode", "episodes_since_change", "phase", "n_eval_episodes", "success_rate",
               "mean_moves", "mean_moves_success", "mean_reward", "std_reward", "mean_discounted_return",
               "bfs_min_moves", "vi_greedy_reward", "vi_greedy_moves", "moves_gap_vs_bfs", "reward_gap_vs_vi"]

LAYOUT_CHANGE_FIELDS = ["run_id", "mode", "condition", "algorithm", "seed", "change_index", "boundary_type",
                        "from_layout_version", "to_layout_version", "from_board_id", "to_board_id", "episode_index",
                        "global_step", "step_in_episode"]


class ExperienceLogger:
    def __init__(self, log_transitions: bool = True):
        self.log_transitions = log_transitions
        self._transitions: list[tuple] = []
        self.episodes: list[dict[str, Any]] = []
        self.evaluations: list[dict[str, Any]] = []
        self.layout_changes: list[dict[str, Any]] = []

    def transition(self, row: tuple) -> None:
        if self.log_transitions:
            self._transitions.append(row)

    def episode(self, row: dict[str, Any]) -> None:
        self.episodes.append(row)

    def evaluation(self, row: dict[str, Any]) -> None:
        self.evaluations.append(row)

    def layout_change(self, row: dict[str, Any]) -> None:
        self.layout_changes.append(row)

    # ---------------------------------------------------------------- frames
    def transitions_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._transitions, columns=TRANSITION_FIELDS)

    def episodes_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.episodes, columns=EPISODE_FIELDS)

    def evaluations_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.evaluations, columns=EVAL_FIELDS)

    def layout_changes_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.layout_changes, columns=LAYOUT_CHANGE_FIELDS)

    def save(self, out_dir: str | Path) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"episodes": out / "episodes.csv.gz", "evaluations": out / "evaluations.csv.gz",
                 "layout_changes": out / "layout_changes.csv"}
        self.episodes_df().to_csv(paths["episodes"], index=False, compression="gzip")
        self.evaluations_df().to_csv(paths["evaluations"], index=False, compression="gzip")
        self.layout_changes_df().to_csv(paths["layout_changes"], index=False)
        if self.log_transitions:
            paths["transitions"] = out / "transitions.csv.gz"
            self.transitions_df().to_csv(paths["transitions"], index=False, compression="gzip")
        return paths
