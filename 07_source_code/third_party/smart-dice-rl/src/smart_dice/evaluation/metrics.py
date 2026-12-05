"""Metrics computed ONLY from saved run logs (episodes.csv / evaluations.csv).

Convergence criteria (evaluated on GREEDY evaluation checkpoints, never on training episodes):

* ``near_optimal`` (primary): the first checkpoint that begins a run of ``K`` consecutive checkpoints
  where greedy success rate == 1.0 AND mean greedy episode reward >= R_VI - tol * |R_VI|.
  R_VI is the undiscounted episode reward of the Value-Iteration policy on the same layout, reward
  table and gamma (the objective the agents optimise). Defaults: K = 5, tol = 0.05.
* ``bfs_length`` (secondary): same, but the condition is success == 1.0 AND mean moves of successful
  greedy episodes == BFS minimum number of moves. Because BFS minimises moves while the agents
  maximise discounted reward, this criterion is legitimately "not reached" on some boards.

Convergence episode = number of training episodes completed at that first checkpoint. If the
criterion is never met it is NaN ("not reached") -- never imputed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# two-sided 95% Student-t quantiles t_{0.975, df} for df = 1..30 (standard statistical table)
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]


@dataclass(frozen=True)
class ConvergenceCriterion:
    consecutive: int = 5
    reward_tolerance: float = 0.05


def t_quantile_975(df: int) -> float:
    if df < 1:
        return float("nan")
    return _T975[df - 1] if df <= len(_T975) else 1.96


def mean_std_ci(values) -> dict[str, float]:
    x = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    n = len(x)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": float("nan"), "n": 0}
    std = float(x.std(ddof=1)) if n > 1 else float("nan")
    ci = t_quantile_975(n - 1) * std / math.sqrt(n) if n > 1 else float("nan")
    return {"mean": float(x.mean()), "std": std, "ci95": ci, "n": n}


def _condition_near_optimal(ev: pd.DataFrame, tol: float) -> pd.Series:
    thr = ev.vi_greedy_reward - tol * ev.vi_greedy_reward.abs()
    return (ev.success_rate >= 1.0) & (ev.mean_reward >= thr - 1e-9)


def _condition_bfs_length(ev: pd.DataFrame) -> pd.Series:
    return (ev.success_rate >= 1.0) & (np.isclose(ev.mean_moves_success, ev.bfs_min_moves))


def first_sustained(ev: pd.DataFrame, ok: pd.Series, k: int, x_col: str = "checkpoint_episode") -> float:
    """x of the first checkpoint starting a run of k consecutive True values. If fewer than k
    checkpoints remain at the end of the series, a run reaching the end also counts."""
    vals = ok.to_numpy()
    xs = ev[x_col].to_numpy()
    n = len(vals)
    for i in range(n):
        if vals[i]:
            j = min(n, i + k)
            if vals[i:j].all() and (j - i == k or j == n):
                return float(xs[i])
    return float("nan")


def convergence_episodes(evals: pd.DataFrame, crit: ConvergenceCriterion = ConvergenceCriterion()) -> dict:
    ev = evals.sort_values("checkpoint_episode").reset_index(drop=True)
    return {
        "conv_episode_near_optimal": first_sustained(ev, _condition_near_optimal(ev, crit.reward_tolerance),
                                                     crit.consecutive),
        "conv_episode_bfs_length": first_sustained(ev, _condition_bfs_length(ev), crit.consecutive),
    }


def static_run_summary(episodes: pd.DataFrame, evals: pd.DataFrame, final_window: int = 100,
                       crit: ConvergenceCriterion = ConvergenceCriterion()) -> dict:
    """One row per static run. 'train_*' = training episodes (epsilon-greedy, learning);
    'eval_*' = final greedy evaluation (epsilon=0, no learning)."""
    last = episodes.tail(final_window)
    succ = last[last.success]
    fin = evals.sort_values("checkpoint_episode").iloc[-1]
    row = {
        "n_train_episodes": len(episodes),
        "train_total_steps": int(episodes.steps.sum()),
        f"train_last{final_window}_mean_moves_all": float(last.steps.mean()),
        f"train_last{final_window}_mean_moves_success": float(succ.steps.mean()) if len(succ) else float("nan"),
        f"train_last{final_window}_success_rate": float(last.success.mean()),
        f"train_last{final_window}_mean_reward": float(last.total_reward.mean()),
        "train_all_mean_moves": float(episodes.steps.mean()),
        "train_all_success_rate": float(episodes.success.mean()),
        "train_all_mean_reward": float(episodes.total_reward.mean()),
        "eval_final_success_rate": float(fin.success_rate),
        "eval_final_mean_moves_all": float(fin.mean_moves),
        "eval_final_mean_moves_success": float(fin.mean_moves_success),
        "eval_final_mean_reward": float(fin.mean_reward),
        "bfs_min_moves": float(fin.bfs_min_moves),
        "vi_greedy_reward": float(fin.vi_greedy_reward),
        "vi_greedy_moves": float(fin.vi_greedy_moves),
        "eval_moves_gap_vs_bfs": float(fin.moves_gap_vs_bfs),
        "eval_reward_gap_vs_vi": float(fin.reward_gap_vs_vi),
    }
    row.update(convergence_episodes(evals, crit))
    return row


def aggregate(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    """mean / std / 95% CI / n over seeds, plus count of non-NaN values (e.g. converged seeds)."""
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["n_seeds"] = len(g)
        for c in value_cols:
            st = mean_std_ci(g[c].tolist())
            row[f"{c}_mean"], row[f"{c}_std"], row[f"{c}_ci95"] = st["mean"], st["std"], st["ci95"]
            row[f"{c}_n_defined"] = st["n"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ dynamic mode
def dynamic_change_metrics(evals: pd.DataFrame, changes: pd.DataFrame,
                           crit: ConvergenceCriterion = ConvergenceCriterion(consecutive=3)) -> pd.DataFrame:
    """One row per layout change.

    * pre_*:  greedy eval on the OLD layout right before the change.
    * post_*: greedy eval on the NEW layout right after the change, BEFORE any learning on it.
    * reward_drop = pre_reward - post_reward.
    * recovery_episodes: training episodes after the change until the near-optimal criterion
      (relative to the NEW layout's VI reference) holds for ``crit.consecutive`` checkpoints.
    * success_recovery_episodes: until greedy success rate >= pre-change success rate (sustained).
    * end_*: greedy eval at the end of the new layout's segment.
    NaN = not reached within the segment.
    """
    rows = []
    ev = evals.sort_values(["checkpoint_episode"], kind="stable").reset_index(drop=True)
    changes = changes.sort_values("episode_index").reset_index(drop=True)
    change_eps = list(changes.episode_index) + [np.inf]
    for i, ch in enumerate(changes.itertuples()):
        pre = ev[(ev.phase == "pre_change") & (ev.checkpoint_episode == ch.episode_index)
                 & (ev.layout_version == ch.from_layout_version)]
        post = ev[(ev.phase == "post_change") & (ev.checkpoint_episode == ch.episode_index)
                  & (ev.layout_version == ch.to_layout_version)]
        if pre.empty or post.empty:
            continue
        pre, post = pre.iloc[0], post.iloc[0]
        # all greedy evals on the new layout from the post-change checkpoint up to the next change
        # (the next change's pre_change row is still on this layout); post_change row comes first.
        seg = ev[(ev.layout_version == ch.to_layout_version) & (ev.checkpoint_episode >= ch.episode_index)
                 & (ev.checkpoint_episode <= change_eps[i + 1])
                 & ~((ev.phase == "post_change") & (ev.checkpoint_episode > ch.episode_index))]
        seg = seg.reset_index(drop=True)
        ok_opt = _condition_near_optimal(seg, crit.reward_tolerance)
        ok_succ = seg.success_rate >= pre.success_rate
        end = seg.iloc[-1]
        rows.append({
            "change_index": ch.change_index, "from_layout_version": ch.from_layout_version,
            "to_layout_version": ch.to_layout_version, "change_episode": ch.episode_index,
            "pre_reward": pre.mean_reward, "pre_success_rate": pre.success_rate, "pre_moves": pre.mean_moves,
            "post_reward": post.mean_reward, "post_success_rate": post.success_rate, "post_moves": post.mean_moves,
            "reward_drop": pre.mean_reward - post.mean_reward,
            "success_drop": pre.success_rate - post.success_rate,
            "new_layout_vi_reward": post.vi_greedy_reward, "new_layout_bfs_moves": post.bfs_min_moves,
            "post_reward_gap_vs_vi": post.reward_gap_vs_vi,
            "recovery_episodes": first_sustained(seg, ok_opt, crit.consecutive, "episodes_since_change"),
            "success_recovery_episodes": first_sustained(seg, ok_succ, crit.consecutive, "episodes_since_change"),
            "end_reward": end.mean_reward, "end_success_rate": end.success_rate,
            "end_reward_gap_vs_vi": end.reward_gap_vs_vi, "segment_episodes": int(end.episodes_since_change),
        })
    return pd.DataFrame(rows)


def rolling_mean(x: pd.Series, window: int) -> pd.Series:
    return x.rolling(window, min_periods=1).mean()
