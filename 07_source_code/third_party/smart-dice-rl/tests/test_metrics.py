import math

import numpy as np
import pandas as pd
import pytest

from smart_dice import generate_layout_family
from smart_dice.evaluation.metrics import (ConvergenceCriterion, convergence_episodes, dynamic_change_metrics,
                                           first_sustained, mean_std_ci)
from smart_dice.training import RunSpec, run_training


def _ev(rewards, success, moves=None, vi=100.0, bfs=3, start=0, step=10):
    n = len(rewards)
    moves = moves or [5] * n
    return pd.DataFrame({"checkpoint_episode": np.arange(start, start + n * step, step), "mean_reward": rewards,
                         "success_rate": success, "mean_moves_success": moves, "vi_greedy_reward": vi,
                         "bfs_min_moves": bfs})


def test_first_sustained_requires_k_consecutive():
    ev = _ev([0] * 6, [1] * 6)
    ok = pd.Series([False, True, False, True, True, True])
    assert first_sustained(ev, ok, 3) == 30
    assert math.isnan(first_sustained(ev, pd.Series([False] * 6), 3))
    # a run that reaches the end of the series with fewer than k remaining also counts
    assert first_sustained(ev, pd.Series([False] * 5 + [True]), 3) == 50


def test_convergence_criteria():
    ev = _ev([10, 96, 97, 100, 100, 100, 100], [1, 1, 1, 1, 1, 1, 1], moves=[9, 9, 4, 3, 3, 3, 3])
    c = convergence_episodes(ev, ConvergenceCriterion(consecutive=3, reward_tolerance=0.05))
    assert c["conv_episode_near_optimal"] == 10  # 96 >= 95
    assert c["conv_episode_bfs_length"] == 30
    never = convergence_episodes(_ev([10, 20, 30], [1, 0, 1]), ConvergenceCriterion(3, 0.05))
    assert math.isnan(never["conv_episode_near_optimal"])  # NaN, never fabricated


def test_mean_std_ci_handles_nan_and_small_n():
    st = mean_std_ci([1.0, 2.0, 3.0, float("nan")])
    assert st["n"] == 3 and st["mean"] == 2.0 and st["std"] == pytest.approx(1.0)
    assert st["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert math.isnan(mean_std_ci([float("nan")])["mean"])
    assert math.isnan(mean_std_ci([5.0])["ci95"])


def test_dynamic_change_metrics_from_real_run():
    fam = generate_layout_family(30, 3, 3, [21, 22, 23])
    res = run_training(RunSpec("d", "q_learning", 0, "continual", fam, [300, 300, 300], eval_interval=5,
                               log_transitions=False))
    m = dynamic_change_metrics(res.evaluations, res.logger.layout_changes_df(), ConvergenceCriterion(3, 0.05))
    assert list(m.change_index) == [0, 1] and list(m.change_episode) == [300, 600]
    ev = res.evaluations
    for row in m.itertuples():
        pre = ev[(ev.phase == "pre_change") & (ev.checkpoint_episode == row.change_episode)].iloc[0]
        post = ev[(ev.phase == "post_change") & (ev.checkpoint_episode == row.change_episode)].iloc[0]
        assert row.reward_drop == pytest.approx(pre.mean_reward - post.mean_reward)
        assert math.isnan(row.recovery_episodes) or 0 <= row.recovery_episodes <= 300
        assert row.segment_episodes == 300
