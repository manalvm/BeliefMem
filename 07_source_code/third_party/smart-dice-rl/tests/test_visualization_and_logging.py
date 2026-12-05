import numpy as np
import pandas as pd

from smart_dice import GameRules, RewardConfig, SmartDiceEnv, generate_layout_family, transition
from smart_dice.logs import EPISODE_FIELDS, EVAL_FIELDS, TRANSITION_FIELDS
from smart_dice.training import RunSpec, run_training
from smart_dice.visualization.board_renderer import grid_shape, record_episode, square_xy


def test_recorded_frames_follow_canonical_transitions():
    b = generate_layout_family(30, 3, 3, [7])[0]
    env = SmartDiceEnv(b)
    rng = np.random.default_rng(0)
    frames = record_episode(env, lambda s: int(rng.integers(1, 7)))
    for prev, fr in zip(frames, frames[1:]):
        t = transition(b, GameRules(), RewardConfig(), prev.position, fr.action)
        assert (t.next_state, t.reward, t.event_type.value) == (fr.position, fr.reward, fr.event)
    assert frames[-1].done


def test_record_episode_flags_layout_change():
    from smart_dice import EpisodeBoundarySchedule
    fam = generate_layout_family(30, 3, 3, [7, 8])
    env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(fam, [1, 1]))
    first = record_episode(env, lambda s: 6)
    second = record_episode(env, lambda s: 6)
    assert not first[0].layout_changed and second[0].layout_changed and second[0].layout_version == 1


def test_square_layout_covers_board_uniquely():
    for n in (30, 50, 100):
        cols, rows = grid_shape(n)
        pts = {square_xy(s, n) for s in range(1, n + 1)}
        assert len(pts) == n and all(0 < x < cols and 0 < y < rows for x, y in pts)


def test_same_log_schema_in_static_and_dynamic(tmp_path):
    fam = generate_layout_family(30, 3, 3, [7, 8])
    st = run_training(RunSpec("s", "sarsa", 0, "static", fam[:1], [20], eval_interval=10))
    dy = run_training(RunSpec("d", "sarsa", 0, "continual", fam, [10, 10], eval_interval=10))
    for res, d in ((st, tmp_path / "s"), (dy, tmp_path / "d")):
        res.logger.save(d)
        assert list(pd.read_csv(d / "transitions.csv.gz").columns) == TRANSITION_FIELDS
        assert list(pd.read_csv(d / "episodes.csv.gz").columns) == EPISODE_FIELDS
        assert list(pd.read_csv(d / "evaluations.csv.gz").columns) == EVAL_FIELDS
    ep = pd.read_csv(tmp_path / "d" / "episodes.csv.gz")
    assert set(ep["mode"]) == {"dynamic"} and set(pd.read_csv(tmp_path / "s" / "episodes.csv.gz")["mode"]) == {"static"}
