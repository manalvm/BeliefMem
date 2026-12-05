import pytest

from smart_dice import (BoardSpec, EpisodeBoundarySchedule, SmartDiceEnv, StepBoundarySchedule,
                        generate_layout_family)


@pytest.fixture
def family():
    return generate_layout_family(30, 3, 3, [101, 102, 103])


def run_episode(env, action=6):
    env.reset()
    while not env.done:
        env.step(action)


def test_episode_boundary_changes_only_at_configured_boundaries(family):
    env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(family, [3, 2, 4]))
    versions = []
    for _ in range(9):
        _, info = env.reset()
        versions.append(info["layout_version"])
        # layout must stay constant within the episode
        while not env.done:
            _, _, _, _, step_info = env.step(6)
            assert step_info["layout_version"] == versions[-1]
    assert versions == [0, 0, 0, 1, 1, 2, 2, 2, 2]


def test_layout_changes_preserve_n_and_counts(family):
    env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(family, [1, 1, 1]))
    for _ in range(3):
        env.reset()
        b = env.board
        assert (b.board_size, b.n_snakes, b.n_ladders) == (30, 3, 3)


def test_schedule_rejects_mismatched_families(family):
    other = generate_layout_family(50, 5, 5, [1])
    with pytest.raises(ValueError):
        EpisodeBoundarySchedule([family[0], other[0]], [1, 1])
    fewer = BoardSpec(30, snakes={10: 3}, ladders={4: 20, 6: 22, 8: 25})
    with pytest.raises(ValueError):
        EpisodeBoundarySchedule([family[0], fewer], [1, 1])


def test_changes_are_logged(family):
    env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(family, [2, 2, 2]))
    for _ in range(6):
        run_episode(env)
    ev = env.layout_change_events
    assert [(e.from_layout_version, e.to_layout_version, e.episode_index) for e in ev] == [(0, 1, 2), (1, 2, 4)]
    assert all(e.boundary_type == "episode" and e.step_in_episode == 0 for e in ev)
    assert ev[0].to_board_id == family[1].board_id


def test_player_state_valid_after_change(family):
    env = SmartDiceEnv(mode="dynamic", schedule=EpisodeBoundarySchedule(family, [1, 1, 1]))
    for _ in range(3):
        obs, _ = env.reset()
        assert obs == 1


def test_static_mode_never_changes(family):
    env = SmartDiceEnv(family[0])
    for _ in range(5):
        run_episode(env)
    assert env.layout_change_events == [] and env.board is family[0]


def test_mode_argument_validation(family):
    with pytest.raises(ValueError):
        SmartDiceEnv(mode="dynamic")
    with pytest.raises(ValueError):
        SmartDiceEnv(family[0], mode="dynamic")
    with pytest.raises(ValueError):
        SmartDiceEnv(mode="static", schedule=EpisodeBoundarySchedule(family, [1, 1, 1]))


def test_step_boundary_change_is_atomic_and_does_not_move_player(family):
    env = SmartDiceEnv(mode="dynamic", schedule=StepBoundarySchedule(family[:2], change_steps=[2]))
    env.reset()
    env.step(1)
    env.step(1)  # global steps 0, 1 under layout 0
    pos_before = env.position
    assert env.layout_version == 0 and env.layout_change_events == []
    # change happens just before the 3rd action; position untouched by the change itself
    _, _, _, _, info = env.step(1)
    assert info["layout_version"] == 1
    e = env.layout_change_events[0]
    assert (e.boundary_type, e.global_step, e.step_in_episode) == ("step", 2, 2)
    assert pos_before == 3  # 1 -> 2 -> 3, no automatic move at the change
    # subsequent episodes keep the new layout (no episode-boundary changes in this schedule)
    run_episode(env)
    assert env.layout_version == 1


def test_step_schedule_validation(family):
    with pytest.raises(ValueError):
        StepBoundarySchedule(family, [5])
    with pytest.raises(ValueError):
        StepBoundarySchedule(family, [5, 5])
