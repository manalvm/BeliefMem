import numpy as np
import pytest

from smart_dice import (ACTIONS, BoardSpec, EpisodeEndedError, EventType, GameRules, RewardConfig, SmartDiceEnv,
                        transition)

R = RewardConfig()


def make_env(board, **rules):
    return SmartDiceEnv(board, rules=GameRules(**rules))


def test_reset_starts_at_square_one(small_board):
    env = make_env(small_board)
    obs, info = env.reset()
    assert obs == 1 and env.position == 1
    assert info["layout_version"] == 0 and info["mode"] == "static"


def test_observation_is_only_the_square(small_board):
    env = make_env(small_board)
    obs, _ = env.reset()
    assert isinstance(obs, int)
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(1)
    assert isinstance(obs, int) and env.observation_space.contains(obs)


@pytest.mark.parametrize("action", ACTIONS)
def test_actions_map_to_dice_values(action):
    board = BoardSpec(30, snakes={}, ladders={})
    env = make_env(board)
    env.reset()
    obs, r, term, trunc, info = env.step(action)
    assert obs == 1 + action
    assert info["target_square"] == 1 + action
    assert env.action_space.contains(action)
    assert not env.action_space.contains(0) and not env.action_space.contains(7)


def test_invalid_action_values_rejected(small_board):
    env = make_env(small_board)
    env.reset()
    for bad in (0, 7, -1):
        with pytest.raises(ValueError):
            env.step(bad)


def test_ordinary_move(small_board):
    t = transition(small_board, GameRules(), R, 1, 1)
    assert (t.next_state, t.reward, t.event_type, t.terminated) == (2, -1.0, EventType.NORMAL, False)


def test_ladder_transition(small_board):
    t = transition(small_board, GameRules(), R, 1, 2)  # 1+2 = 3 -> ladder to 11
    assert t.target_square == 3 and t.next_state == 11
    assert t.event_type == EventType.LADDER and t.reward == 20.0


def test_snake_transition(small_board):
    t = transition(small_board, GameRules(), R, 14, 3)  # 17 -> snake to 4
    assert t.target_square == 17 and t.next_state == 4
    assert t.event_type == EventType.SNAKE and t.reward == -20.0


def test_goal_terminates_with_single_event_reward(small_board):
    env = make_env(small_board)
    env.reset()
    env._ep.position = 15  # direct placement for the unit test only
    obs, r, term, trunc, info = env.step(5)
    assert obs == 20 and term and not trunc and r == 100.0  # +100 only, not +100-1
    assert info["event_type"] == "goal" and info["success"]


def test_overshoot_stays_penalised_and_counts_step(small_board):
    env = make_env(small_board)
    env.reset()
    env._ep.position = 18
    obs, r, term, trunc, info = env.step(5)  # 23 > 20
    assert obs == 18 and r == -10.0 and not term and not trunc
    assert info["event_type"] == "overshoot" and info["target_square"] == 23
    assert env.steps_in_episode == 1


def test_overshoot_bounce_back_is_opt_in(small_board):
    t = transition(small_board, GameRules(overshoot_rule="bounce_back"), R, 18, 5)  # 23 -> 20-3 = 17 -> snake 4
    assert t.next_state == 4 and t.event_type == EventType.SNAKE
    t2 = transition(small_board, GameRules(overshoot_rule="bounce_back"), R, 19, 3)  # 22 -> 18
    assert t2.next_state == 18 and t2.event_type == EventType.OVERSHOOT and t2.reward == -10.0
    with pytest.raises(ValueError):
        GameRules(overshoot_rule="clamp")


def test_ladder_and_snake_rewards_are_exclusive(small_board):
    assert transition(small_board, GameRules(), R, 1, 2).reward == 20.0  # not 20 - 1
    assert transition(small_board, GameRules(), R, 11, 1).reward == -20.0  # 12 -> 2, not -20 - 1


def test_reward_values_match_event_types_for_all_transitions(small_board):
    expected = {EventType.NORMAL: -1, EventType.LADDER: 20, EventType.SNAKE: -20, EventType.GOAL: 100,
                EventType.OVERSHOOT: -10}
    seen = set()
    for s in range(1, 20):
        for a in ACTIONS:
            t = transition(small_board, GameRules(), R, s, a)
            assert t.reward == expected[t.event_type]
            seen.add(t.event_type)
    assert seen == set(expected)


def test_custom_reward_config_is_used(small_board):
    custom = RewardConfig(goal=1.0, ladder=0.0, snake=0.0, normal=0.0, overshoot=0.0)
    assert transition(small_board, GameRules(), custom, 15, 5).reward == 1.0
    assert transition(small_board, GameRules(), custom, 1, 2).reward == 0.0


def test_step_limit_truncates_without_extra_penalty(small_board):
    env = make_env(small_board, max_steps=3)
    env.reset()
    env._ep.position = 18
    rewards = []
    for i in range(3):
        obs, r, term, trunc, info = env.step(6)  # always overshoots
        rewards.append(r)
    assert rewards == [-10.0, -10.0, -10.0]
    assert trunc and not term and not info["success"]


def test_default_step_limit_is_4N(small_board):
    assert make_env(small_board).max_steps == 80


def test_no_action_after_episode_end(small_board):
    env = make_env(small_board)
    env.reset()
    env._ep.position = 15
    env.step(5)
    with pytest.raises(EpisodeEndedError):
        env.step(1)
    env.reset()
    env.step(1)  # works again after reset


def test_step_before_first_reset_raises(small_board):
    with pytest.raises(EpisodeEndedError):
        make_env(small_board).step(1)


def test_no_jump_chaining_by_default(chain_board):
    t = transition(chain_board, GameRules(), R, 1, 2)  # 3 -> 8 (which is another ladder source)
    assert t.next_state == 8 and t.jump_path == (8,)


def test_jump_chaining_when_enabled(chain_board):
    t = transition(chain_board, GameRules(chain_jumps=True), R, 1, 2)
    assert t.next_state == 15 and t.jump_path == (8, 15)
    assert t.reward == 20.0  # one event reward per action even when chained


def test_terminal_state_cannot_act(small_board):
    with pytest.raises(ValueError):
        transition(small_board, GameRules(), R, 20, 1)


def test_example_manual_episode(small_board):
    """Manual verification of a full example episode: 1 -2-> 3(ladder)->11 -3-> 14 -6-> 20."""
    env = make_env(small_board)
    env.reset()
    trace = [env.step(a)[:3] for a in (2, 3, 6)]
    assert trace == [(11, 20.0, False), (14, -1.0, False), (20, 100.0, True)]
