import numpy as np
import pytest

from smart_dice import BoardSpec, GameRules, RewardConfig, generate_board, generate_layout_family
from smart_dice.agents import (AgentConfig, ExpectedSarsaAgent, QLearningAgent, RandomAgent, SarsaAgent,
                               epsilon_greedy_probs, greedy_action)
from smart_dice.training import RunSpec, evaluate_policy, run_training

CFG = AgentConfig(alpha=0.5, gamma=0.9, epsilon_start=0.2, epsilon_min=0.01, epsilon_decay=0.5)


def test_q_table_shape_and_index_convention():
    ag = QLearningAgent(30, CFG)
    assert ag.q.shape == (30, 6) and ag.idx(1) == 0 and ag.idx(30) == 29


def test_q_learning_hand_calculated_update():
    ag = QLearningAgent(10, CFG, seed=0)
    ag.q[4] = [1.0, 3.0, 2.0, 0.0, -1.0, 0.5]  # state 5
    ag.q[1, 2] = 4.0  # Q(2, a=3)
    ag.step(2, 3, -1.0, 5, False, False)
    # target = -1 + 0.9 * max(Q(5,.)) = -1 + 2.7 = 1.7 ; Q <- 4 + 0.5 (1.7 - 4) = 2.85
    assert ag.q[1, 2] == pytest.approx(2.85)


def test_terminal_transition_uses_zero_bootstrap():
    for cls in (QLearningAgent, SarsaAgent, ExpectedSarsaAgent):
        ag = cls(10, CFG, seed=0)
        ag.q[9] = 0.0
        ag.q[8, 0] = 10.0
        nxt = ag.step(9, 1, 100.0, 10, True, False)
        assert nxt is None
        assert ag.q[8, 0] == pytest.approx(10 + 0.5 * (100 - 10))  # target = r exactly
        assert np.all(ag.q[9] == 0.0)


def test_truncation_bootstrap_convention():
    for cls in (QLearningAgent, ExpectedSarsaAgent):
        ag = cls(10, CFG, seed=0)
        ag.q[5] = 4.0  # all actions equal -> max = expectation = 4
        ag.step(3, 3, -1.0, 6, False, True)
        assert ag.q[2, 2] == pytest.approx(0.5 * (-1 + 0.9 * 4))
        ag2 = cls(10, AgentConfig(**{**CFG.to_dict(), "bootstrap_on_truncation": False}), seed=0)
        ag2.q[5] = 4.0
        ag2.step(3, 3, -1.0, 6, False, True)
        assert ag2.q[2, 2] == pytest.approx(0.5 * -1)


class _ScriptedSarsa(SarsaAgent):
    """SARSA whose behaviour policy returns a scripted action, to verify Q(s', a') uses that action."""

    def __init__(self, *a, scripted=2, **k):
        super().__init__(*a, **k)
        self.scripted = scripted

    def select_action(self, state):
        return self.scripted


def test_sarsa_uses_selected_next_action_not_max():
    ag = _ScriptedSarsa(10, CFG, seed=0, scripted=2)
    ag.q[4] = [1.0, -2.0, 2.0, 0.0, 5.0, 0.5]  # max is 5 (a=5) but behaviour picks a'=2 -> -2
    ag.q[1, 2] = 4.0
    nxt = ag.step(2, 3, -1.0, 5, False, False)
    assert nxt == 2  # the same a' is executed next
    # target = -1 + 0.9 * Q(5, 2) = -1 - 1.8 = -2.8 ; Q <- 4 + 0.5(-2.8 - 4) = 0.6
    assert ag.q[1, 2] == pytest.approx(0.6)
    ql = QLearningAgent(10, CFG, seed=0)
    ql.q[4], ql.q[1, 2] = ag.q[4], 4.0
    ql.step(2, 3, -1.0, 5, False, False)
    assert ql.q[1, 2] != pytest.approx(0.6)  # Q-learning would use max -> different value


def test_epsilon_greedy_probabilities_with_ties():
    row = np.array([1.0, 3.0, 3.0, 0.0, -1.0, 3.0])
    p = epsilon_greedy_probs(row, 0.3)
    assert p.sum() == pytest.approx(1.0)
    assert p[1] == p[2] == p[5] == pytest.approx(0.3 / 6 + 0.7 / 3)
    assert p[0] == p[3] == p[4] == pytest.approx(0.05)
    assert np.allclose(epsilon_greedy_probs(row, 0.0)[[1, 2, 5]], 1 / 3)


def test_expected_sarsa_hand_calculated_update():
    ag = ExpectedSarsaAgent(10, CFG, seed=0)  # epsilon 0.2
    ag.q[4] = [1.0, 3.0, 3.0, 0.0, -1.0, 2.0]
    ag.q[1, 2] = 4.0
    ag.step(2, 3, -1.0, 5, False, False)
    probs = np.full(6, 0.2 / 6)
    probs[[1, 2]] += 0.8 / 2
    expected = float(np.dot(probs, ag.q[4]))
    assert expected == pytest.approx(0.2 / 6 * 8 + 0.4 * 6)
    assert ag.q[1, 2] == pytest.approx(4 + 0.5 * (-1 + 0.9 * expected - 4))


def test_epsilon_greedy_exploration_frequencies():
    ag = QLearningAgent(10, AgentConfig(epsilon_start=0.3), seed=1)
    ag.q[0] = [0, 0, 0, 0, 0, 1.0]
    acts = np.array([ag.select_action(1) for _ in range(20000)])
    assert np.mean(acts == 6) == pytest.approx(0.7 + 0.3 / 6, abs=0.015)
    for a in range(1, 6):
        assert np.mean(acts == a) == pytest.approx(0.05, abs=0.01)
    ag.epsilon = 0.0
    assert {ag.select_action(1) for _ in range(200)} == {6}


def test_greedy_tie_breaking_is_random_but_reproducible():
    row = np.zeros(6)
    a = [greedy_action(row, np.random.default_rng(5)) for _ in range(1)]
    rng1, rng2 = np.random.default_rng(3), np.random.default_rng(3)
    s1 = [greedy_action(row, rng1) for _ in range(50)]
    s2 = [greedy_action(row, rng2) for _ in range(50)]
    assert s1 == s2 and len(set(s1)) > 1 and a[0] in range(1, 7)


def test_epsilon_decay_schedule():
    ag = QLearningAgent(10, CFG)
    eps = []
    for _ in range(6):
        eps.append(ag.epsilon)
        ag.end_episode()
    assert eps == pytest.approx([0.2, 0.1, 0.05, 0.025, 0.0125, 0.01])


def test_evaluation_does_not_update_q_or_epsilon():
    b = generate_board(30, 3, 3, 4)
    ag = QLearningAgent(30, AgentConfig(epsilon_start=0.5), seed=0)
    ag.q[:] = np.random.default_rng(0).normal(size=ag.q.shape)
    ag.q[29] = 0
    q0, eps0, rng_state = ag.q.copy(), ag.epsilon, ag.rng.bit_generator.state
    evaluate_policy(ag, b, GameRules(), RewardConfig(), 5, np.random.default_rng(1))
    assert np.array_equal(ag.q, q0) and ag.epsilon == eps0
    assert ag.rng.bit_generator.state == rng_state  # evaluation does not consume the training RNG


def test_random_agent_never_learns():
    b = generate_board(30, 3, 3, 4)
    res = run_training(RunSpec("r", "random", 0, "static", [b], [20], log_transitions=False))
    assert np.all(res.agent.q == 0)


@pytest.mark.parametrize("algo", ["q_learning", "sarsa", "expected_sarsa"])
def test_training_is_reproducible(algo):
    b = generate_board(30, 3, 3, 4)
    spec = dict(run_id="x", algorithm=algo, seed=3, condition="static", layouts=[b], segment_lengths=[150],
                eval_interval=50)
    r1, r2 = run_training(RunSpec(**spec)), run_training(RunSpec(**spec))
    assert np.array_equal(r1.agent.q, r2.agent.q)
    assert r1.episodes.equals(r2.episodes) and r1.evaluations.equals(r2.evaluations)
    r3 = run_training(RunSpec(**{**spec, "seed": 4}))
    assert not np.array_equal(r1.agent.q, r3.agent.q)


@pytest.mark.parametrize("algo", ["q_learning", "sarsa", "expected_sarsa"])
def test_agents_learn_simple_board(algo):
    b = BoardSpec(20, snakes={17: 4, 12: 2}, ladders={3: 11, 6: 14})
    res = run_training(RunSpec("x", algo, 0, "static", [b], [600],
                               AgentConfig(epsilon_decay=0.99), eval_interval=100, n_eval_episodes=3))
    final = res.evaluations.iloc[-1]
    assert final.success_rate == 1.0 and final.mean_moves == 2  # optimal: 1 -5-> 6 => 14 -6-> 20


def test_training_logs_do_not_leak_layout_into_agent():
    """The agent API only receives integer squares; verified by a spy agent."""
    seen = []

    class Spy(QLearningAgent):
        def select_action(self, state):
            seen.append(state)
            return super().select_action(state)

    from smart_dice import agents as agents_mod
    agents_mod.AGENTS["spy"] = Spy
    try:
        b = generate_board(30, 3, 3, 4)
        run_training(RunSpec("x", "spy", 0, "static", [b], [10], log_transitions=False))
    finally:
        del agents_mod.AGENTS["spy"]
    assert seen and all(isinstance(s, int) and 1 <= s <= 30 for s in seen)


# --------------------------------------------------------------- dynamic training conditions
@pytest.fixture
def fam():
    return generate_layout_family(30, 3, 3, [11, 12, 13])


def test_continual_preserves_q_table_across_change(fam):
    spec = RunSpec("c", "q_learning", 0, "continual", fam[:2], [100, 1], eval_interval=1000, log_transitions=False)
    res = run_training(spec)
    q_end_a = res.q_snapshots["end_layout0"]
    assert np.any(q_end_a != 0)
    # only one episode on layout B: Q differs from end-of-A only at the states visited in that episode
    changed_rows = np.flatnonzero(np.any(res.agent.q != q_end_a, axis=1))
    assert len(changed_rows) <= res.episodes.iloc[-1].steps
    post = res.evaluations[res.evaluations.phase == "post_change"].iloc[0]
    assert post.layout_version == 1 and post.checkpoint_episode == 100


def test_reset_on_change_is_explicit_and_separate(fam):
    spec = dict(algorithm="q_learning", seed=0, layouts=fam[:2], segment_lengths=[100, 1], eval_interval=1000,
                log_transitions=False)
    cont = run_training(RunSpec("c", condition="continual", **spec))
    reset = run_training(RunSpec("r", condition="reset_on_change", **spec))
    # identical up to the change, then reset run starts from a fresh table
    assert np.array_equal(cont.q_snapshots["end_layout0"], reset.q_snapshots["end_layout0"])
    nonzero_rows = np.flatnonzero(np.any(reset.agent.q != 0, axis=1))
    assert len(nonzero_rows) <= reset.episodes.iloc[-1].steps
    assert reset.episodes.iloc[-1].epsilon == 1.0  # epsilon restarted only in the reset baseline
    assert cont.episodes.iloc[-1].epsilon < 1.0
    assert set(cont.episodes.condition) == {"continual"} and set(reset.episodes.condition) == {"reset_on_change"}


def test_fixed_policy_stops_updating_after_first_layout(fam):
    res = run_training(RunSpec("f", "sarsa", 0, "fixed_policy", fam, [80, 20, 20], eval_interval=1000,
                               log_transitions=False))
    assert np.array_equal(res.q_snapshots["end_layout0"], res.agent.q)
    ep = res.episodes
    assert ep[ep.layout_version == 0].updates_enabled.all() and not ep[ep.layout_version > 0].updates_enabled.any()


def test_dynamic_run_logs_changes_and_pre_post_evals(fam):
    res = run_training(RunSpec("d", "expected_sarsa", 0, "continual", fam, [30, 30, 30], eval_interval=10))
    ch = res.logger.layout_changes_df()
    assert list(ch.episode_index) == [30, 60] and list(ch.to_layout_version) == [1, 2]
    ev = res.evaluations
    pre = ev[ev.phase == "pre_change"]
    post = ev[ev.phase == "post_change"]
    assert list(pre.layout_version) == [0, 1] and list(post.layout_version) == [1, 2]
    assert list(pre.checkpoint_episode) == list(post.checkpoint_episode) == [30, 60]
    ep = res.episodes
    assert list(ep.groupby("layout_version").size()) == [30, 30, 30]
    assert set(ep.board_size) == {30}
    tr = res.logger.transitions_df()
    assert len(tr) == ep.steps.sum() and set(tr.layout_version) == {0, 1, 2}
    assert len(res.references) == 3  # BFS/VI recomputed per layout


def test_optional_step_boundary_condition(fam):
    res = run_training(RunSpec("s", "q_learning", 0, "continual_step", fam[:2], [40], change_steps=[100]))
    ch = res.logger.layout_changes_df()
    assert len(ch) == 1 and ch.iloc[0].boundary_type == "step" and ch.iloc[0].global_step == 100
    tr = res.logger.transitions_df()
    assert (tr[tr.global_step < 100].layout_version == 0).all() and (tr[tr.global_step >= 100].layout_version == 1).all()
