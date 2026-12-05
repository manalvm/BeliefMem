import numpy as np
import pytest
from smart_dice import BoardSpec, generate_board, generate_layout_family
from smart_dice.planning import bfs_shortest_path

from boardmem.agents import BayesPlanner
from boardmem.env import (GOAL_REACHING_REWARDS, Regime, TransitionBank, board_successor_table,
                          check_smart_dice_version, consistency_labels, generate_history,
                          kernel_from_successors, slip_weights, successor_table_from_jumps)
from boardmem.heuristics import HEURISTICS
from boardmem.oracle import SubsetEvaluator, beam_oracle, exact_oracle, greedy_oracle
from boardmem.planning import evaluate_policy, greedy_policy


def board(n=30, seed=3):
    s, l = {30: (3, 3), 50: (5, 5), 100: (8, 8)}[n]
    return generate_board(n, s, l, seed, rewards=GOAL_REACHING_REWARDS)


def test_pinned_smart_dice():
    check_smart_dice_version()


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_slip_weights(p):
    W = slip_weights(p)
    assert np.allclose(W.sum(1), 1)
    assert W[0, 0] == 0 and W[5, 2] == 0  # cancelled slips at the dice edges
    assert np.isclose(W[2, 0], p / 2) and np.isclose(W[2, 2], p / 2)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n", [30, 50, 100])
def test_native_successor_table_matches_canonical_smart_dice(n, seed):
    b = board(n, seed)
    assert np.array_equal(board_successor_table(b), successor_table_from_jumps(n, dict(b.jumps)))


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_kernel_rows_are_distributions(p):
    P = Regime(board(), p).P
    assert np.allclose(P[1:, 1:, :].sum(-1), 1)


@pytest.mark.parametrize("seed", range(6))
def test_optimal_policy_matches_bfs_at_p0(seed):
    b = board(30, seed)
    reg = Regime(b, 0.0)
    pi, _ = greedy_policy(reg.P, 120)
    J, succ = evaluate_policy(reg.P, pi, 120)
    L = bfs_shortest_path(b).min_moves
    assert succ == 1.0 and J == -(L - 1)  # -1 per non-terminal move, 0 for the goal move


@pytest.mark.parametrize("p", [0.1, 0.2])
def test_exact_evaluation_matches_monte_carlo(p):
    reg = Regime(board(30, 4), p)
    pi, _ = greedy_policy(reg.P, 120)
    J, _ = evaluate_policy(reg.P, pi, 120)
    rng = np.random.default_rng(0)
    rets = []
    for _ in range(4000):
        s, G = 1, 0.0
        for _ in range(120):
            s = reg.sample_next(s, int(pi[s]), rng)
            if s == 30:
                break
            G -= 1
        rets.append(G)
    assert abs(np.mean(rets) - J) < 4 * np.std(rets) / np.sqrt(len(rets))


def test_planner_inference_exact_at_p0():
    b = BoardSpec(30, snakes={20: 5}, ladders={7: 25})
    ag = BayesPlanner(30, 2, 0.0)
    mem = {"s": np.array([5, 18, 3]), "a": np.array([2, 2, 1]), "s2": np.array([25, 5, 4])}
    assert ag.map_jumps(mem, range(3)) == {7: 25, 20: 5}
    post = ag.posterior(mem["s"], mem["a"], mem["s2"])
    assert post[7, 25] == pytest.approx(1.0) and post[20, 5] == pytest.approx(1.0) and post[4, 4] == pytest.approx(1.0)


def test_planner_posterior_hedges_under_slips():
    ag = BayesPlanner(30, 6, 0.2)
    post = ag.posterior(np.array([5]), np.array([2]), np.array([25]))  # ladder at 6, 7 or 8 -> 25
    assert post[7, 25] > post[6, 25] > 0 and post[8, 25] > 0  # most mass on the no-slip square
    assert np.allclose(post[2:30].sum(1), 1)


def test_planner_with_complete_memory_is_optimal_at_p0():
    b = board(30, 5)
    reg = Regime(b, 0.0)
    # one memory per jump revealing it, plus nothing else
    s = [x - 1 for x in b.jumps]
    mem = {"s": np.array(s), "a": np.ones(len(s), int), "s2": np.array([b.jumps[x] for x in b.jumps])}
    ag = BayesPlanner(30, len(b.jumps), 0.0)
    J, _ = evaluate_policy(reg.P, ag.policy(mem, range(len(s))), 120)
    pi, _ = greedy_policy(reg.P, 120)
    assert J == evaluate_policy(reg.P, pi, 120)[0]


def test_history_and_consistency_labels():
    fam = generate_layout_family(30, 3, 3, [11, 12], rewards=GOAL_REACHING_REWARDS)
    A, B = Regime(fam[0], 0.0), Regime(fam[1], 0.0)
    bank = generate_history([A, B], [40, 40], np.random.default_rng(1))
    assert len(bank) == 80 and list(np.bincount(bank.regime)) == [40, 40]
    vB = consistency_labels(bank, B)
    assert vB[40:].all()  # transitions from the current regime are always consistent
    assert not vB[:40].all()  # some regime-A transitions contradict layout B (with high prob.)
    assert set(bank.public()) == {"s", "a", "r", "s2", "t"}  # no private fields exposed


def _setup(p=0.0, H=16, seed=2):
    b = board(30, seed)
    reg = Regime(b, p)
    bank = generate_history([reg], [H], np.random.default_rng(seed))
    ag = BayesPlanner(30, len(b.jumps), p)
    ev = SubsetEvaluator(ag, bank.public(), reg.P, 120)
    return bank, ag, ev


@pytest.mark.parametrize("p", [0.0, 0.2])
def test_oracle_dominates_approximations_and_heuristics(p):
    bank, ag, ev = _setup(p)
    cands = list(range(len(bank)))
    J_exact, S_exact = exact_oracle(ev, cands, 4)
    J_greedy, S_g, _ = greedy_oracle(ev, cands, 4)
    J_beam, _ = beam_oracle(ev, cands, 4)
    assert len(S_exact) <= 4 and J_exact >= J_greedy - 1e-9 and J_exact >= J_beam - 1e-9
    assert J_exact == pytest.approx(ev.value(S_exact))
    for name, h in HEURISTICS.items():
        sel = h(bank.public(), cands, 4, n=30, p=p, agent=ag)
        assert len(sel) == 4 and len(set(sel)) == 4
        assert ev.value(sel) <= J_exact + 1e-9, name


def test_heuristics_never_see_private_regime_labels():
    """Leakage test: heuristics receive only public arrays; permuting the private regime field
    cannot change their output."""
    bank, ag, _ = _setup(0.1, H=24)
    pub = bank.public()
    shuffled = TransitionBank(**{**pub, "regime": np.random.default_rng(0).permutation(bank.regime + 3)})
    for name, h in HEURISTICS.items():
        assert h(pub, list(range(24)), 8, n=30, p=0.1, agent=ag) == \
            h(shuffled.public(), list(range(24)), 8, n=30, p=0.1, agent=ag), name
