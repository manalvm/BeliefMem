import numpy as np

from boardmem import darkroom as D


def test_dynamics_match_dpt_spec():
    # 0 = x+1, 1 = x-1, 2 = y+1, 3 = y-1, 4 = stay; clipped at the walls
    s = D.to_index(0, 0)
    assert D.NEXT[s, 0] == D.to_index(1, 0) and D.NEXT[s, 2] == D.to_index(0, 1)
    assert D.NEXT[s, 1] == s and D.NEXT[s, 3] == s and D.NEXT[s, 4] == s
    s = D.to_index(9, 9)
    assert D.NEXT[s, 0] == s and D.NEXT[s, 1] == D.to_index(8, 9)


def test_goal_split_is_dpts():
    tr, te = D.goal_split()
    assert len(tr) == 80 and len(te) == 20 and len(set(tr) | set(te)) == 100
    goals = np.array([[(j, i) for i in range(10)] for j in range(10)]).reshape(-1, 2)
    np.random.RandomState(seed=0).shuffle(goals)
    assert [D.to_index(*g) for g in goals[:80]] == list(tr)


def test_optimal_return_and_exact_evaluation_vs_simulation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        g = int(rng.integers(D.NS))
        gx, gy = divmod(g, D.DIM)
        d = gx + gy
        assert D.optimal_return(g) == (D.HORIZON if d == 0 else D.HORIZON - d + 1)
        pol = rng.integers(0, D.NA, size=D.NS)
        s, J = D.START, 0
        for _ in range(D.HORIZON):                       # plain simulation
            s = D.NEXT[s, pol[s]]
            J += int(s == g)
        assert D.exact_return(pol, g) == J


def test_optimal_sets_contain_dpt_label():
    for g in range(D.NS):
        m = D.optimal_action_sets(g)
        for s in range(D.NS):
            assert m[s, D.dpt_opt_action(s, g)]


def test_history_and_labels():
    tr, _ = D.goal_split()
    for st in D.SETTINGS:
        mem, g = D.build_instance(123, st, 32, tr)
        assert len(mem["s"]) == 32 and sum(D.phases(32, st)) == 32
        assert np.all(mem["s2"] == D.NEXT[mem["s"], mem["a"]])
        last = mem["phase"] == mem["phase"].max()
        assert D.consistent(mem, g)[last].all()      # current-phase memories are always valid
    assert D.phases(32, "S1-NS-short") == [28, 4] and D.phases(32, "S1-REC") == [10, 10, 12]
