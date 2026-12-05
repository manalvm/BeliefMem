"""G1 generalization settings: valid layouts, the intended kind of change, observable histories only."""
import numpy as np

from boardmem.generalization import NEW_SETTINGS, build_instance_g, install, local_change


def _jumps(b):
    return {**b.ladders, **b.snakes}


def test_local_change_moves_exactly_one_jump():
    from smart_dice import generate_layout_family
    from boardmem.env import GOAL_REACHING_REWARDS
    for seed in range(9_900_000, 9_900_020):
        A = generate_layout_family(30, 3, 3, [seed], rewards=GOAL_REACHING_REWARDS)[0]
        B = local_change(A, np.random.default_rng([seed, 606]))
        ja, jb = _jumps(A), _jumps(B)
        assert len(B.ladders) == 3 and len(B.snakes) == 3
        assert len(set(ja.items()) - set(jb.items())) == 1 and len(set(jb.items()) - set(ja.items())) == 1
        ends = list(jb) + list(jb.values())
        assert len(set(ends)) == 12 and all(2 <= e <= 29 for e in ends)


def test_new_settings_histories():
    for st in NEW_SETTINGS:
        for p in (0.0, 0.2):
            bank, cur, nj = build_instance_g(9_900_100, st, p)
            assert len(bank) == 32 and nj == 6
            n_reg = len(set(bank.regime.tolist()))
            assert n_reg == (3 if st == "G-ABC" else 2)
            assert int((bank.regime == bank.regime.max()).sum()) >= 4
            assert set(bank.public()) <= {"s", "a", "r", "s2", "t"}


def test_original_settings_unchanged_after_install():
    from boardmem import c5confirm as A
    ref = A.build_instance(9_900_200, "S1-NS", 0.1)[0]
    install()
    got = A.build_instance(9_900_200, "S1-NS", 0.1)[0]
    for k in ("s", "a", "s2", "t"):
        assert np.array_equal(ref.public()[k], got.public()[k])
    assert A.SETTINGS[:5] == ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
