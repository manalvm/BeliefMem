"""G-SLIPSHIFT: the slip really changes at the midpoint; layouts as intended; other settings unchanged."""
import numpy as np

from boardmem.slipshift import P_OLD, SLIP_SETTINGS, build_instance_s, install


def test_slip_histories():
    install()
    for st in SLIP_SETTINGS:
        for p in (0.0, 0.1, 0.2):
            bank, cur, nj = build_instance_s(9_910_000, st, p)
            assert len(bank) == 32 and nj == 6 and cur.p == p
            assert int((bank.regime == bank.regime.max()).sum()) == 16
            assert set(bank.public()) <= {"s", "a", "r", "s2", "t"}


def test_same_layout_vs_new_layout():
    from smart_dice import generate_layout_family
    from boardmem.env import GOAL_REACHING_REWARDS
    fam = generate_layout_family(30, 3, 3, [9_910_001, 9_960_001], rewards=GOAL_REACHING_REWARDS)
    assert build_instance_s(9_910_001, "G-SLIP", 0.2)[1].board == fam[0]
    assert build_instance_s(9_910_001, "G-SLIP-LAYOUT", 0.2)[1].board == fam[1]
    assert P_OLD == {0.0: 0.2, 0.1: 0.0, 0.2: 0.0}


def test_earlier_settings_unchanged():
    from boardmem import c5confirm as A
    from boardmem.generalization import build_instance_g
    install()
    for st in ("S1-NS", "G-ABC"):
        ref = build_instance_g(9_910_002, st, 0.1)[0]
        got = A.build_instance(9_910_002, st, 0.1)[0]
        for k in ("s", "a", "s2", "t"):
            assert np.array_equal(ref.public()[k], got.public()[k])
    assert A.SETTINGS[:8] == ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short", "G-LOCAL", "G-ABC", "G-RANDTIME"]
    assert A.SETTINGS[8:10] == SLIP_SETTINGS
