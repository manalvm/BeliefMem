"""C4: observable structure features (no leakage), relations, set-conditional manager, settings, reuse of C3 boards."""
from dataclasses import asdict

import numpy as np
import pytest

from boardmem import c3, c4
from boardmem.env import board_successor_table
from boardmem.manager import ManagerConfig, TrainedManager, train_manager
from boardmem.structure import (STRUCT_NAMES, estimated_successors, jump_cover, jump_evidence, pair_relations,
                                set_features, structure_features)

CFG = {"n": 30, "H": 32, "budgets": [8], "slip_p": [0.0]}


def _inst(setting="S1-NS-short", p=0.0, board=0, split="val"):
    return c4.build_instance({"split": split, "board": board, "setting": setting, "p": p}, CFG)


def test_structure_features_see_only_public_history():
    inst = _inst(p=0.1)
    X = structure_features(inst["mem"], 30)
    bank = inst["bank"]
    bank.regime = np.random.default_rng(1).permutation(bank.regime)
    assert np.array_equal(X, structure_features(bank.public(), 30))
    with pytest.raises(ValueError):
        structure_features({**inst["mem"], "regime": bank.regime}, 30)
    assert X.shape == (32, len(STRUCT_NAMES)) and np.isfinite(X).all()


def test_jump_evidence_matches_true_board_without_slips():
    for b in range(5):
        inst = _inst(setting="S1", board=b)
        mem, F = inst["mem"], board_successor_table(inst["current"].board)
        jump, x, dest = jump_evidence(mem, 30)
        for i in np.flatnonzero(jump):  # every detected jump is a real jump of the current board at square x
            assert F[mem["s"][i], mem["a"][i]] == dest[i] != x[i]
        # the reconstructed board agrees with the true one on every observed (s, a)
        Fh = estimated_successors(mem, 30)
        for i in range(len(mem["s"])):
            assert Fh[mem["s"][i], mem["a"][i]] == F[mem["s"][i], mem["a"][i]]


def test_pair_relations_and_set_features():
    inst = _inst(p=0.2)
    R = pair_relations(inst["mem"], 30)
    assert R.shape == (4, 32, 32) and not R[:, np.arange(32), np.arange(32)].any()
    assert all(np.array_equal(R[k], R[k].T) for k in range(4))
    assert not (R[3] & ~R[2]).any()  # a conflict about square x implies the same square x
    S = [0, 5, 9]
    sf = set_features(R, S)
    assert sf.shape == (32, 4) and np.array_equal(sf[:, 1], R[1][:, S].any(1))
    assert not set_features(R, []).any()


def test_short_settings_and_reuse_of_c3_boards():
    assert c4.phases(32, "S1-NS-short") == [28, 4] and c4.phases(32, "S1-REC-short") == [14, 14, 4]
    a = c4.build_instance({"split": "train_orig", "board": 3, "setting": "S1-REC", "p": 0.1}, CFG)["mem"]
    b = c3.build_instance({"split": "train", "board": 3, "setting": "S1-REC", "p": 0.1}, CFG)["mem"]
    assert all(np.array_equal(a[k], b[k]) for k in a)  # C4 original-setting training boards == C3 training boards
    v = consistency = c4.build_instance({"split": "val", "board": 0, "setting": "S1-NS-short", "p": 0.0}, CFG)
    from boardmem.env import consistency_labels
    lab = consistency_labels(v["bank"], v["current"])
    assert lab[-4:].all()  # the last 4 transitions come from the current regime
    del consistency
    seeds = {k: set(range(o, o + 1000)) for k, o in c4.OFFSET.items()}
    assert all(not (seeds[x] & seeds[y]) for x in seeds for y in seeds if x < y)


def test_jump_cover_contract():
    inst = _inst(p=0.1)
    for B in (1, 8, 16, 40):
        sel = jump_cover(inst["mem"], list(range(32)), B, n=30)
        assert len(sel) == min(B, 32) and len(set(sel)) == len(sel)
    jump, _, dest = jump_evidence(inst["mem"], 30)
    sel = jump_cover(inst["mem"], list(range(32)), 32, n=30)
    k = len(set(dest[jump].tolist()))
    assert len({int(dest[i]) for i in sel[:k] if jump[i]}) == k  # first: one item per distinct observed jump


def test_set_conditional_manager_trains_deterministically_and_selects():
    inst = _inst(p=0.1)
    X = np.hstack([np.random.default_rng(0).normal(size=(32, 5)), structure_features(inst["mem"], 30)]).astype(np.float32)
    pair = pair_relations(inst["mem"], 30)
    rng = np.random.default_rng(0)
    boards = []
    for _ in range(5):
        g = rng.normal(size=(4, 32)).astype(np.float32); ch = rng.permutation(32)[:4]
        for k in range(4):
            g[k, ch[:k]] = np.nan
        boards.append({"X": X, "valid": rng.integers(0, 2, 32), "u_8": rng.normal(size=32).astype(np.float32),
                       "greedy_chosen": ch, "greedy_gains": g, "pair": pair})
    cfg = ManagerConfig(variant="U", steps=12, budgets=(8,), max_greedy_steps=4, batch_boards=3, d_set=4)
    sd1, _ = train_manager(cfg, boards, boards)
    sd2, _ = train_manager(cfg, boards, boards)
    assert all(np.array_equal(sd1[k].numpy(), sd2[k].numpy()) for k in sd1)
    man = TrainedManager({"cfg": asdict(cfg), "d_in": X.shape[1], "state_dict": sd1})
    for rule in ("greedy", "greedy_div"):
        sel = man.select(X, inst["mem"]["t"], 8, rule=rule, pair=pair, mu=1.0)
        assert len(sel) == 8 and len(set(sel)) == 8
    with pytest.raises(ValueError):
        man.select(X, inst["mem"]["t"], 8)  # set-conditional model without relations
    old = {k: v for k, v in asdict(cfg).items() if k != "d_set"}  # C3 checkpoints have no d_set -> 0
    assert TrainedManager({"cfg": {**old, "d_set": 0}, "d_in": X.shape[1],
                           "state_dict": train_manager(ManagerConfig(**{**old, "d_set": 0}), boards, boards)[0]}).cfg.d_set == 0


def test_rank_target_and_pointwise_selection():
    from scipy.stats import rankdata
    from boardmem.manager import prepare_training_arrays
    rng = np.random.default_rng(3)
    X = rng.normal(size=(32, 6)).astype(np.float32)
    boards = [{"X": X, "valid": rng.integers(0, 2, 32), "u_8": rng.standard_t(1, size=32).astype(np.float32),
               "greedy_chosen": np.arange(4), "greedy_gains": rng.normal(size=(4, 32)).astype(np.float32)} for _ in range(4)]
    cfg = ManagerConfig(variant="U", steps=10, budgets=(8,), max_greedy_steps=4, batch_boards=2, target="rank")
    arr = prepare_training_arrays(boards, cfg)
    r = arr["u_rank"][8]
    assert r.min() > 0 and r.max() < 1 and np.allclose(r[0], (rankdata(boards[0]["u_8"]) - 0.5) / 32)
    sd1, _ = train_manager(cfg, boards, boards); sd2, _ = train_manager(cfg, boards, boards)
    assert all(np.array_equal(sd1[k].numpy(), sd2[k].numpy()) for k in sd1)
    man = TrainedManager({"cfg": asdict(cfg), "d_in": 6, "state_dict": sd1})
    sel = man.select(X, np.arange(32), 8, rule="pointwise")
    assert len(sel) == 8 and len(set(sel)) == 8
