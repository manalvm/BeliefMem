"""C3 manager: leakage rule, selection contract, deterministic training, resumable pipeline, kappa."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from boardmem.c3 import build_instance, kappa_frame, run_c3
from boardmem.env import consistency_labels
from boardmem.manager import ManagerConfig, TrainedManager, item_features, train_manager

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "dpt_stationary_N30_seed0.pt"
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason="frozen DPT checkpoint not bundled")

TINY = {"n": 30, "H": 32, "budgets": [8], "settings": ["S1", "S1-NS"], "slip_p": [0.0, 0.2], "n_train_boards": 8,
        "utility_budgets": [4, 8], "n_val_boards": 2, "n_test_boards": 2, "banzhaf_samples": 2, "greedy_steps": 4,
        "beam_width": 2, "random_samples": 4, "manager_seeds": [0], "manager_steps": 20, "tune_n_utility": 4,
        "tune_lambda_v": [1.0], "tune_lambda_p": [2.0], "device": "cpu"}


def _inst(setting="S1-NS", p=0.1, board=0, split="val"):
    return build_instance({"split": split, "board": board, "setting": setting, "p": p}, TINY)


def test_features_only_see_public_fields():
    inst = _inst()
    X = item_features(inst["mem"], 30)
    # hidden ground truth must not matter: same public arrays, scrambled private regime ids
    bank = inst["bank"]
    bank.regime = np.random.default_rng(0).permutation(bank.regime)
    assert np.array_equal(X, item_features(bank.public(), 30))
    with pytest.raises(ValueError):
        item_features({**inst["mem"], "regime": bank.regime}, 30)
    assert X.shape[0] == 32 and np.isfinite(X).all()


def _fake_boards(k, m=32, F=None, seed=0):
    rng = np.random.default_rng(seed)
    inst = _inst()
    X = item_features(inst["mem"], 30)
    out = []
    for _ in range(k):
        g = rng.normal(size=(4, m)).astype(np.float32)
        ch = rng.permutation(m)[:4]
        for kk in range(4):
            g[kk, ch[:kk]] = np.nan
        out.append({"X": X + rng.normal(scale=0.01, size=X.shape).astype(np.float32),
                    "valid": rng.integers(0, 2, m), "u_8": rng.normal(size=m).astype(np.float32),
                    "greedy_chosen": ch, "greedy_gains": g})
    return out


def test_training_is_deterministic_and_selection_contract():
    boards = _fake_boards(6)
    cfg = ManagerConfig(variant="UV", steps=15, budgets=(8,), max_greedy_steps=4, batch_boards=4)
    sd1, _ = train_manager(cfg, boards[:3], boards)
    sd2, _ = train_manager(cfg, boards[:3], boards)
    assert all(np.array_equal(sd1[k].numpy(), sd2[k].numpy()) for k in sd1)
    from dataclasses import asdict
    man = TrainedManager({"cfg": asdict(cfg), "d_in": boards[0]["X"].shape[1], "state_dict": sd1})
    t = np.arange(32)
    for rule in ("greedy", "greedy_pen", "validity"):
        for B in (1, 8, 31, 40):
            sel = man.select(boards[0]["X"], t, B, rule=rule, lambda_p=2.0)
            assert len(sel) == min(B, 32) and len(set(sel)) == len(sel)


def test_validity_labels_match_kernel():
    inst = _inst(setting="S1-NS", p=0.0)
    v = consistency_labels(inst["bank"], inst["current"])
    P = inst["current"].P
    b = inst["bank"]
    assert all((P[b.s[i], b.a[i], b.s2[i]] > 0) == bool(v[i]) for i in range(len(v)))


def test_kappa_definition():
    rows = []
    for b in range(5):
        for sp in ("val", "test"):
            for fam, J in (("fifo", -6.0), ("dedup_latest", -5.0), ("jump_priority", -7.0), ("removal_effect", -8.0),
                           ("oracle", -3.0), ("M_half", -4.0)):
                rows.append({"split": sp, "board": b, "setting": "S1", "p": 0.0, "B": 8, "family": fam, "mseed": 0, "J": J})
    k = kappa_frame(pd.DataFrame(rows), ["M_half", "dedup_latest", "oracle"], ["B"]).set_index("family")
    assert k.loc["dedup_latest", "kappa"] == pytest.approx(0.0)  # h* = dedup_latest (best on val)
    assert k.loc["oracle", "kappa"] == pytest.approx(1.0)
    assert k.loc["M_half", "kappa"] == pytest.approx(0.5)


@needs_ckpt
def test_pipeline_resumes_identically(tmp_path):
    cfg = {**TINY, "backbone_path": str(CKPT), "backbone_ns_path": str(CKPT)}
    t1 = run_c3(cfg, tmp_path, workers=1)
    data_mtimes = {f: f.stat().st_mtime for f in (tmp_path / "data").glob("*.pkl")}
    t2 = run_c3(cfg, tmp_path, workers=1)  # everything is reused, nothing recomputed
    assert data_mtimes == {f: f.stat().st_mtime for f in (tmp_path / "data").glob("*.pkl")}
    pd.testing.assert_frame_equal(t1["c3_kappa"], t2["c3_kappa"])
    assert {"U_n4", "UV_n8", "UVpen_n4", "V", "fifo", "valid_fifo_PRIV"} <= set(t1["c3_kappa"].family)
