"""Experiment A integrity: frozen inputs untouched, seed ranges disjoint, frozen parameters, determinism of a job."""
from pathlib import Path

import numpy as np
import yaml

from boardmem import c5confirm as A

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "c5_confirm.yaml"))


def test_frozen_files_and_preregistration_hashes():
    assert A.sha256(ROOT / CFG["preregistration"]) == CFG["preregistration_sha256"]
    assert A.sha256(ROOT / CFG["frozen_tuning"]) == CFG["frozen_tuning_sha256"]
    assert A.sha256(ROOT / CFG["study1_board_diffs"]) == CFG["study1_board_diffs_sha256"]


def test_seed_ranges_disjoint_and_frozen_params():
    A.check_seed_ranges(CFG)
    fp = A.frozen_params(CFG, ROOT)
    assert fp["default"][8] == ("jump_priority", 8) and fp["bayes_tau"] == 16.0


def test_job_is_deterministic_and_selection_contract():
    fp = A.frozen_params(CFG, ROOT)
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    spec = {"seed": CFG["quick_seed_offset"], "board": 0, "setting": "S1-NS-short", "p": 0.1, "dpt_seed": 0, "klist": klist,
            "ckpt": str(ROOT / CFG["checkpoints"][0]), "bayes_tau": 16.0, "n_samples": 4}
    _, r1 = A.job(spec)
    _, r2 = A.job(spec)
    import pandas as pd
    a, b = pd.DataFrame(r1), pd.DataFrame(r2)
    num = a.select_dtypes("number").columns
    assert np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)
    S = A.select(a, fp)
    assert set(S.method) >= {"best fixed rule", "point IMAGINE", "Bayesian IMAGINE", "privileged best candidate"}
    best = S[S.method == "privileged best candidate"].set_index("B").J
    for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
        assert (S[S.method == m].set_index("B").J <= best + 1e-9).all()
