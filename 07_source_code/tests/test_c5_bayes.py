"""C5-B1: the change-aware posterior reduces to the C1 BayesPlanner posterior; observable-only inputs; sampling."""
import numpy as np
import pytest

from boardmem.agents import BayesPlanner
from boardmem.bayes_imagine import estimate_slip, imagined_stats, posterior_board_samples, weighted_posterior
from boardmem.c4 import build_instance


def _mem(p=0.1, setting="S1-NS-short"):
    return build_instance({"split": "val", "board": 1, "setting": setting, "p": p}, {"n": 30, "H": 32})


def test_unit_weights_equal_c1_posterior():
    inst = _mem(p=0.1)
    m = inst["mem"]
    bp = BayesPlanner(30, 6, 0.1)
    a = bp.posterior(m["s"], m["a"], m["s2"])
    b = weighted_posterior(bp, m["s"], m["a"], m["s2"], np.ones(len(m["s"])))
    assert np.allclose(a, b)


def test_observable_only_and_slip_estimate():
    inst = _mem(p=0.0)
    with pytest.raises(ValueError):
        posterior_board_samples({**inst["mem"], "regime": inst["bank"].regime}, 30, 6, 8.0, 2, np.random.default_rng(0))
    assert estimate_slip(inst["mem"], 30) == 0.0  # no slips at p = 0
    ks, p_hat = posterior_board_samples(inst["mem"], 30, 6, 16.0, 3, np.random.default_rng(0))
    assert len(ks) == 3 and p_hat == 0.0
    assert all(np.allclose(K[1:30].sum(-1)[:, 1:], 1.0) for K in ks)


def test_imagined_stats_shapes_and_determinism():
    inst = _mem(p=0.2)
    pol = np.ones(31, dtype=np.int64)
    k1, _ = posterior_board_samples(inst["mem"], 30, 6, 8.0, 4, np.random.default_rng(5))
    k2, _ = posterior_board_samples(inst["mem"], 30, 6, 8.0, 4, np.random.default_rng(5))
    m1, s1 = imagined_stats(k1, [pol, pol * 6], 120)
    m2, s2 = imagined_stats(k2, [pol, pol * 6], 120)
    assert m1.shape == (2,) and np.array_equal(m1, m2) and np.array_equal(s1, s2) and (s1 >= 0).all()
