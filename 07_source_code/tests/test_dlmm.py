"""Experiment C Stage 3 (DLMM): traced teacher == Stage-2 teacher, observability, decoding, DAgger merge."""
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup():
    from boardmem import c5confirm as A
    from boardmem.belief import build_belief_net
    from boardmem.c3 import agent_for
    net = build_belief_net(30); net.load_state_dict(torch.load(ROOT / "checkpoints" / "c_belief_net_pure.pt")); net.eval()
    ag = agent_for(str(ROOT / "checkpoints" / "dpt_stationary_N30_seed0.pt"), "cpu")
    bank, cur, nj = A.build_instance(9_700_000, "S1-NS-short", 0.1)
    return net, ag, bank, cur


def test_traced_beam_equals_stage2_teacher(setup):
    from boardmem.itmm_teacher import ImaginedEvaluator, imagined_beam
    from boardmem.teacher_trace import stage2_teacher_inputs, traced_beam
    net, ag, bank, cur = setup
    mem = bank.public()
    M, p_hat, K = stage2_teacher_inputs(net, ag, mem, 30, 9_700_000, 0.1, 3)
    K = K[:4]                                                     # fewer samples: same code path, faster test
    ref = imagined_beam(ImaginedEvaluator(ag, mem, K, 120), list(range(32)), (3, 5), lambda x: float(x.mean()), 2)
    res, table, groups = traced_beam(ImaginedEvaluator(ag, mem, K, 120), list(range(32)), (3, 5), 2)
    assert res == ref
    assert all(S in table for S in res.values())
    assert groups[0][0] == () and len(groups[0][1]) == 32


def test_features_use_public_history_only(setup):
    from boardmem.bayes_imagine import estimate_slip
    from boardmem.dlmm import features
    net, ag, bank, cur = setup
    mem = bank.public()
    f1 = features(mem, 30, net, ag, estimate_slip(mem, 30))
    f2 = features({k: np.array(v) for k, v in mem.items()}, 30, net, ag, estimate_slip(mem, 30))
    for k in f1:
        assert np.array_equal(f1[k], f2[k])
    leaky = {**mem, "regime": np.zeros(len(mem["s"]), int)}
    with pytest.raises(ValueError):
        features(leaky, 30, net, ag, 0.1)


def test_decode_respects_budget_and_modes(setup):
    from boardmem.bayes_imagine import estimate_slip
    from boardmem.dlmm import build_dlmm, decode, features
    net, ag, bank, cur = setup
    mem = bank.public()
    f = features(mem, 30, net, ag, estimate_slip(mem, 30))
    for enc in ("transformer", "gnn"):
        torch.manual_seed(0); nets = [build_dlmm({"encoder": enc}).eval() for _ in range(2)]
        for B in (8, 16):
            for mode in ("truncate", "stop"):
                S = decode(nets, f, B, 5.0, mode)
                assert 1 <= len(S) <= B and len(set(S)) == len(S) and all(0 <= i < 32 for i in S)
            assert 1 <= len(decode(nets, f, B, pointwise=True)) <= B


def test_dagger_merge():
    from boardmem.dlmm import add_dagger_states, instance_from_trace
    feat = {"x": 1}
    table = {(0,): (-5.0, 0.0), (1,): (-6.0, 0.1), (0, 1): (-4.0, 0.0)}
    rec = instance_from_trace(feat, table, [((), [(0,), (1,)]), ((0,), [(0, 1)])], {8: (0, 1), 16: (0, 1)})
    assert rec["masks"].shape == (3, 32) and len(rec["groups"]) == 1
    rec2 = add_dagger_states(rec, {(0, 1): (-4.0, 0.0), (1, 2): (-7.0, 0.3)}, [((1,), [(0, 1), (1, 2)])])
    assert rec2["masks"].shape == (4, 32) and len(rec2["groups"]) == 2
    assert float(rec2["J"][-1]) == -7.0
