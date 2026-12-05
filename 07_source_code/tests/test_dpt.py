import numpy as np
import pytest

torch = pytest.importorskip("torch")

from boardmem.dpt import DPTConfig, build_model, make_task_pool, optimal_action_sets, sample_batch
from boardmem.env import GOAL_REACHING_REWARDS, Regime
from smart_dice import generate_board


def test_optimal_action_sets_nonempty_and_correct_at_p0():
    reg = Regime(generate_board(30, 3, 3, 1, rewards=GOAL_REACHING_REWARDS), 0.0)
    m = optimal_action_sets(reg.P, 120)
    assert m[1:30].any(1).all() and not m[0].any() and not m[30].any()


@pytest.mark.parametrize("variant", ["stationary", "nonstationary"])
def test_batches_and_labels(variant):
    cfg = DPTConfig(n_train_boards=5, variant=variant)
    rng = np.random.default_rng(0)
    pool = make_task_pool(cfg, rng)
    S, A, R, S2, AGE, Qs, Y, nv = sample_batch(pool, cfg, rng, 16)
    assert ((nv >= 0) & (nv <= 32)).all()
    assert S.shape == (16, 32) and np.allclose(Y.sum(1), 1) and (Qs >= 1).all() and (Qs < 30).all()
    assert (AGE >= 0).all() and (A >= 1).all() and (A <= 6).all()


def test_model_is_causal_over_memories():
    cfg = DPTConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, arch="causal")
    model = build_model(cfg).eval()
    rng = np.random.default_rng(0)
    S, A, S2 = (torch.as_tensor(rng.integers(1, 30, (2, 32))) for _ in range(3))
    A = torch.as_tensor(rng.integers(1, 7, (2, 32)))
    R, AGE = torch.zeros(2, 32), torch.zeros(2, 32)
    Q = torch.as_tensor([3, 7])
    out1 = model(S, A, R, S2, AGE, Q)
    S2b = S2.clone(); S2b[:, 10:] = 5  # change memories 11..32 only
    out2 = model(S, A, R, S2b, AGE, Q)
    assert torch.allclose(out1[:, :11], out2[:, :11], atol=1e-5)  # positions 0..10 see memories 1..10 only
    assert not torch.allclose(out1[:, 11:], out2[:, 11:])


def test_training_resumes_exactly_after_disconnect(tmp_path):
    from boardmem.dpt import train_dpt
    cfg = DPTConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, steps=30, n_train_boards=8, batch_size=16)
    ref = torch.load(train_dpt(cfg, tmp_path / "ref", device="cpu", log_every=10, ckpt_every=10), weights_only=False)
    with pytest.raises(KeyboardInterrupt):
        train_dpt(cfg, tmp_path / "run", device="cpu", log_every=10, ckpt_every=10, _stop_after=25)
    assert (tmp_path / "run" / "dpt_stationary_N30_seed0_resume.pt").exists()
    out = torch.load(train_dpt(cfg, tmp_path / "run", device="cpu", log_every=10, ckpt_every=10), weights_only=False)
    for k in ref["state_dict"]:
        assert torch.equal(ref["state_dict"][k], out["state_dict"][k]), k  # bit-identical to uninterrupted run
    assert not (tmp_path / "run" / "dpt_stationary_N30_seed0_resume.pt").exists()
    assert train_dpt(cfg, tmp_path / "run", device="cpu") == tmp_path / "run" / "dpt_stationary_N30_seed0.pt"  # skip


def test_batched_policies_match_single_and_oracle_runs(tmp_path):
    from boardmem.dpt import DPTAgent, train_dpt
    from boardmem.env import generate_history
    from boardmem.oracle import SubsetEvaluator, exact_oracle, greedy_oracle
    cfg = DPTConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, steps=5, n_train_boards=4, batch_size=8)
    ag = DPTAgent(train_dpt(cfg, tmp_path, device="cpu"), device="cpu")
    reg = Regime(generate_board(30, 3, 3, 9, rewards=GOAL_REACHING_REWARDS), 0.1)
    bank = generate_history([reg], [12], np.random.default_rng(0))
    mem = bank.public()
    subs = [(), (3,), (0, 5), (1, 2, 7), (11, 4, 9, 2)]
    for sub, pi in zip(subs, ag.policies(mem, subs, chunk=64)):
        assert np.array_equal(pi, ag.policy(mem, sub))
    ev = SubsetEvaluator(ag, mem, reg.P, 120)
    J, S = exact_oracle(ev, list(range(12)), 3)
    assert J == pytest.approx(ev.value(S)) and J >= greedy_oracle(ev, list(range(12)), 3)[0] - 1e-9


def _rand_ctx(k, seed=0):
    rng = np.random.default_rng(seed)
    S = torch.as_tensor(rng.integers(1, 30, (2, k))); A = torch.as_tensor(rng.integers(1, 7, (2, k)))
    S2 = torch.as_tensor(rng.integers(1, 31, (2, k))); R = -torch.ones(2, k); AGE = torch.rand(2, k)
    return S, A, R, S2, AGE, torch.as_tensor([3, 17])


def test_set_model_is_permutation_invariant_and_padding_consistent():
    cfg = DPTConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, arch="set")
    model = build_model(cfg).eval()
    S, A, R, S2, AGE, Q = _rand_ctx(10)
    out = model(S, A, R, S2, AGE, Q)
    perm = torch.randperm(10)
    out_p = model(S[:, perm], A[:, perm], R[:, perm], S2[:, perm], AGE[:, perm], Q)
    assert torch.allclose(out, out_p, atol=1e-5)
    # right-aligned padding: 4 junk memories masked out == context of the 6 valid ones
    pad = lambda x, v: torch.cat([torch.full((2, 4), v, dtype=x.dtype), x[:, 4:]], 1)
    out_pad = model(pad(S, 1), pad(A, 1), pad(R, 0.0), pad(S2, 1), pad(AGE, 0.0), Q, n_valid=torch.as_tensor([6, 6]))
    out_short = model(S[:, 4:], A[:, 4:], R[:, 4:], S2[:, 4:], AGE[:, 4:], Q)
    assert torch.allclose(out_pad, out_short, atol=1e-5)
    empty = model(S[:, :0], A[:, :0], R[:, :0], S2[:, :0], AGE[:, :0], Q)
    assert empty.shape == (2, 1, 6)
