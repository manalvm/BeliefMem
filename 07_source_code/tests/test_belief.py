"""Experiment C Stage 0: observable-only beliefs, valid-layout sampler, likelihood, learned net shapes."""
import numpy as np
import pytest

from boardmem import c5confirm as A
from boardmem.belief import (RobustLikelihood, board_vector, build_belief_net, is_valid_layout, jump_evidence_pairs,
                             learned_marginals, marginals_from_samples, memory_tokens, mh_factorized, mh_valid,
                             sample_factorized_marginals)

N = 30


def _inst(setting="S1", p=0.0, seed=2_900_000):
    bank, cur, _ = A.build_instance(seed, setting, p)
    return bank, cur


def test_observable_only():
    bank, _ = _inst("S1-NS-short", 0.1)
    with pytest.raises(ValueError):
        memory_tokens({**bank.public(), "regime": bank.regime}, N)
    with pytest.raises(ValueError):
        RobustLikelihood({**bank.public(), "regime": bank.regime}, N, 0.1, 16.0)


def test_true_board_is_valid_and_maximally_likely_without_change():
    bank, cur = _inst("S1", 0.0)
    tb = board_vector(cur.board, N)
    assert is_valid_layout(tb, N)
    lik = RobustLikelihood(bank.public(), N, 0.0, float("inf"))
    assert np.isfinite(lik.loglik(tb)) and lik.loglik(tb) > -1e-9   # every observation explained exactly
    b2 = tb.copy(); b2[2:N] = np.arange(2, N)                        # plain board explains fewer observations
    assert lik.loglik(b2) <= lik.loglik(tb)


def test_valid_sampler_respects_layout_and_factorized_shapes():
    bank, _ = _inst("S1-REC-short", 0.1)
    mem = bank.public()
    lik = RobustLikelihood(mem, N, 0.1, 16.0)
    ev = jump_evidence_pairs(mem, N)
    S = mh_valid(lik.loglik, N, ev, np.random.default_rng(0), n_samples=20, burn=50, thin=2)
    assert S.shape == (20, N + 1) and all(is_valid_layout(b, N) for b in S)
    F = mh_factorized(lik, N, ev, np.random.default_rng(0), n_samples=20, burn=50, thin=2)
    assert F.shape == (20, N + 1) and ((F[:, 2:N] >= 2) & (F[:, 2:N] <= N - 1)).all()
    M = marginals_from_samples(S, N)
    assert np.allclose(M[2:N, 2:N].sum(1), 1.0)


def test_learned_net_outputs_marginals():
    bank, _ = _inst("S1", 0.2)
    for residual in (False, True):
        net = build_belief_net(N, residual=residual); net.eval()
        prior = np.zeros((N - 2, N - 2), np.float32) if residual else None
        M = learned_marginals(net, bank.public(), N, prior)
        assert np.allclose(M[2:N, 2:N].sum(1), 1.0, atol=1e-5)
        S = sample_factorized_marginals(M, N, np.random.default_rng(0), 5)
        assert S.shape == (5, N + 1)
