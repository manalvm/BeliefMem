"""Experiment C step 0: the vectorised evaluator equals the exact evaluator; beam search contract."""
import numpy as np

from boardmem.bayes_imagine import posterior_board_samples
from boardmem.c4 import build_instance
from boardmem.itmm_teacher import ImaginedEvaluator, batched_values, cvar, imagined_beam
from boardmem.planning import evaluate_policy


def test_batched_values_equal_exact_evaluator():
    inst = build_instance({"split": "val", "board": 2, "setting": "S1-NS-short", "p": 0.1}, {"n": 30, "H": 32})
    Ks = np.stack(posterior_board_samples(inst["mem"], 30, 6, 16.0, 5, np.random.default_rng(1))[0])
    rng = np.random.default_rng(0)
    for _ in range(3):
        pi = np.zeros(31, dtype=np.int64); pi[1:30] = rng.integers(1, 7, 29)
        J, S = batched_values(Ks, pi, 120)
        for k in range(len(Ks)):
            j, s = evaluate_policy(Ks[k], pi, 120)
            assert np.isclose(J[k], j) and np.isclose(S[k], s)
    assert cvar(np.array([-10.0, 0, 0, 0, 0]), 0.2) == -10.0


class _Agent:  # deterministic stand-in: policy = die (len(subset) % 6) + 1 everywhere
    def policies(self, mem, subsets):
        out = []
        for s in subsets:
            pi = np.zeros(31, dtype=np.int64); pi[1:30] = len(s) % 6 + 1; out.append(pi)
        return out


def test_beam_returns_sets_within_budget():
    inst = build_instance({"split": "val", "board": 3, "setting": "S1", "p": 0.0}, {"n": 30, "H": 32})
    Ks = np.stack(posterior_board_samples(inst["mem"], 30, 6, 16.0, 3, np.random.default_rng(2))[0])
    ev = ImaginedEvaluator(_Agent(), inst["mem"], Ks, 120)
    best = imagined_beam(ev, list(range(10)), (2, 4), lambda x: float(x.mean()), 2)
    assert 1 <= len(best[2]) <= 2 and 1 <= len(best[4]) <= 4 and len(set(best[4])) == len(best[4])
