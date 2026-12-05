import numpy as np

from boardmem import darkroom as D
from boardmem import darkroom_select as SL


class FakeAgent:
    """Deterministic stand-in: heads to the newest rewarded cell in the subset (DPT label), else stays."""
    class cfg:
        max_ctx = 32

    def _goal(self, mem, sub):
        r = [i for i in sub if mem["r"][i] > 0]
        return int(mem["s2"][max(r, key=lambda i: mem["t"][i])]) if r else None

    def actions(self, mem, subsets, states):
        out = []
        for sub, s in zip(subsets, states):
            g = self._goal(mem, list(sub))
            out.append(4 if g is None else D.dpt_opt_action(int(s), g))
        return np.array(out)

    def policies(self, mem, subsets):
        return np.stack([self.actions(mem, [sub] * D.NS, list(range(D.NS))) for sub in subsets])


def test_lazy_counts_equal_full_rollout():
    ag = FakeAgent()
    for seed in range(5):
        mem, g = D.build_instance(9_960_100 + seed, "S1-NS", 32, np.arange(D.NS))
        subs = [list(range(i)) for i in range(0, 33, 4)]
        c = SL.visit_counts(ag, mem, subs)
        full = np.stack([D.visits(p) for p in ag.policies(mem, subs)])
        assert np.array_equal(c, full)


def test_beliefs():
    mem = {"s": np.array([1, 2, 3]), "a": np.array([0, 0, 0]), "s2": np.array([11, 12, 13]),
           "r": np.array([0.0, 1.0, 0.0]), "t": np.array([0, 1, 2])}
    q = SL.bayes_belief(mem, 16.0)
    assert abs(q.sum() - 1) < 1e-9 and q.argmax() == 12
    assert q[11] < q[50] and q[13] < q[50]            # fresh negative evidence lowers the probability
    p = SL.point_belief(mem)
    assert p[12] == 1 and p.sum() == 1
    mem["r"][:] = 0
    assert SL.point_belief(mem).sum() == 0              # no reward observed: no information


def test_rules_and_beam_sizes():
    ag = FakeAgent()
    mem, g = D.build_instance(9_960_200, "S1-REC", 32, np.arange(D.NS))
    for f in SL.RULES.values():
        out = f(mem, 8, ag)
        assert len(out) == 8 and len(set(out)) == 8
    rf = SL.rule_reward_first(mem, 32)
    nrew = int((mem["r"] > 0).sum())
    assert all(mem["r"][i] > 0 for i in rf[:nrew])
    goals = SL.sample_goals(SL.bayes_belief(mem, 16.0), 32, np.random.default_rng(0))
    out = SL.imagined_beam(ag, mem, goals, (8, 16), 4)
    assert 1 <= len(out[8]) <= 8 and 1 <= len(out[16]) <= 16
    gr = SL.greedy_true(ag, mem, g, (8, 16))
    assert len(gr[8]) <= 8
