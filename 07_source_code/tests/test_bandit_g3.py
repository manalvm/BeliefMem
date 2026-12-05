import numpy as np

from boardmem import bandit_env as E
from boardmem import bandit_select as SL
from boardmem import bandit_belief as BL


class FakeAgent:
    """Deterministic stand-in: picks the arm with the highest mean reward in the subset (unseen arms: 0.5)."""
    class cfg:
        max_ctx = 100

    def probs(self, mem, subsets):
        out = []
        for sub in subsets:
            m = np.full(E.NA, 0.5)
            for a in range(E.NA):
                idx = [i for i in sub if mem["a"][i] == a]
                if idx:
                    m[a] = float(np.mean(mem["r"][idx]))
            e = np.exp(5 * m); out.append(e / e.sum())
        return np.array(out)

    def choose(self, mem, subsets):
        p = self.probs(mem, subsets); a = p.argmax(1)
        return a, p[np.arange(len(a)), a]


def test_instance_structure():
    for st in E.SETTINGS:
        mem, mu = E.build_instance(9_985_000, st, 100)
        assert len(mem["a"]) == 100 and mu.shape == (E.NA,)
        assert list(map(len, [mem["r"], mem["t"], mem["phase"]])) == [100] * 3
        if st.startswith("S1-REC"):
            assert not E.stale(mem)[mem["phase"] == 0].any() and E.stale(mem)[mem["phase"] == 1].all()
    m1, _ = E.build_instance(9_985_001, "S1", 32); m2, _ = E.build_instance(9_985_001, "S1", 32)
    assert np.array_equal(m1["r"], m2["r"])


def test_beliefs():
    mem = {"a": np.array([0, 0, 1]), "r": np.array([0.7, 0.9, 0.4], np.float32), "t": np.array([0, 1, 2])}
    p = SL.point_mean(mem)
    assert abs(p[0] - 0.9) < 1e-6 and abs(p[1] - 0.4) < 1e-6 and p[4] == 0.5
    b = SL.bayes_mean(mem, np.inf)
    assert 0.5 < b[0] < 0.9 and abs(b[3] - 0.5) < 1e-12
    assert BL.tokens(E.public(E.build_instance(9_985_002, "S1-NS", 32)[0])).shape == (32, BL.FIN)


def test_rules_and_beam():
    ag = FakeAgent()
    mem, mu = E.build_instance(9_985_003, "S1-REC", 100)
    pub = E.public(mem)
    for f in SL.RULES.values():
        out = f(pub, 8, ag)
        assert len(out) == 8 and len(set(out)) == 8
    rr = SL.rule_roundrobin(pub, 10)
    seen = [int(pub["a"][i]) for i in rr[:len(set(pub["a"].tolist()))]]
    assert len(set(seen)) == len(seen)                     # first round = one memory per arm
    out = SL.beam(ag, pub, mu, (8, 16), 4)
    assert 1 <= len(out[8]) <= 8 and 1 <= len(out[16]) <= 16
    gt = SL.greedy_true(ag, pub, mu, (8, 16))
    v = lambda s: mu[ag.choose(pub, [s])[0][0]]
    assert v(gt[16]) >= v(gt[8]) - 1e-12                   # the larger budget never ends worse (best prefix)
