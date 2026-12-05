import numpy as np

from boardmem import bandit_room as B


def test_generator_and_beliefs():
    rng = np.random.default_rng(0)
    A, R, mu = B.generate("S1-REC", 32, rng)
    assert len(A) == len(R) == 32 and mu.shape == (5,)
    A = np.array([0, 0, 1]); R = np.array([0.1, 0.9, 0.5])
    assert B.est_point(A, R)[0] == 0.9 and abs(B.est_mean(A, R)[0] - 0.5) < 1e-12
    assert B.est_point(A, R)[4] == B.M0


def test_ideal_recovers_setting_with_clean_data():
    rng = np.random.default_rng(1)
    pw_true = []
    for i in range(40):
        A, R, mu = B.generate("S1-NS", 500, rng)
        m, pw = B.est_ideal(A, R, 500)
        pw_true.append(pw[B.SETTINGS.index("S1-NS")])
    assert np.mean(pw_true) > 0.6                    # the model average puts most weight on the true setting
