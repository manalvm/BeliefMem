"""G3-BANDIT feasibility ("room") check — generator statistics only: NO agent is trained, NO selection method is run.

Environment: the DPT paper's multi-armed bandit, re-implemented from its specification (the reference repository has no
license file, so no code is copied):
  * 5 arms, arm means ~ U[0, 1], reward = mean + N(0, 0.3^2);
  * context roll-in: one action distribution per history, p = (1 - w) Dirichlet(1) + w one-hot(random arm),
    w uniform on {0, 0.1, ..., 1};
  * optimal action = the arm with the highest mean.
Hidden change (as in BoardMem / Dark Room): the arm means are re-drawn, unannounced, inside the history; settings and
phase lengths are BoardMem's own (S1, S1-NS, S1-REC = A -> B -> A, S1-NS-short, S1-REC-short).

Decision quantity: the arm chosen for the CURRENT means. Each belief picks argmax of its estimate of the current means:
  * point (BoardMem's point belief: newest evidence decides) — the newest observed reward of each arm;
  * stationary mean — sample mean per arm over the whole history (ignores changes);
  * change-robust Bayes (BoardMem's hand-made belief) — Gaussian posterior per arm with observation precision
    discounted by age, w_i = exp(-age_i / tau), tau in {8, 16, 32};
  * IDEAL (structure-aware Bayes; what a learned belief can at best reach): exact Bayesian model average over the 5
    settings (known phase lengths, REC ties phases 1 and 3), conjugate Gaussian prior N(0.5, 1/12) per arm mean;
  * boundary oracle — Gaussian posterior using only the current phase (knows where the last change happened).
Unseen arms get the prior mean 0.5 (point / stationary / Bayes).

room (primary, stated before the full run) = % of instances where IDEAL picks the true best arm and the point belief
does not, minus the reverse (net). Also reported: mean regret (best mean - chosen mean) of every belief.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K, SIGMA = 5, 0.3
M0, S0SQ = 0.5, 1.0 / 12.0
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
REGIMES = {"S1": [0], "S1-NS": [0, 1], "S1-NS-short": [0, 1], "S1-REC": [0, 1, 0], "S1-REC-short": [0, 1, 0]}


def phases(H: int, setting: str) -> list[int]:
    """BoardMem's own phase lengths (identical to boardmem.c4.phases)."""
    return {"S1": [H], "S1-NS": [H // 2, H - H // 2], "S1-REC": [H // 3, H // 3, H - 2 * (H // 3)],
            "S1-NS-short": [H - 4, 4], "S1-REC-short": [(H - 4) // 2, H - 4 - (H - 4) // 2, 4]}[setting]


def generate(setting: str, H: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(actions, rewards, current means)."""
    means = [rng.uniform(0, 1, K) for _ in range(2)]
    w = rng.choice(np.round(np.arange(11) / 10, 1))
    p = (1 - w) * rng.dirichlet(np.ones(K)) + w * np.eye(K)[rng.integers(K)]
    A, R = [], []
    for reg, n in zip(REGIMES[setting], phases(H, setting)):
        a = rng.choice(K, n, p=p)
        A.append(a); R.append(means[reg][a] + rng.normal(0, SIGMA, n))
    return np.concatenate(A), np.concatenate(R), means[REGIMES[setting][-1]]


# ------------------------------------------------------------------------------------------------- beliefs
def est_point(A, R):
    m = np.full(K, M0)
    for a, r in zip(A, R):                                     # chronological: the newest overwrites
        m[a] = r
    return m


def est_mean(A, R):
    m = np.full(K, M0)
    for a in range(K):
        if (A == a).any():
            m[a] = R[A == a].mean()
    return m


def _post(A, R, w=None):
    """Gaussian posterior mean per arm, prior N(M0, S0SQ), observation precision w_i / SIGMA^2."""
    w = np.ones(len(A)) if w is None else w
    prec = np.full(K, 1 / S0SQ); num = np.full(K, M0 / S0SQ)
    np.add.at(prec, A, w / SIGMA ** 2); np.add.at(num, A, w * R / SIGMA ** 2)
    return num / prec


def est_bayes(A, R, tau):
    age = np.arange(len(A))[::-1]
    return _post(A, R, np.exp(-age / tau))


def _logml(x):
    """log marginal likelihood of rewards x of one arm in one regime, mean ~ N(M0, S0SQ), noise SIGMA^2."""
    n = len(x)
    if n == 0:
        return 0.0
    s2 = SIGMA ** 2
    prec = 1 / S0SQ + n / s2
    mpost = (M0 / S0SQ + x.sum() / s2) / prec
    return float(-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * np.log(S0SQ * prec)
                 - 0.5 * ((x ** 2).sum() / s2 + M0 ** 2 / S0SQ - mpost ** 2 * prec))


def est_ideal(A, R, H):
    """Exact model average over the 5 settings (uniform prior), posterior mean of the current regime's arm means."""
    logw, means = [], []
    for st in SETTINGS:
        reg = np.repeat(REGIMES[st], phases(H, st))
        cur = REGIMES[st][-1]
        lw = 0.0
        for g in set(REGIMES[st]):
            for a in range(K):
                lw += _logml(R[(reg == g) & (A == a)])
        sel = reg == cur
        logw.append(lw); means.append(_post(A[sel], R[sel]))
    logw = np.array(logw); pw = np.exp(logw - logw.max()); pw /= pw.sum()
    return (pw[:, None] * np.array(means)).sum(0), pw


def est_oracle(A, R, setting, H):
    n = phases(H, setting)[-1]
    reg = REGIMES[setting]
    reg_of = np.repeat(reg, phases(H, setting))
    sel = reg_of == reg[-1]                                    # REC: phases 1 and 3 share the means
    return _post(A[sel], R[sel])


def instances(H: int, n: int, seed: int) -> pd.DataFrame:
    rows = []
    for si, st in enumerate(SETTINGS):
        for i in range(n):
            rng = np.random.default_rng([seed, H, si, i])
            A, R, mu = generate(st, H, rng)
            best = int(np.argmax(mu))
            est = {"point": est_point(A, R), "mean": est_mean(A, R),
                   **{f"bayes{t}": est_bayes(A, R, t) for t in (8, 16, 32)}}
            est["ideal"], pw = est_ideal(A, R, H)
            est["oracle"] = est_oracle(A, R, st, H)
            row = {"H": H, "setting": st, "i": i, "p_true_setting": float(pw[si])}
            for k, m in est.items():
                ch = int(np.argmax(m))
                row[f"{k}_ok"] = ch == best
                row[f"{k}_regret"] = float(mu[best] - mu[ch])
            rows.append(row)
    R_ = pd.DataFrame(rows)
    for b in ("point", "mean", "bayes8", "bayes16", "bayes32"):
        R_[f"room_vs_{b}"] = R_.ideal_ok.astype(int) - R_[f"{b}_ok"].astype(int)          # +1, 0, -1 (net)
        R_[f"regret_gain_vs_{b}"] = R_[f"{b}_regret"] - R_.ideal_regret
    return R_


def boot_ci(x, n: int = 2000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
