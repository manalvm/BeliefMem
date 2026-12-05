"""Statistics for paired, board-level comparisons (proposal §14)."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def iqm(x) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def paired_bootstrap_mean_ci(diff, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    a = (1 - level) / 2
    return float(d.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def ratio_of_means_ci(num, den, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    """CI for mean(num)/mean(den) with paired board resampling."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    dm = den[idx].mean(1)
    r = np.where(dm > 0, num[idx].mean(1) / np.where(dm > 0, dm, 1), np.nan)
    a = (1 - level) / 2
    point = num.mean() / den.mean() if den.mean() > 0 else float("nan")
    return float(point), float(np.nanquantile(r, a)), float(np.nanquantile(r, 1 - a))


def wilcoxon_p(x, y) -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
