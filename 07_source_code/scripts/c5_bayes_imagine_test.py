"""C5-B1 FINAL TEST (evaluated once). Everything frozen from val-select (results/c5_bayes_imagine/tuning_val_select.json):
default rule, tuned k, point IMAGINE delta, Bayesian IMAGINE tau/beta/delta. No re-tuning.
Fresh, untouched boards: seeds 1100000+ (families +50000), 100 boards x 15 (setting, p) combos x B in {8, 16}.
Primary (confirmatory): Bayes IMAGINE - best fixed rule, pooled, board-bootstrap 95% CI > 0.
Secondary: Bayes - point IMAGINE; point IMAGINE - rule; per group (original/short) x B; medians; failure rates.
MODEL-BASED SELECTION, not learned memory management. Usage: python scripts/c5_bayes_imagine_test.py --workers 4
"""
import argparse
import json
import _common  # noqa: F401
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5_bayes_imagine as b1  # noqa: E402


def main():
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    val = _common.ROOT / "results" / "c5_bayes_imagine"
    out = _common.ROOT / "results" / "c5_bayes_imagine_test"; out.mkdir(parents=True, exist_ok=True)
    (out / "PROTOCOL.txt").write_text(__doc__)
    T = json.loads((val / "tuning_val_select.json").read_text())
    tuned_k = {int(B): {r: int(k) for r, k in v.items()} for B, v in T["tuned_k"].items()}
    default = {int(B): (v[0], int(v[1])) for B, v in T["default_rule"].items()}
    tun = T["selection"]
    for c in tun.values():
        c["tau"] = None if c["tau"] in (None, "None") else float(c["tau"])
    klist = {B: {r: sorted({B, tuned_k[B][r]}) for r in b1.RULES} for B in (8, 16)}
    D = b1.run_phase("test", klist, out, args.workers)

    def sc(c):
        if c["method"] == "point":
            return "imag_point", "imag_point"
        t, b = c["tau"], c["beta"]
        return (lambda g, t=t, b=b: g[f"bmean_tau{t:g}"] - b * g[f"bstd_tau{t:g}"]), f"bmean_tau{t:g}"
    methods = {name: (sc(c)[0], c["delta"], sc(c)[1]) for name, c in tun.items() if name != "Bayes-LCB IMAGINE"}
    E = b1.evaluate(D, default, pd.Series(True, index=D.index), methods)
    E["group"] = np.where(E.setting.isin(b1.SHORT), "short", "original")
    E.to_csv(out / "test_eval_rows.csv", index=False)
    agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("J", lambda v: float((v <= b1.FAIL).mean())),
               fallback_rate=("fallback", "mean"), n=("J", "size"))
    pooled = E.groupby("method").agg(**agg).round(3).reset_index().sort_values("J_mean", ascending=False)
    by = E.groupby(["group", "B", "method"]).agg(**agg).round(3).reset_index()

    def contrast(a, b, sub):
        W = sub.groupby(["board", "method"]).J.mean().unstack()
        m_, lo, hi = paired_bootstrap_mean_ci((W[a] - W[b]).to_numpy())
        return {"dJ": round(m_, 3), "ci": [round(lo, 3), round(hi, 3)]}
    pairs = {"PRIMARY Bayes - best fixed rule": ("Bayes-mean IMAGINE", "best fixed rule"),
             "Bayes - point IMAGINE": ("Bayes-mean IMAGINE", "point IMAGINE"),
             "point IMAGINE - best fixed rule": ("point IMAGINE", "best fixed rule")}
    con = {"pooled": {k: contrast(a, b, E) for k, (a, b) in pairs.items()}}
    for g in ("original", "short"):
        for B in (8, 16):
            con[f"{g}_B{B}"] = {k: contrast(a, b, E[(E.group == g) & (E.B == B)]) for k, (a, b) in pairs.items()}
    rep = {"label": "FINAL TEST (evaluated once, all settings frozen from val-select); model-based selection",
           "frozen": {"default_rule": default, "tuned_k": tuned_k, "selection": tun},
           "contrasts": con, "PRIMARY_CONFIRMED": con["pooled"]["PRIMARY Bayes - best fixed rule"]["ci"][0] > 0}
    pooled.to_csv(out / "test_summary_pooled.csv", index=False); by.to_csv(out / "test_summary_by_group.csv", index=False)
    (out / "test_report.json").write_text(json.dumps(rep, indent=2, default=str))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(pooled.to_string(index=False)); print(by.to_string(index=False)); print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
