"""G3-BANDIT analysis as pre-registered in G3_BANDIT.md Part 2 and Amendment 1 (H = 500 dropped). Usage: python scripts/g3_bandit_analyse.py [--mode full|quick]"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from boardmem.c5confirm import boot, holm  # noqa: E402

TL, PT, BY, RULE = "T-L-fact", "point IMAGINE", "Bayesian IMAGINE", "best fixed rule"
STUDY = ((100, "primary", "k100_s0", ("k100_s1", "k100_s2"), "k100_ns0"),
         (32, "reference", "k32_s0", (), "k32_ns0"))


def board_diff(R, a_agent, a_meth, b_agent, b_meth, col="J"):
    A = R[(R.agent == a_agent) & (R.method == a_meth)].groupby("board")[col].mean()
    B = R[(R.agent == b_agent) & (R.method == b_meth)].groupby("board")[col].mean()
    d = (A - B).dropna()
    m, lo, hi, p = boot(d.to_numpy())
    return {"d": m, "ci95": [lo, hi], "p_two": p, "n_boards": int(len(d))}


def verdict(r):
    return bool(r["p_holm"] < 0.05 and r["d"] > 0 and r["ci95"][0] > 0)


def family(dct, mark=True):
    if not dct:
        return dct
    ph = holm({k: v["p_two"] for k, v in dct.items()})
    for k in dct:
        dct[k]["p_holm"] = ph[k]
        if mark:
            dct[k]["supported"] = verdict(dct[k])
    return dct


def study(R, H, s0, reps, ns):
    prim = family({f"H1-H{H}: {TL} - {PT} ({s0})": board_diff(R, s0, TL, s0, PT),
                   f"H2-H{H}: DPT + {TL} - DPT-NS + {RULE}": board_diff(R, s0, TL, ns, RULE)})
    sec = family({f"{TL} - {RULE}": board_diff(R, s0, TL, s0, RULE), f"{TL} - {BY}": board_diff(R, s0, TL, s0, BY),
                  f"failure rate {TL} - {PT}": board_diff(R, s0, TL, s0, PT, "fail")}, mark=False)
    rep = family({f"replication {s}: {TL} - {PT}": board_diff(R, s, TL, s, PT) for s in reps if (R.agent == s).any()})
    R0 = R[R.agent == s0]
    desc = {}
    for st, g in R0.groupby("setting"):
        desc[f"{st}: {TL} - {PT}"] = board_diff(g, s0, TL, s0, PT)
    for B, g in R0.groupby("B"):
        desc[f"B={B}: {TL} - {PT}"] = board_diff(g, s0, TL, s0, PT)
    for seen, g in R0.groupby("best_seen"):
        desc[f"current best arm sampled={seen}: {TL} - {PT}"] = board_diff(g, s0, TL, s0, PT)
    desc[f"{TL} - T-legacy (same search, belief swapped)"] = board_diff(R, s0, TL, s0, "T-legacy")
    desc[f"{TL} - full history ({H}, over budget)"] = board_diff(R, s0, TL, s0, f"full history ({H}, over budget; reference)")
    desc[f"DPT-NS {TL} - DPT-NS {RULE}"] = board_diff(R, ns, TL, ns, RULE)
    first = R0.drop_duplicates(["board", "setting"])
    summ = R.groupby(["agent", "method"]).agg(J_mean=("J", "mean"), regret=("regret", "mean"), fail_rate=("fail", "mean"),
                                              size=("size", "mean"), stale_frac=("stale_frac", "mean"),
                                              optimism=("imag_minus_true", "mean")).reset_index()
    secs = {c.replace("sec_", ""): float(first[c].median()) for c in R.columns if c.startswith("sec_")}
    return {"primary": prim, "VERDICT": {k: ("SUPPORTED" if v["supported"] else "NOT SUPPORTED") for k, v in prim.items()},
            "secondary": sec, "replication": rep, "descriptive": desc, "median_seconds_per_instance_both_B": secs,
            "belief_mean_abs_error": {c: float(first[f"belief_err_{c}"].mean()) for c in ("learned", "bayes", "point")}}, summ


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full", choices=["full", "quick"]); a = ap.parse_args()
    out = ROOT / "results" / ("g3_bandit" if a.mode == "full" else "g3_bandit_quick")
    gate = pd.read_csv(out / "gate.csv") if (out / "gate.csv").exists() else None
    rep = {"label": "G3-BANDIT (pre-registered: G3_BANDIT.md)", "mode": a.mode}
    for H, role, s0, reps, ns in STUDY:
        f = out / f"rows_H{H}.csv.gz"
        if not f.exists():
            continue
        R = pd.read_csv(f)
        r, summ = study(R, H, s0, reps, ns)
        if gate is not None:
            gp = dict(zip(gate.agent, gate.PASS))
            r["gate"] = {k: bool(gp.get(k, False)) for k in (s0, ns) + tuple(reps)}
            if not (r["gate"][s0] and r["gate"][ns]):
                r["VERDICT"] = {k: "NOT EVALUABLE (ICL gate failed)" for k in r["VERDICT"]}
            for k in r["replication"]:
                if not r["gate"].get(k.split()[1].rstrip(":"), False):
                    r["replication"][k]["supported"] = "NOT EVALUABLE (ICL gate failed)"
        rep[f"H{H} ({role})"] = r
        summ.to_csv(out / f"summary_H{H}.csv", index=False)
    if "H100 (primary)" in rep:                                     # top level = the primary study (notebook REPORT cell)
        for k in ("primary", "VERDICT", "descriptive"):
            rep[k] = rep["H100 (primary)"][k]
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: (v.get("VERDICT") if isinstance(v, dict) else v) for k, v in rep.items() if k != "descriptive"}, indent=1))


if __name__ == "__main__":
    main()
