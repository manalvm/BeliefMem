"""G-SLIPSHIFT (pre-registered: G_SLIPSHIFT.md): the dice dynamics change during the history. Every method is frozen.
Each job = the unchanged G1 job (both backbones, all G1 methods) + two DPT-only references: the history-estimated slip
p_hat, and T-L-fact with the TRUE current slip in its kernels (isolates the cost of the stationary-slip assumption).
Usage: python scripts/g_slipshift.py --mode full|quick --workers 4"""
import argparse
import json
import time
import _common  # noqa: F401
from itertools import product

import numpy as np
import pandas as pd

import c_dlmm_stage3 as S3
import g1_generalization as G1

MODES = {"full": dict(off=5_900_000, n=100), "quick": dict(off=9_670_000, n=2)}
PS = [0.0, 0.1, 0.2]
FAIL = -60.0


def job(spec):
    from boardmem.slipshift import install
    install()
    from boardmem.env import kernel_from_successors, successor_table_from_jumps
    from boardmem.belief import sample_factorized_marginals
    from boardmem.itmm_teacher import ImaginedEvaluator, imagined_beam
    from boardmem.oracle import SubsetEvaluator
    from boardmem.teacher_trace import stage2_teacher_inputs
    _, rows = G1.job(spec)
    net, ag, _ = S3.ctx(0)
    mem, cur, _, sidx = S3.instance(spec["seed"], spec["setting"], spec["p"])
    M, p_hat, _ = stage2_teacher_inputs(net, ag, mem, S3.N, spec["seed"], spec["p"], sidx)
    S = sample_factorized_marginals(M, S3.N, np.random.default_rng([spec["seed"], int(spec["p"] * 100), sidx, 99, 1]), 32)
    K = np.stack([kernel_from_successors(successor_table_from_jumps(S3.N, {x: int(b[x]) for x in range(2, S3.N) if b[x] != x}), float(spec["p"])) for b in S])
    res = imagined_beam(ImaginedEvaluator(ag, mem, K, 4 * S3.N), list(range(len(mem["s"]))), (8, 16), lambda x: float(x.mean()), 4)
    ev = SubsetEvaluator(ag, mem, cur.P, 4 * S3.N)
    meta = {k: spec[k] for k in ("board", "setting", "p", "seed")}
    for B in (8, 16):
        rows.append({**meta, "backbone": "DPT", "method": "teacher T-L-fact, true current slip (reference)", "B": B, "J": ev.value(res[B]), "size": len(res[B])})
    for r in rows:
        r["p_hat"] = p_hat
    return spec, rows


def main():
    from boardmem import c5confirm as A
    from boardmem.slipshift import P_OLD, SLIP_SETTINGS, install
    install()
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="quick", choices=list(MODES)); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); m = MODES[a.mode]
    root = _common.ROOT
    st = S3.Stage3("quick", 1, print)                                   # frozen params + frozen belief-net hash check
    used = [(5_000_000, 5_002_999), (5_100_000, 5_100_099), (5_200_000, 5_200_099), (5_300_000, 5_302_039), (5_400_000, 5_400_049),
            (5_500_000, 5_500_099), (5_600_000, 5_600_149), (5_700_000, 5_700_099), (9_500_000, 9_520_001), (9_660_000, 9_660_001),
            (2_000_000, 2_001_199), (4_000_000, 4_400_099), (3_000_000, 3_000_059)]
    used += [(x + d, y + d) for x, y in used for d in (50_000, 100_000)]
    for c, d in [(m["off"] + d, m["off"] + m["n"] - 1 + d) for d in (0, 50_000)]:
        for x, y in used:
            assert d < x or y < c, f"seed overlap {c}-{d} vs {x}-{y}"
    out = root / "results" / ("g_slipshift" if a.mode == "full" else "g_slipshift_quick"); out.mkdir(parents=True, exist_ok=True)
    specs = [{"seed": m["off"] + b, "board": b, "setting": s, "p": p, "fp": st.fp} for b in range(m["n"]) for s, p in product(SLIP_SETTINGS, PS)]
    t0 = time.time()
    res = S3.pool_run(job, specs, out / "shards", S3.Stage3.nm, a.workers, print)
    R = pd.DataFrame([r for x in res for r in x]); R["fail"] = (R.J <= FAIL).astype(float)
    R["label"] = R.backbone + " | " + R.method; R["p_old"] = R.p.map(P_OLD)
    R.to_csv(out / "rows.csv.gz", index=False)

    def c(T, x, y):
        w = T.groupby(["board", "label"]).J.mean().unstack(); mm, lo, hi, p = A.boot((w[x] - w[y]).to_numpy())
        return {"d": mm, "ci95": [lo, hi], "p_two": p}
    T, P = "DPT | teacher T-L-fact", "DPT | point IMAGINE"
    prim = {"H1 slip shift: DPT T-L-fact - DPT point IMAGINE": c(R, T, P),
            "H2 slip shift: DPT + T-L-fact - DPT-NS + best fixed rule": c(R, T, "DPT-NS | best fixed rule")}
    adj = A.holm({k: v["p_two"] for k, v in prim.items()})
    for k in prim:
        prim[k]["p_holm"] = adj[k]; prim[k]["supported"] = bool(adj[k] < 0.05 and prim[k]["d"] > 0 and prim[k]["ci95"][0] > 0)
    desc = {f"{s}: DPT T-L-fact - DPT point IMAGINE": c(R[R.setting == s], T, P) for s in SLIP_SETTINGS}
    desc.update({f"p {p_old:g} -> {p:g}: DPT T-L-fact - DPT point IMAGINE": c(R[R.p == p], T, P) for p, p_old in P_OLD.items()})
    desc.update({"DPT T-L-fact true current slip - DPT T-L-fact (cost of the stationary-slip assumption)": c(R, "DPT | teacher T-L-fact, true current slip (reference)", T),
                 "DPT student - DPT point IMAGINE": c(R, "DPT | student DLMM", P),
                 "DPT-NS T-L-fact - DPT-NS best fixed rule": c(R, "DPT-NS | teacher T-L-fact", "DPT-NS | best fixed rule"),
                 "DPT T-L-fact - DPT Bayesian IMAGINE": c(R, T, "DPT | Bayesian IMAGINE")})
    inst = R.drop_duplicates(["board", "setting", "p"])
    slip = inst.groupby(["setting", "p", "p_old"]).p_hat.agg(["mean", "std"]).round(4).reset_index()
    agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), size=("size", "mean"))
    R.groupby(["label"]).agg(**agg).round(3).reset_index().to_csv(out / "summary.csv", index=False)
    R.groupby(["setting", "p", "label"]).agg(**agg).round(3).reset_index().to_csv(out / "summary_by_setting_p.csv", index=False)
    slip.to_csv(out / "slip_estimates.csv", index=False)
    rep = {"label": "G-SLIPSHIFT (pre-registered: G_SLIPSHIFT.md)", "mode": a.mode, "primary": prim,
           "VERDICT": {k: ("SUPPORTED" if v["supported"] else "NOT SUPPORTED") for k, v in prim.items()}, "descriptive": desc,
           "slip_estimates": slip.to_dict("records"), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep["VERDICT"], indent=1)); print(json.dumps(prim, indent=1, default=float))


if __name__ == "__main__":
    main()
