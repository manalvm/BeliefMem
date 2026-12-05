"""Generalization study G1 (pre-registered: G1_GENERALIZATION.md). New kinds of hidden change + the DPT-NS baseline.
Every method is frozen; nothing is trained or tuned. Usage: python scripts/g1_generalization.py --mode full|quick --workers 4"""
import argparse
import json
import time
import _common  # noqa: F401
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import c_dlmm_stage3 as S3

MODES = {"full": dict(off=5_700_000, n=100), "quick": dict(off=9_660_000, n=2)}
ORIG = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
NEW = ["G-LOCAL", "G-ABC", "G-RANDTIME"]
PS = [0.0, 0.1, 0.2]
FAIL = -60.0
NS_CKPT = "checkpoints/dpt_nonstationary_N30_seed0.pt"
STUDENT = ["results/c_dlmm_stage3_kaggle/models/transformer_tau1_r2_s%d.pt" % s for s in range(3)]
STUDENT_CFG = {"name": "transformer_tau1", "encoder": "transformer", "tau": 1.0}


def comparators_ckpt(spec, fp, cfgy, ckpt):
    from boardmem import c5confirm as A
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    _, rows = A.job({"seed": spec["seed"], "board": spec["board"], "setting": spec["setting"], "p": spec["p"], "dpt_seed": 0,
                     "klist": klist, "fp": fp, "bayes_tau": fp["bayes_tau"], "n_samples": cfgy["n_posterior_samples"], "ckpt": ckpt})
    sel = A.select(pd.DataFrame(rows), fp)
    return {(B, m): (float(sel[(sel.B == B) & (sel.method == m)].iloc[0].J), int(sel[(sel.B == B) & (sel.method == m)].iloc[0].chosen.rsplit("_k", 1)[1]))
            for B in (8, 16) for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE")}


def job(spec):
    from boardmem.generalization import install
    install()
    import torch
    from boardmem.c3 import agent_for
    from boardmem.dlmm import decode, features
    from boardmem.oracle import SubsetEvaluator
    root = _common.ROOT
    net, ag, cfgy = S3.ctx(0)
    ag_ns = agent_for(str(root / NS_CKPT), "cpu")
    mem, cur, nj, sidx = S3.instance(spec["seed"], spec["setting"], spec["p"])
    out = []
    for bb, agent, ckpt in (("DPT", ag, str(root / cfgy["checkpoints"][0])), ("DPT-NS", ag_ns, str(root / NS_CKPT))):
        ev = SubsetEvaluator(agent, mem, cur.P, 4 * S3.N)
        comp = comparators_ckpt(spec, spec["fp"], cfgy, ckpt)
        res, _, _, tsec, (M, p_hat, _) = S3.teacher_run(net, agent, mem, spec["seed"], spec["p"], sidx)
        sets = {"teacher T-L-fact": res}
        if bb == "DPT":
            lite, _, _, lsec, _ = S3.teacher_run(net, agent, mem, spec["seed"], spec["p"], sidx, width=1, n_samp=8)
            sets["T-L-fact-lite"] = lite
            torch.set_num_threads(1)
            nets = S3.nets_for([str(root / s) for s in STUDENT], STUDENT_CFG)
            feat = features(mem, S3.N, net, agent, p_hat, M)
            sets["student DLMM"] = {B: decode(nets, feat, B, 20.0, "stop") for B in (8, 16)}
        full = ev.value(tuple(range(len(mem["s"]))))
        for B in (8, 16):
            for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
                out.append({"backbone": bb, "method": m, "B": B, "J": comp[(B, m)][0], "size": comp[(B, m)][1]})
            for m, st in sets.items():
                out.append({"backbone": bb, "method": m, "B": B, "J": ev.value(st[B]), "size": len(st[B])})
            out.append({"backbone": bb, "method": "full history (32, over budget; reference)", "B": B, "J": full, "size": 32})
    meta = {k: spec[k] for k in ("board", "setting", "p", "seed")}
    return spec, [{**meta, **r} for r in out]


def main():
    from boardmem import c5confirm as A
    from boardmem.generalization import install
    install()
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="quick", choices=list(MODES)); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); m = MODES[a.mode]
    root = _common.ROOT
    st = S3.Stage3("quick", 1, print)                                   # frozen params + frozen belief-net hash check
    sha = dict(l.split()[::-1] for l in open(root / "checkpoints" / "SHA256SUMS"))
    assert A.sha256(root / NS_CKPT) == sha[Path(NS_CKPT).name], "DPT-NS checkpoint changed"
    used = [(5_000_000, 5_002_999), (5_100_000, 5_100_099), (5_200_000, 5_200_099), (5_300_000, 5_302_039), (5_400_000, 5_400_049),
            (9_500_000, 9_520_001), (2_000_000, 2_001_199), (4_000_000, 4_400_099), (3_000_000, 3_000_059)]
    used += [(x + d, y + d) for x, y in used for d in (50_000, 100_000)]
    mine = [(m["off"] + d, m["off"] + m["n"] - 1 + d) for d in (0, 50_000, 100_000)]
    for c, d in mine:
        for x, y in used:
            assert d < x or y < c, f"seed overlap {c}-{d} vs {x}-{y}"
    out = root / "results" / ("g1_generalization" if a.mode == "full" else "g1_generalization_quick"); out.mkdir(parents=True, exist_ok=True)
    specs = [{"seed": m["off"] + b, "board": b, "setting": s, "p": p, "fp": st.fp} for b in range(m["n"]) for s, p in product(NEW + ORIG, PS)]
    t0 = time.time()
    res = S3.pool_run(job, specs, out / "shards", S3.Stage3.nm, a.workers, print)
    R = pd.DataFrame([r for x in res for r in x]); R["fail"] = (R.J <= FAIL).astype(float)
    R["label"] = R.backbone + " | " + R.method
    R.to_csv(out / "rows.csv.gz", index=False)

    def c(T, x, y):
        w = T.groupby(["board", "label"]).J.mean().unstack(); mm, lo, hi, p = A.boot((w[x] - w[y]).to_numpy())
        return {"d": mm, "ci95": [lo, hi], "p_two": p}
    Rn = R[R.setting.isin(NEW)]
    prim = {"H1 new change types: DPT T-L-fact - DPT point IMAGINE": c(Rn, "DPT | teacher T-L-fact", "DPT | point IMAGINE"),
            "H2 all settings: DPT + T-L-fact - DPT-NS + best fixed rule": c(R, "DPT | teacher T-L-fact", "DPT-NS | best fixed rule")}
    adj = A.holm({k: v["p_two"] for k, v in prim.items()})
    for k in prim:
        prim[k]["p_holm"] = adj[k]; prim[k]["supported"] = bool(adj[k] < 0.05 and prim[k]["d"] > 0 and prim[k]["ci95"][0] > 0)
    desc = {f"{s}: DPT T-L-fact - DPT point IMAGINE": c(R[R.setting == s], "DPT | teacher T-L-fact", "DPT | point IMAGINE") for s in NEW + ORIG}
    desc.update({"new types: DPT student - DPT point IMAGINE": c(Rn, "DPT | student DLMM", "DPT | point IMAGINE"),
                 "all: DPT-NS T-L-fact - DPT-NS best fixed rule": c(R, "DPT-NS | teacher T-L-fact", "DPT-NS | best fixed rule"),
                 "all: DPT + T-L-fact - DPT-NS + T-L-fact": c(R, "DPT | teacher T-L-fact", "DPT-NS | teacher T-L-fact"),
                 "all: DPT + T-L-fact - DPT-NS full history (over budget)": c(R, "DPT | teacher T-L-fact", "DPT-NS | full history (32, over budget; reference)"),
                 "original settings: DPT T-L-fact - DPT point IMAGINE (replication)": c(R[R.setting.isin(ORIG)], "DPT | teacher T-L-fact", "DPT | point IMAGINE")})
    agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), size=("size", "mean"))
    R.assign(group=np.where(R.setting.isin(NEW), "new", "original")).groupby(["group", "label"]).agg(**agg).round(3).reset_index().to_csv(out / "summary.csv", index=False)
    R.groupby(["setting", "label"]).agg(**agg).round(3).reset_index().to_csv(out / "summary_by_setting.csv", index=False)
    rep = {"label": "G1 generalization (pre-registered: G1_GENERALIZATION.md)", "mode": a.mode, "primary": prim,
           "VERDICT": {k: ("SUPPORTED" if v["supported"] else "NOT SUPPORTED") for k, v in prim.items()}, "descriptive": desc,
           "minutes": round((time.time() - t0) / 60, 1)}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep["VERDICT"], indent=1)); print(json.dumps(prim, indent=1, default=float))


if __name__ == "__main__":
    main()
