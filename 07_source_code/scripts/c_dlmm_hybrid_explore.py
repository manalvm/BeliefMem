"""Experiment C Stage 3b (EXPLORATORY): student + imagined verification. Protocol: C_DLMM_HYBRID_EXPLORE.md.
Usage: python scripts/c_dlmm_hybrid_explore.py --workers 4"""
import argparse
import json
import time
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd

import c_dlmm_stage3 as S3

OFFSET, N_BOARDS, FAIL = 5_400_000, 50, -60.0
MODELS = ["results/c_dlmm_stage3_kaggle/models/transformer_tau1_r2_s%d.pt" % s for s in range(3)]
SHA = ["7e226ec3b9c882d16bea6c9c7a31d7c28ad7dcc817724b619328ad3b026c8874", "df06ae6fb32bc5a0745efa7b3d4cd3a9768e1361f14bda390d8fa7a91bd59803",
       "320a4ab984c28ecfea499319ac9240dc7bb27976e983a1443970a99576b61393"]
CFG = {"name": "transformer_tau1", "encoder": "transformer", "tau": 1.0}
KAPPA, MODE = 20.0, "stop"


def job(spec):
    import torch
    from boardmem.bayes_imagine import estimate_slip
    from boardmem.belief import learned_marginals, sample_factorized_marginals
    from boardmem.dlmm import decode, features, rollout_states
    from boardmem.env import kernel_from_successors, successor_table_from_jumps
    from boardmem.itmm_teacher import ImaginedEvaluator
    from boardmem.oracle import SubsetEvaluator
    net, ag, cfgy = S3.ctx(0)
    mem, cur, nj, sidx = S3.instance(spec["seed"], spec["setting"], spec["p"])
    ev = SubsetEvaluator(ag, mem, cur.P, 4 * S3.N)
    comp = S3.comparators(spec, spec["fp"], cfgy, 0)
    res, _, _, tsec, _ = S3.teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx)
    lite, _, _, lsec, _ = S3.teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx, width=1, n_samp=8)
    nets = S3.nets_for([str(_common.ROOT / m) for m in MODELS], CFG)
    torch.set_num_threads(1)
    # student (Stage-3 decision) + hybrid; timing covers everything the method needs at decision time
    t0 = time.perf_counter()
    M = learned_marginals(net, mem, S3.N); p_hat = estimate_slip(mem, S3.N)
    feat = features(mem, S3.N, net, ag, p_hat, M)
    stud = {B: decode(nets, feat, B, KAPPA, MODE) for B in (8, 16)}
    t_student = time.perf_counter() - t0
    t1 = time.perf_counter()
    seq = rollout_states(nets, feat, 17, KAPPA)[1:]                       # prefixes of size 1..16
    rng = np.random.default_rng([spec["seed"], int(spec["p"] * 100), sidx, 99, 1])   # == teacher's samples
    Sm = sample_factorized_marginals(M, S3.N, rng, 32)
    t_pre = time.perf_counter() - t1                                     # counted in both hybrids' time
    kern = lambda Ss: np.stack([kernel_from_successors(successor_table_from_jumps(S3.N, {x: int(b[x]) for x in range(2, S3.N) if b[x] != x}), p_hat) for b in Ss])
    hyb, hsec = {}, {}
    for k in (8, 32):
        t1 = time.perf_counter()
        iev = ImaginedEvaluator(ag, mem, kern(Sm[:k]), 4 * S3.N)
        for B in (8, 16):
            cands = list(dict.fromkeys([P for P in seq if len(P) <= B] + [stud[B]]))
            sc = [float(x.mean()) for x in iev.samples(cands)]
            hyb[(k, B)] = cands[int(np.argmax(sc))]
        hsec[k] = t_student + t_pre + (time.perf_counter() - t1)
    rows = []
    meta = {k: spec[k] for k in ("board", "setting", "p", "seed")}
    for B in (8, 16):
        for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
            rows.append({"method": m, "B": B, "J": comp[(B, m)][0], "size": comp[(B, m)][1]})
        for m, S, sec in (("teacher T-L-fact", res[B], tsec), ("T-L-fact-lite", lite[B], lsec), ("student DLMM", stud[B], t_student),
                          ("hybrid-8", hyb[(8, B)], hsec[8]), ("hybrid-32", hyb[(32, B)], hsec[32])):
            rows.append({"method": m, "B": B, "J": ev.value(S), "size": len(S), "sec": sec})
    return spec, {"rows": [{**meta, **r} for r in rows]}


def main():
    from boardmem import c5confirm as A
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    root = _common.ROOT
    assert [A.sha256(root / m) for m in MODELS] == SHA, "Stage-3 final models changed"
    st = S3.Stage3("full", a.workers, print)                                # seed-range checks + frozen params
    used = [(5_000_000, 5_002_999), (5_100_000, 5_100_099), (5_200_000, 5_200_099), (5_300_000, 5_301_019)]
    used += [(x + 50_000, y + 50_000) for x, y in used]
    for c, d in ((OFFSET, OFFSET + N_BOARDS - 1), (OFFSET + 50_000, OFFSET + 50_000 + N_BOARDS - 1)):
        for x, y in used:
            assert d < x or y < c, "seed overlap"
    out = root / "results" / "c_dlmm_hybrid_explore"; out.mkdir(parents=True, exist_ok=True)
    specs = [{"seed": OFFSET + b, "board": b, "setting": s, "p": p, "fp": st.fp} for b in range(N_BOARDS) for s, p in S3.CELLS]
    t0 = time.time()
    res = S3.pool_run(job, specs, out / "shards", S3.Stage3.nm, a.workers, print)
    R = pd.DataFrame([r for x in res for r in x["rows"]]); R.to_csv(out / "rows.csv.gz", index=False)
    R["fail"] = (R.J <= FAIL).astype(float)
    W = R.groupby(["board", "method"]).J.mean().unstack()
    def c(a_, b_, col="J"):
        w = R.groupby(["board", "method"])[col].mean().unstack(); m, lo, hi, p = A.boot((w[a_] - w[b_]).to_numpy())
        return {"d": m, "ci95": [lo, hi], "p_two": p}
    inst = R.drop_duplicates(["board", "setting", "p", "method"])
    med = inst.groupby("method").sec.median()
    prim = {"hybrid-8 - point IMAGINE": c("hybrid-8", "point IMAGINE"), "hybrid-8 - teacher": c("hybrid-8", "teacher T-L-fact"),
            "speed-up hybrid-8 (median teacher s / median hybrid-8 s)": float(med["teacher T-L-fact"] / med["hybrid-8"])}
    prim["promising"] = bool(prim["hybrid-8 - point IMAGINE"]["ci95"][0] > 0 and prim["hybrid-8 - teacher"]["ci95"][0] > -1.0
                             and prim["speed-up hybrid-8 (median teacher s / median hybrid-8 s)"] >= 20)
    sec = {k: c(*k.split(" | ")) for k in ("hybrid-8 | student DLMM", "hybrid-8 | T-L-fact-lite", "hybrid-32 | teacher T-L-fact",
                                           "student DLMM | teacher T-L-fact", "hybrid-8 | teacher T-L-fact")}
    sec["failure hybrid-8 - teacher"] = c("hybrid-8", "teacher T-L-fact", "fail")
    summ = pd.DataFrame({"J_mean": W.mean(), "J_median": R.groupby("method").J.median(), "fail": R.groupby("method").fail.mean(),
                         "size": R.groupby("method")["size"].mean(), "median_sec": med}).sort_values("J_mean", ascending=False).round(4)
    summ.to_csv(out / "summary.csv")
    rep = {"label": "Stage 3b student + verify - EXPLORATORY (C_DLMM_HYBRID_EXPLORE.md)", "primary": prim,
           "VERDICT": "promising" if prim["promising"] else "not promising", "secondary": sec, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(summ.to_string()); print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
