"""Experiment C step 0 — imagined-teacher feasibility test. Protocol: C_TEACHER_TEST.md (committed before running).
Usage: python scripts/c_teacher_test.py --workers 4"""
import argparse
import json
import multiprocessing as mp
import os
import time
import _common  # noqa: F401
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

OFFSET, N_BOARDS, FAIL = 3_000_000, 60, -60.0
SHORT = {"S1-NS-short", "S1-REC-short"}


def job(spec):
    import torch
    torch.set_num_threads(1)
    from boardmem import c5confirm as A
    from boardmem.bayes_imagine import posterior_board_samples
    from boardmem.c3 import agent_for
    from boardmem.env import kernel_from_successors
    from boardmem.itmm_teacher import ImaginedEvaluator, cvar, imagined_beam
    from boardmem.oracle import SubsetEvaluator, greedy_oracle
    from boardmem.structure import estimated_successors
    seed, st, p, fp = spec["seed"], spec["setting"], spec["p"], spec["fp"]
    # comparators exactly as in Experiment A (same candidates, same posterior samples, frozen parameters)
    _, rows = A.job({**spec, "dpt_seed": 0})
    sel = A.select(pd.DataFrame(rows), fp)
    bank, cur, nj = A.build_instance(seed, st, p)
    mem = bank.public(); cands = list(range(len(mem["s"])))
    agent = agent_for(spec["ckpt"], "cpu")
    sidx = A.SETTINGS.index(st)
    Ks = np.stack(posterior_board_samples(mem, A.N, nj, fp["bayes_tau"], spec["n_samples"],
                                          np.random.default_rng([seed, int(p * 100), sidx, 77, 1]))[0])  # == Bayesian IMAGINE's samples
    iev = ImaginedEvaluator(agent, mem, Ks, 4 * A.N)
    pev = ImaginedEvaluator(agent, mem, kernel_from_successors(estimated_successors(mem, A.N), 0.1)[None], 4 * A.N)
    teachers = {"T-mean": imagined_beam(iev, cands, (8, 16), lambda x: float(x.mean()), 4),
                "T-CVaR": imagined_beam(iev, cands, (8, 16), lambda x: cvar(x, 0.2), 4),
                "EXPL T-point": imagined_beam(pev, cands, (8, 16), lambda x: float(x.mean()), 4)}
    ev = SubsetEvaluator(agent, mem, cur.P, 4 * A.N)
    out = []
    base = {"board": spec["board"], "setting": st, "p": p}
    for B in (8, 16):
        for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE", "privileged best candidate"):
            r = sel[(sel.B == B) & (sel.method == m)].iloc[0]
            out.append({**base, "B": B, "method": m, "J": float(r.J), "size": int(r.chosen.rsplit("_k", 1)[1]), "imag_minus_true": r.imag_minus_true})
        for name, sets in teachers.items():
            S = sets[B]
            J = ev.value(S)
            imag = float((iev if name != "EXPL T-point" else pev).samples([S])[0].mean())
            out.append({**base, "B": B, "method": name, "J": J, "size": len(S), "imag_minus_true": imag - J})
        Jg, Sg, _ = greedy_oracle(ev, cands, B)
        out.append({**base, "B": B, "method": "privileged greedy oracle", "J": Jg, "size": len(Sg), "imag_minus_true": np.nan})
    return spec, out


def main():
    from boardmem import c5confirm as A
    from boardmem.stats import holm
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root = _common.ROOT
    out = root / "results" / "c_teacher_test"; (out / "shards").mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
    for a, b in cfg["used_seed_ranges"] + [(2_000_000, 2_001_199), (2_050_000, 2_051_199)]:
        for c, d in ((OFFSET, OFFSET + N_BOARDS - 1), (OFFSET + 50_000, OFFSET + 50_000 + N_BOARDS - 1)):
            assert d < a or b < c, "seed overlap"
    fp = A.frozen_params(cfg, root)
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    specs = [{"seed": OFFSET + b, "board": b, "setting": st, "p": p, "klist": klist, "fp": fp, "bayes_tau": fp["bayes_tau"],
              "n_samples": cfg["n_posterior_samples"], "ckpt": str(root / cfg["checkpoints"][0])}
             for b in range(N_BOARDS) for st, p in product(A.SETTINGS, cfg["slip_p"])]
    name = lambda s: f"{s['setting']}_{s['p']}_{s['board']}.pkl"
    todo = [s for s in specs if not (out / "shards" / name(s)).exists()]
    print(f"[C0] {len(specs) - len(todo)} done; running {len(todo)}", flush=True)
    t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for s, rows in pool.imap_unordered(job, todo, chunksize=1):
            tmp = out / "shards" / (name(s) + ".tmp"); pd.to_pickle(rows, tmp); os.replace(tmp, out / "shards" / name(s)); done += 1
            if done % 100 == 0:
                print(f"[C0] {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame([r for s in specs for r in pd.read_pickle(out / "shards" / name(s))])
    R["group"] = np.where(R.setting.isin(SHORT), "short", "original")
    R.to_csv(out / "rows.csv.gz", index=False)
    W = R.groupby(["board", "method"]).J.mean().unstack()
    res, pv = {}, {}
    for T in ("T-mean", "T-CVaR"):
        m, lo, hi, p = A.boot((W[T] - W["point IMAGINE"]).to_numpy())
        fr_t = float((R[R.method == T].J <= FAIL).mean()); fr_p = float((R[R.method == "point IMAGINE"].J <= FAIL).mean())
        res[T] = {"d_vs_point": m, "ci95": [lo, hi], "p_boot": p, "fail_rate": fr_t, "fail_rate_point": fr_p}
        pv[T] = p
    for T, ph in holm(pv).items():
        res[T]["p_holm"] = ph
        res[T]["GO_criteria_met"] = res[T]["d_vs_point"] > 0 and ph < 0.05 and res[T]["fail_rate"] <= res[T]["fail_rate_point"]
    expl = {}
    for a, b in [("EXPL T-point", "point IMAGINE"), ("T-mean", "best fixed rule"), ("T-CVaR", "T-mean"),
                 ("T-mean", "Bayesian IMAGINE"), ("privileged greedy oracle", "point IMAGINE")]:
        m, lo, hi, _ = A.boot((W[a] - W[b]).to_numpy()); expl[f"{a} - {b}"] = {"d": m, "ci95": [lo, hi]}
    for grp in ("original", "short"):
        Wg = R[R.group == grp].groupby(["board", "method"]).J.mean().unstack()
        for T in ("T-mean", "T-CVaR"):
            m, lo, hi, _ = A.boot((Wg[T] - Wg["point IMAGINE"]).to_numpy()); expl[f"{T} - point IMAGINE ({grp})"] = {"d": m, "ci95": [lo, hi]}
    summ = (R.groupby(["method"]).agg(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("J", lambda v: float((v <= FAIL).mean())),
                                      size=("size", "mean"), imag_minus_true=("imag_minus_true", "mean"))
            .round(3).reset_index().sort_values("J_mean", ascending=False))
    by = (R.groupby(["group", "B", "method"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                                  fail_rate=("J", lambda v: float((v <= FAIL).mean())), size=("size", "mean"))
          .round(3).reset_index())
    fails = (R[R.method.isin(["point IMAGINE", "T-mean", "T-CVaR"])].assign(fail=lambda x: x.J <= FAIL)
             .groupby(["method", "fail"]).agg(n=("J", "size"), imag_minus_true=("imag_minus_true", "mean"),
                                              short_share=("group", lambda g: float((g == "short").mean())),
                                              p0_share=("p", lambda v: float((v == 0).mean()))).round(3).reset_index())
    rep = {"label": "Experiment C step 0 - imagined-teacher feasibility test (pre-registered; no manager trained)",
           "primary": res, "DECISION": "GO" if any(v["GO_criteria_met"] for v in res.values()) else "NO-GO",
           "exploratory": expl, "minutes": round((time.time() - t0) / 60, 1)}
    summ.to_csv(out / "summary.csv", index=False); by.to_csv(out / "summary_by_group_B.csv", index=False)
    fails.to_csv(out / "failures.csv", index=False); (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(by.to_string(index=False)); print(fails.to_string(index=False))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
