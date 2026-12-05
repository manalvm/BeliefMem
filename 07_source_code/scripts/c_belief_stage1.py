"""Experiment C Stage 1 (EXPLORATORY; run despite the Stage-0 NO-GO). Protocol: C_BELIEF_STAGE1.md.
Usage: python scripts/c_belief_stage1.py --workers 4"""
import argparse
import json
import multiprocessing as mp
import os
import time
import _common  # noqa: F401
from itertools import product

import numpy as np
import pandas as pd
import yaml

OFFSET, N_BOARDS, FAIL, N = 4_300_000, 60, -60.0, 30
SHORT = {"S1-NS-short", "S1-REC-short"}
NET = "checkpoints/c_belief_net_pure.pt"
NET_SHA = "07ec22a48822e73a7b935b205de96b31328d989ce9a3f204ab82ad3495487058"
_NETC = {}


def job(spec):
    import torch
    torch.set_num_threads(1)
    from boardmem import c5confirm as A
    from boardmem.bayes_imagine import estimate_slip, posterior_board_samples
    from boardmem.belief import (build_belief_net, jump_evidence_pairs, learned_marginals, mh_valid,
                                 sample_factorized_marginals)
    from boardmem.c3 import agent_for
    from boardmem.env import kernel_from_successors, successor_table_from_jumps
    from boardmem.itmm_teacher import ImaginedEvaluator, imagined_beam
    from boardmem.oracle import SubsetEvaluator, greedy_oracle
    seed, st, p, fp = spec["seed"], spec["setting"], spec["p"], spec["fp"]
    _, rows = A.job({**spec, "dpt_seed": 0})                       # comparators exactly as in Experiment A
    sel = A.select(pd.DataFrame(rows), fp)
    bank, cur, nj = A.build_instance(seed, st, p)
    mem = bank.public(); cands = list(range(len(mem["s"])))
    agent = agent_for(spec["ckpt"], "cpu")
    sidx = A.SETTINGS.index(st)
    p_hat = estimate_slip(mem, N)
    if spec["net"] not in _NETC:
        net = build_belief_net(N); net.load_state_dict(torch.load(spec["net"])); net.eval(); _NETC[spec["net"]] = net
    M = learned_marginals(_NETC[spec["net"]], mem, N)
    rng = lambda c: np.random.default_rng([seed, int(p * 100), sidx, 99, c])
    kern = lambda S: np.stack([kernel_from_successors(successor_table_from_jumps(N, {x: int(b[x]) for x in range(2, N) if b[x] != x}), p_hat) for b in S])
    logq = np.log(np.maximum(M, 1e-12))
    S_fact = sample_factorized_marginals(M, N, rng(1), 32)
    S_valid = mh_valid(lambda b: float(logq[np.arange(2, N), b[2:N]].sum()), N, jump_evidence_pairs(mem, N), rng(2), n_samples=32)
    K_leg = np.stack(posterior_board_samples(mem, N, nj, fp["bayes_tau"], 32, np.random.default_rng([seed, int(p * 100), sidx, 77, 1]))[0])
    evs = {"T-L-fact": ImaginedEvaluator(agent, mem, kern(S_fact), 4 * N),
           "T-L-valid": ImaginedEvaluator(agent, mem, kern(S_valid), 4 * N),
           "T-legacy": ImaginedEvaluator(agent, mem, K_leg, 4 * N)}
    teachers = {k: imagined_beam(e, cands, (8, 16), lambda x: float(x.mean()), 4) for k, e in evs.items()}
    ev = SubsetEvaluator(agent, mem, cur.P, 4 * N)
    out = []
    base = {"board": spec["board"], "setting": st, "p": p}
    for B in (8, 16):
        for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
            r = sel[(sel.B == B) & (sel.method == m)].iloc[0]
            out.append({**base, "B": B, "method": m, "J": float(r.J), "size": int(r.chosen.rsplit("_k", 1)[1]), "imag_minus_true": r.imag_minus_true})
        for name, sets in teachers.items():
            S = sets[B]; J = ev.value(S)
            out.append({**base, "B": B, "method": name, "J": J, "size": len(S), "imag_minus_true": float(evs[name].samples([S])[0].mean()) - J})
        Jg, Sg, _ = greedy_oracle(ev, cands, B)
        out.append({**base, "B": B, "method": "privileged greedy oracle", "J": Jg, "size": len(Sg), "imag_minus_true": np.nan})
    return spec, out


def main():
    from boardmem import c5confirm as A
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root = _common.ROOT
    assert A.sha256(root / NET) == NET_SHA, "frozen belief network changed"
    out = root / "results" / "c_belief_stage1"; (out / "shards").mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
    used = cfg["used_seed_ranges"] + [[2_000_000, 2_001_199], [2_050_000, 2_051_199], [3_000_000, 3_000_059], [3_050_000, 3_050_059],
                                      [4_000_000, 4_019_999], [4_050_000, 4_069_999], [4_100_000, 4_100_099], [4_150_000, 4_150_099],
                                      [4_200_000, 4_200_099], [4_250_000, 4_250_099]]
    for a, b in used:
        for c, d in ((OFFSET, OFFSET + N_BOARDS - 1), (OFFSET + 50_000, OFFSET + 50_000 + N_BOARDS - 1)):
            assert d < a or b < c, "seed overlap"
    fp = A.frozen_params(cfg, root)
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    specs = [{"seed": OFFSET + b, "board": b, "setting": st, "p": p, "klist": klist, "fp": fp, "bayes_tau": fp["bayes_tau"],
              "n_samples": cfg["n_posterior_samples"], "ckpt": str(root / cfg["checkpoints"][0]), "net": str(root / NET)}
             for b in range(N_BOARDS) for st, p in product(A.SETTINGS, cfg["slip_p"])]
    name = lambda s: f"{s['setting']}_{s['p']}_{s['board']}.pkl"
    todo = [s for s in specs if not (out / "shards" / name(s)).exists()]
    print(f"[S1] {len(specs) - len(todo)} done; running {len(todo)}", flush=True)
    t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for s, rows in pool.imap_unordered(job, todo, chunksize=1):
            tmp = out / "shards" / (name(s) + ".tmp"); pd.to_pickle(rows, tmp); os.replace(tmp, out / "shards" / name(s)); done += 1
            if done % 100 == 0:
                print(f"[S1] {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    R = pd.DataFrame([r for s in specs for r in pd.read_pickle(out / "shards" / name(s))])
    R["group"] = np.where(R.setting.isin(SHORT), "short", "original")
    R.to_csv(out / "rows.csv.gz", index=False)
    W = R.groupby(["board", "method"]).J.mean().unstack()
    def c(a, b, T=W):
        m, lo, hi, _ = A.boot((T[a] - T[b]).to_numpy()); return {"d": m, "ci95": [lo, hi]}
    fr = lambda m: float((R[R.method == m].J <= FAIL).mean())
    prim = {**c("T-L-fact", "point IMAGINE"), "fail_T-L-fact": fr("T-L-fact"), "fail_point": fr("point IMAGINE")}
    prim["promising"] = prim["ci95"][0] > 0 and prim["fail_T-L-fact"] <= prim["fail_point"]
    gl = W["T-legacy"].mean(); closure = (W["T-L-fact"].mean() - gl) / (W["privileged greedy oracle"].mean() - gl)
    sec = {"T-L-fact - T-legacy": c("T-L-fact", "T-legacy"), "T-L-valid - point IMAGINE": c("T-L-valid", "point IMAGINE"),
           "T-L-valid - T-legacy": c("T-L-valid", "T-legacy"), "T-L-fact - best fixed rule": c("T-L-fact", "best fixed rule"),
           "T-legacy - point IMAGINE": c("T-legacy", "point IMAGINE"), "gap closure (T-L-fact vs T-legacy -> oracle)": float(closure)}
    for grp in ("original", "short"):
        Wg = R[R.group == grp].groupby(["board", "method"]).J.mean().unstack()
        sec[f"T-L-fact - point IMAGINE ({grp})"] = c("T-L-fact", "point IMAGINE", Wg)
        sec[f"T-L-fact - T-legacy ({grp})"] = c("T-L-fact", "T-legacy", Wg)
    summ = (R.groupby("method").agg(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("J", lambda v: float((v <= FAIL).mean())),
                                    size=("size", "mean"), imag_minus_true=("imag_minus_true", "mean")).round(3).reset_index()
            .sort_values("J_mean", ascending=False))
    by = (R.groupby(["group", "B", "method"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                                  fail_rate=("J", lambda v: float((v <= FAIL).mean()))).round(3).reset_index())
    rep = {"label": "Experiment C Stage 1 - EXPLORATORY (run despite the Stage-0 NO-GO)", "primary": prim,
           "VERDICT": "promising" if prim["promising"] else "not promising", "secondary": sec, "minutes": round((time.time() - t0) / 60, 1)}
    summ.to_csv(out / "summary.csv", index=False); by.to_csv(out / "summary_by_group_B.csv", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(by.to_string(index=False)); print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
