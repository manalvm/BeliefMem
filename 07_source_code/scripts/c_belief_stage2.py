"""Experiment C Stage 2 (CONFIRMATORY; pre-registered in C_BELIEF_STAGE2.md, committed before running).
Usage:  python scripts/c_belief_stage2.py --smoke          # timing check on one Stage-1 board (writes nothing)
        python scripts/c_belief_stage2.py --workers 4      # full run (DPT seed 0 first, then 1, 2; resumable)
        python scripts/c_belief_stage2.py --analyse-only   # analysis of the shards present"""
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

OFFSET, N_BOARDS, FAIL, N = 4_400_000, 100, -60.0, 30
DPT_SEEDS = (0, 1, 2)
SHORT = {"S1-NS-short", "S1-REC-short"}
NET = "checkpoints/c_belief_net_pure.pt"
NET_SHA = "07ec22a48822e73a7b935b205de96b31328d989ce9a3f204ab82ad3495487058"
COMPARATORS = ("point IMAGINE", "best fixed rule", "Bayesian IMAGINE")
FAIL_NI_MARGIN = 0.01
_NETC = {}


def job(spec):
    import torch
    torch.set_num_threads(1)
    from boardmem import c5confirm as A
    from boardmem.bayes_imagine import estimate_slip, posterior_board_samples
    from boardmem.belief import build_belief_net, learned_marginals, sample_factorized_marginals
    from boardmem.c3 import agent_for
    from boardmem.env import kernel_from_successors, successor_table_from_jumps
    from boardmem.itmm_teacher import ImaginedEvaluator, imagined_beam
    from boardmem.oracle import SubsetEvaluator, greedy_oracle
    seed, st, p, fp, ds = spec["seed"], spec["setting"], spec["p"], spec["fp"], spec["dpt_seed"]
    t = {}
    t0 = time.perf_counter()
    _, rows = A.job(spec)                                          # comparators exactly as in Experiment A
    sel = A.select(pd.DataFrame(rows), fp)
    t["comparators"] = time.perf_counter() - t0
    bank, cur, nj = A.build_instance(seed, st, p)
    mem = bank.public(); cands = list(range(len(mem["s"])))
    agent = agent_for(spec["ckpt"], "cpu")
    sidx = A.SETTINGS.index(st)
    p_hat = estimate_slip(mem, N)
    if spec["net"] not in _NETC:
        net = build_belief_net(N); net.load_state_dict(torch.load(spec["net"])); net.eval(); _NETC[spec["net"]] = net
    kern = lambda S: np.stack([kernel_from_successors(successor_table_from_jumps(N, {x: int(b[x]) for x in range(2, N) if b[x] != x}), p_hat) for b in S])
    # belief samples use the same rng streams as Stage 1; they do not depend on the DPT seed
    t0 = time.perf_counter()
    M = learned_marginals(_NETC[spec["net"]], mem, N)
    S_fact = sample_factorized_marginals(M, N, np.random.default_rng([seed, int(p * 100), sidx, 99, 1]), 32)
    ev_l = ImaginedEvaluator(agent, mem, kern(S_fact), 4 * N)
    T_l = imagined_beam(ev_l, cands, (8, 16), lambda x: float(x.mean()), 4)
    t["T-L-fact"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    K_leg = np.stack(posterior_board_samples(mem, N, nj, fp["bayes_tau"], 32, np.random.default_rng([seed, int(p * 100), sidx, 77, 1]))[0])
    ev_g = ImaginedEvaluator(agent, mem, K_leg, 4 * N)
    T_g = imagined_beam(ev_g, cands, (8, 16), lambda x: float(x.mean()), 4)
    t["T-legacy"] = time.perf_counter() - t0
    ev = SubsetEvaluator(agent, mem, cur.P, 4 * N)                 # TRUE returns: evaluation only, after all choices
    out = []
    base = {"dpt_seed": ds, "board": spec["board"], "setting": st, "p": p}
    for B in (8, 16):
        for m in COMPARATORS:
            r = sel[(sel.B == B) & (sel.method == m)].iloc[0]
            out.append({**base, "B": B, "method": m, "J": float(r.J), "size": int(r.chosen.rsplit("_k", 1)[1]),
                        "imag_minus_true": r.imag_minus_true})
        for name, sets, e in (("T-L-fact", T_l, ev_l), ("T-legacy", T_g, ev_g)):
            S = sets[B]; J = ev.value(S)
            out.append({**base, "B": B, "method": name, "J": J, "size": len(S), "imag_minus_true": float(e.samples([S])[0].mean()) - J})
        Jg, Sg, _ = greedy_oracle(ev, cands, B)
        out.append({**base, "B": B, "method": "privileged greedy oracle", "J": Jg, "size": len(Sg), "imag_minus_true": np.nan})
    for r in out:
        r.update({f"sec_{k}": v for k, v in t.items()})
    return spec, out


def name(s):
    return f"d{s['dpt_seed']}_{s['setting']}_{s['p']}_{s['board']}.pkl"


def analyse(R, out, minutes=None):
    from boardmem import c5confirm as A
    R = R.copy(); R["group"] = np.where(R.setting.isin(SHORT), "short", "original")
    R["fail"] = (R.J <= FAIL).astype(float)
    def W(T, col="J"):
        return T.groupby(["board", "method"])[col].mean().unstack()
    def c(T, a, b, col="J"):
        w = W(T, col); m, lo, hi, p = A.boot((w[a] - w[b]).dropna().to_numpy())
        return {"d": m, "ci95": [lo, hi], "p_two": p, "n_boards": int(w[[a, b]].dropna().shape[0])}
    rep = {"label": "Experiment C Stage 2 - CONFIRMATORY (C_BELIEF_STAGE2.md)", "dpt_seeds_present": sorted(R.dpt_seed.unique().tolist())}
    R0 = R[R.dpt_seed == 0]
    complete0 = R0.board.nunique() == N_BOARDS and len(R0) == N_BOARDS * 15 * 2 * 6
    rep["primary_complete"] = bool(complete0)
    h1 = c(R0, "T-L-fact", "point IMAGINE")
    fni = c(R0, "T-L-fact", "point IMAGINE", "fail")
    h1["fail_T-L-fact"] = float(R0[R0.method == "T-L-fact"].fail.mean()); h1["fail_point"] = float(R0[R0.method == "point IMAGINE"].fail.mean())
    h1["fail_diff"] = fni
    h1["H1_superiority"] = bool(h1["ci95"][0] > 0 and h1["p_two"] < 0.05)
    h1["H1_fail_noninferior"] = bool(fni["ci95"][1] <= FAIL_NI_MARGIN)
    h1["CONFIRMED"] = h1["H1_superiority"] and h1["H1_fail_noninferior"]
    rep["H1"] = h1
    fam = {"H2 T-L-fact - T-legacy": c(R0, "T-L-fact", "T-legacy"),
           "H3 T-L-fact - best fixed rule": c(R0, "T-L-fact", "best fixed rule"),
           "H4 T-L-fact - Bayesian IMAGINE": c(R0, "T-L-fact", "Bayesian IMAGINE")}
    adj = A.holm({k: v["p_two"] for k, v in fam.items()})
    for k, v in fam.items():
        v["p_holm"] = adj[k]
        v["tested"] = h1["CONFIRMED"]                          # fixed-sequence gatekeeping: only if H1 confirmed
        v["supported"] = bool(h1["CONFIRMED"] and adj[k] < 0.05 and v["d"] > 0)
    rep["secondary_family"] = fam
    rep["VERDICT"] = ("CONFIRMED" if h1["CONFIRMED"] else "NOT CONFIRMED") if complete0 else "INCOMPLETE (primary data missing)"
    rep["MECHANISM (H2: improvement attributable to the learned belief)"] = fam["H2 T-L-fact - T-legacy"]["supported"]
    # replication on DPT seeds 1 and 2 (Holm over the two)
    rp = {}
    for ds in (1, 2):
        Rd = R[R.dpt_seed == ds]
        if Rd.board.nunique() == N_BOARDS:
            rp[f"DPT seed {ds}"] = c(Rd, "T-L-fact", "point IMAGINE")
    if rp:
        adj = A.holm({k: v["p_two"] for k, v in rp.items()})
        for k in rp:
            rp[k]["p_holm"] = adj[k]; rp[k]["replicates"] = bool(adj[k] < 0.05 and rp[k]["d"] > 0)
    rep["replication"] = rp
    # descriptive
    allseeds = R[R.dpt_seed.isin([d for d in DPT_SEEDS if R[R.dpt_seed == d].board.nunique() == N_BOARDS])]
    desc = {}
    if len(allseeds):
        desc["pooled over complete DPT seeds: T-L-fact - point IMAGINE"] = c(allseeds.groupby(["board", "method"], as_index=False).J.mean(), "T-L-fact", "point IMAGINE")
    w0 = W(R0); gl = w0["T-legacy"].mean()
    desc["gap closure seed0 (T-L-fact vs T-legacy -> oracle)"] = float((w0["T-L-fact"].mean() - gl) / (w0["privileged greedy oracle"].mean() - gl))
    for grp in ("original", "short"):
        desc[f"T-L-fact - point IMAGINE seed0 ({grp})"] = c(R0[R0.group == grp], "T-L-fact", "point IMAGINE")
    for B in (8, 16):
        desc[f"T-L-fact - point IMAGINE seed0 (B={B})"] = c(R0[R0.B == B], "T-L-fact", "point IMAGINE")
    wm = R0.groupby(["board", "method"]).J.median().unstack()
    desc["board-median difference seed0 (median over boards of per-board median J)"] = float((wm["T-L-fact"] - wm["point IMAGINE"]).median())
    desc["share of boards where T-L-fact > point IMAGINE (seed0)"] = float(((w0["T-L-fact"] - w0["point IMAGINE"]) > 0).mean())
    tcols = [c_ for c_ in R.columns if c_.startswith("sec_")]
    desc["mean seconds per instance (both B)"] = {c_[4:]: float(R.drop_duplicates(["dpt_seed", "board", "setting", "p"])[c_].mean()) for c_ in tcols}
    rep["descriptive"] = desc
    if minutes is not None:
        rep["minutes"] = minutes
    agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), size=("size", "mean"),
               imag_minus_true=("imag_minus_true", "mean"))
    summ = R.groupby(["dpt_seed", "method"]).agg(**agg).round(3).reset_index().sort_values(["dpt_seed", "J_mean"], ascending=[True, False])
    by = R.groupby(["dpt_seed", "group", "B", "method"]).agg(**agg).round(3).reset_index()
    byp = R.groupby(["dpt_seed", "p", "method"]).agg(**agg).round(3).reset_index()
    summ.to_csv(out / "summary.csv", index=False); by.to_csv(out / "summary_by_group_B.csv", index=False); byp.to_csv(out / "summary_by_p.csv", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(summ.to_string(index=False)); print(json.dumps(rep, indent=1, default=float))
    return rep


def main():
    from boardmem import c5confirm as A
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    root = _common.ROOT
    assert A.sha256(root / NET) == NET_SHA, "frozen belief network changed"
    cfg = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
    fp = A.frozen_params(cfg, root)
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    mk = lambda seed, b, st, p, d: {"seed": seed, "board": b, "setting": st, "p": p, "dpt_seed": d, "klist": klist, "fp": fp,
                                    "bayes_tau": fp["bayes_tau"], "n_samples": cfg["n_posterior_samples"],
                                    "ckpt": str(root / cfg["checkpoints"][d]), "net": str(root / NET)}
    if args.smoke:   # one already-used Stage-1 board (not a Stage-2 board); prints timing only
        for d in (0, 1):
            t0 = time.time(); _, rows = job(mk(4_300_000, 0, "S1-REC", 0.1, d))
            print(f"[smoke] dpt {d}: {time.time() - t0:.1f}s", {k: round(v, 1) for k, v in rows[0].items() if k.startswith("sec_")})
            print(pd.DataFrame(rows)[["B", "method", "J", "size"]].to_string(index=False))
        return
    used = cfg["used_seed_ranges"] + [[2_000_000, 2_001_199], [2_050_000, 2_051_199], [2_900_000, 2_900_199], [2_950_000, 2_950_199],
                                      [3_000_000, 3_000_059], [3_050_000, 3_050_059],
                                      [4_000_000, 4_019_999], [4_050_000, 4_069_999], [4_100_000, 4_100_099], [4_150_000, 4_150_099],
                                      [4_200_000, 4_200_099], [4_250_000, 4_250_099], [4_300_000, 4_300_059], [4_350_000, 4_350_059]]
    for a, b in used:
        for c_, d_ in ((OFFSET, OFFSET + N_BOARDS - 1), (OFFSET + 50_000, OFFSET + 50_000 + N_BOARDS - 1)):
            assert d_ < a or b < c_, "seed overlap"
    out = root / "results" / "c_belief_stage2"; (out / "shards").mkdir(parents=True, exist_ok=True)
    specs = [mk(OFFSET + b, b, st, p, d) for d in DPT_SEEDS for b in range(N_BOARDS) for st, p in product(A.SETTINGS, cfg["slip_p"])]
    t0 = time.time()
    if not args.analyse_only:
        todo = [s for s in specs if not (out / "shards" / name(s)).exists()]   # order kept: DPT seed 0 first
        print(f"[S2] {len(specs) - len(todo)} done; running {len(todo)}", flush=True)
        done = 0
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for s, rows in pool.imap(job, todo, chunksize=1):
                tmp = out / "shards" / (name(s) + ".tmp"); pd.to_pickle(rows, tmp); os.replace(tmp, out / "shards" / name(s)); done += 1
                if done % 100 == 0:
                    print(f"[S2] {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if s["dpt_seed"] == 0 and s["board"] == N_BOARDS - 1 and s is specs[N_BOARDS * 15 - 1]:
                    print("[S2] DPT seed 0 (primary) complete", flush=True)
    have = [s for s in specs if (out / "shards" / name(s)).exists()]
    R = pd.DataFrame([r for s in have for r in pd.read_pickle(out / "shards" / name(s))])
    R.to_csv(out / "rows.csv.gz", index=False)
    analyse(R, out, round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    main()
