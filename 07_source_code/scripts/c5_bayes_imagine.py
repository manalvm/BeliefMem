"""C5-B1 PRE-REGISTERED VALIDATION (not test evidence): change-aware Bayesian IMAGINE with risk-aware selection.
MODEL-BASED SELECTION (not learned memory management). Frozen DPT (stationary seed 0). C1-C5 results untouched.

Fresh boards: val-select 900000+ (40 boards), val-gate 1000000+ (80 boards); settings S1, S1-NS, S1-REC,
S1-NS-short, S1-REC-short; p in {0, 0.1, 0.2}; B in {8, 16}; |H| = 32.
Phase 1 (val-select): all rule x k candidates -> tuned k per rule, default (best fixed) rule per B, and the selection
hyper-parameters: point IMAGINE (delta), Bayesian mean (tau, delta), Bayesian LCB (tau, beta, delta).
Phase 2 (val-gate, evaluated once): candidates = 4 rules at k = B and at their tuned k.
Pre-registered criteria on val-gate (pooled over settings and B, board-bootstrap 95% CI):
  R1 point IMAGINE - best fixed rule > 0 ; R2 Bayes-mean - point IMAGINE > 0 ; R3 LCB - Bayes-mean > 0 (beta* = 0 -> no)
  GO: LCB - best fixed rule CI > 0 AND LCB - point IMAGINE >= 0 (point estimate).
Usage: python scripts/c5_bayes_imagine.py --workers 4
"""
import argparse
import json
import multiprocessing as mp
import time
import _common  # noqa: F401
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ["fifo", "dedup_latest", "jump_priority", "removal_effect"]
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
SHORT = {"S1-NS-short", "S1-REC-short"}
P_LEVELS = [0.0, 0.1, 0.2]
OFFSET = {"vsel": 900_000, "vgate": 1_000_000, "test": 1_100_000}  # test: final run only
N_BOARDS = {"vsel": 40, "vgate": 80, "test": 100}
TAUS = [float("inf"), 32.0, 16.0, 8.0]
BETAS = [0.0, 0.25, 0.5, 1.0, 2.0]
DELTAS_FB = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 1e9]
N_SAMPLES, N, H = 32, 30, 32
FAIL = -60.0
CKPT = _common.ROOT / "checkpoints" / "dpt_stationary_N30_seed0.pt"


def build(split, board, setting, p):
    from smart_dice import generate_layout_family
    from boardmem.c4 import SETTING_CODE, phases
    from boardmem.env import GOAL_REACHING_REWARDS, Regime, generate_history
    from boardmem.pilot import COUNTS
    seed = OFFSET[split] + board
    s, l = COUNTS[N]
    fam = generate_layout_family(N, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    A, Bl = Regime(fam[0], p), Regime(fam[1], p)
    regs = {"S1": [A], "S1-NS": [A, Bl], "S1-REC": [A, Bl, A], "S1-NS-short": [A, Bl], "S1-REC-short": [A, Bl, A]}[setting]
    bank = generate_history(regs, phases(H, setting), np.random.default_rng([seed, H, int(p * 100), SETTING_CODE[setting]]))
    return seed, bank, regs[-1], s + l


def job(spec):
    import torch
    torch.set_num_threads(1)
    from boardmem.bayes_imagine import estimate_slip, imagined_stats, posterior_board_samples, weighted_posterior
    from boardmem.agents import BayesPlanner
    from boardmem.c3 import agent_for
    from boardmem.env import kernel_from_successors
    from boardmem.heuristics import HEURISTICS
    from boardmem.oracle import SubsetEvaluator
    from boardmem.planning import evaluate_policy
    from boardmem.structure import estimated_successors
    split, b, st, p, klist = spec["split"], spec["board"], spec["setting"], spec["p"], spec["klist"]
    seed, bank, cur, n_jumps = build(split, b, st, p)
    mem = bank.public(); m = len(mem["s"]); cands = list(range(m))
    agent = agent_for(str(CKPT), "cpu")
    ev = SubsetEvaluator(agent, mem, cur.P, 4 * N)
    orders = {r: list(HEURISTICS[r](mem, cands, m, n=N, p=p, agent=agent)) for r in RULES}
    rng = np.random.default_rng([seed, int(p * 100), SETTINGS.index(st), 77])
    kernels = {tau: posterior_board_samples(mem, N, n_jumps, tau, N_SAMPLES, rng)[0] for tau in TAUS}
    P_point = kernel_from_successors(estimated_successors(mem, N), 0.1)
    # reconstruction errors (ANALYSIS ONLY - uses the true board after selection is fixed)
    true = {x: x for x in range(2, N)}; true.update({**cur.board.ladders, **cur.board.snakes})
    F_hat = estimated_successors(mem, N)
    s_, a_, s2_, t_ = (np.asarray(mem[k]) for k in ("s", "a", "s2", "t"))
    x_obs = sorted({int(x) for x in (s_ + a_) if 2 <= x <= N - 1})
    est_point = {x: int(F_hat[x - 1, 1]) for x in range(2, N)}   # landing on x from x-1 with die 1
    p_hat = estimate_slip(mem, N)
    bp = BayesPlanner(N, n_jumps, p_hat)
    inst = {"split": split, "board": b, "setting": st, "p": p, "p_hat": p_hat,
            "recon_err_point": sum(est_point[x] != true[x] for x in x_obs), "n_obs_squares": len(x_obs),
            "true_stale_frac": float(np.mean(bank.regime != bank.regime.max())) if st != "S1" else 0.0}
    for tau in TAUS:
        age = (t_.max() - t_).astype(float)
        w = np.ones_like(age) if not np.isfinite(tau) else np.exp(-age / tau)
        post = weighted_posterior(bp, s_.astype(np.int64), a_.astype(np.int64), s2_.astype(np.int64), w)
        inst[f"recon_err_bayes_tau{tau:g}"] = sum(int(np.argmax(post[x])) != true[x] for x in x_obs)
    rows = []
    for B in (8, 16):
        keys = sorted({(r, k) for r in RULES for k in klist[B][r]})
        sets = [tuple(sorted(orders[r][:k])) for r, k in keys]
        Js = ev.values(sets)
        pols = agent.policies(mem, [list(x) for x in sets])
        point = [evaluate_policy(P_point, pi, 4 * N)[0] for pi in pols]
        stats = {tau: imagined_stats(kernels[tau], pols, 4 * N) for tau in TAUS}
        for i, (r, k) in enumerate(keys):
            row = {**inst, "B": B, "rule": r, "k": k, "J": Js[i], "imag_point": point[i]}
            for tau in TAUS:
                row[f"bmean_tau{tau:g}"], row[f"bstd_tau{tau:g}"] = stats[tau][0][i], stats[tau][1][i]
            rows.append(row)
    return spec, rows


def run_phase(split, klist, out: Path, workers: int):
    sh = out / "shards"; sh.mkdir(parents=True, exist_ok=True)
    specs = [{"split": split, "board": b, "setting": st, "p": p, "klist": klist}
             for b in range(N_BOARDS[split]) for st, p in product(SETTINGS, P_LEVELS)]
    name = lambda s: f"{s['split']}_{s['setting']}_{s['p']}_{s['board']}.pkl"
    todo = [s for s in specs if not (sh / name(s)).exists()]
    print(f"[b1] {split}: {len(specs) - len(todo)} done, running {len(todo)}", flush=True)
    t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for s, rows in pool.imap_unordered(job, todo, chunksize=1):
            tmp = sh / (name(s) + ".tmp"); pd.to_pickle(rows, tmp); tmp.replace(sh / name(s)); done += 1
            if done % 100 == 0:
                print(f"[b1] {split}: {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame([r for s in specs for r in pd.read_pickle(sh / name(s))])


def choose(g, score, default_idx, delta):
    """g: candidate rows of one (board, setting, p, B); returns the chosen row index."""
    i = g[score].idxmax()
    return i if g.at[i, score] - g.at[default_idx, score] > delta else default_idx


def evaluate(D, default, cand_mask, methods):
    """methods: name -> (score column or callable, delta). Returns one row per instance x method."""
    out = []
    for key, g in D[cand_mask].groupby(["board", "setting", "p", "B"]):
        B = key[3]
        di = g[(g.rule == default[B][0]) & (g.k == default[B][1])].index[0]
        best = g.J.idxmax()
        base = dict(zip(["board", "setting", "p", "B"], key))
        out.append({**base, "method": "best fixed rule", "J": g.at[di, "J"], "imag_err": np.nan})
        out.append({**base, "method": "best candidate (privileged)", "J": g.at[best, "J"], "imag_err": np.nan})
        for name, (col, delta, err_col) in methods.items():
            gg = g.assign(_s=col(g)) if callable(col) else g.assign(_s=g[col])
            i = choose(gg, "_s", di, delta)
            out.append({**base, "method": name, "J": g.at[i, "J"], "chosen": f"{g.at[i, 'rule']}_k{g.at[i, 'k']}",
                        "imag_err": (g.at[i, err_col] - g.at[i, "J"]) if err_col else np.nan,
                        "fallback": int(i == di)})
    return pd.DataFrame(out)


def main():
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_bayes_imagine"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "PROTOCOL.txt").write_text(__doc__)
    t0 = time.time()
    # ---------------- phase 1: val-select (all k)
    klist_all = {B: {r: list(range(1, B + 1)) for r in RULES} for B in (8, 16)}
    S = run_phase("vsel", klist_all, out, args.workers)
    tuned_k = {B: {r: int(S[(S.B == B) & (S.rule == r)].groupby("k").J.mean().idxmax()) for r in RULES} for B in (8, 16)}
    default = {}
    for B in (8, 16):
        mk = S[S.B == B].groupby(["rule", "k"]).J.mean()
        default[B] = mk.idxmax()
    cmask_S = pd.Series(False, index=S.index)
    for B in (8, 16):
        for r in RULES:
            cmask_S |= (S.B == B) & (S.rule == r) & S.k.isin({B, tuned_k[B][r]})
    # tune selection hyper-parameters on val-select only
    tun = {}
    def score_of(meth, tau=None, beta=0.0):
        if meth == "point":
            return "imag_point", "imag_point"
        return (lambda g, t=tau, b=beta: g[f"bmean_tau{t:g}"] - b * g[f"bstd_tau{t:g}"]), f"bmean_tau{tau:g}"
    grid = {"point IMAGINE": [("point", None, 0.0, d) for d in DELTAS_FB],
            "Bayes-mean IMAGINE": [("bayes", t, 0.0, d) for t in TAUS for d in DELTAS_FB],
            "Bayes-LCB IMAGINE": [("bayes", t, b, d) for t in TAUS for b in BETAS for d in DELTAS_FB]}
    # precompute candidate arrays per val-select instance (fast exhaustive tuning)
    groups = []
    Sc = S[cmask_S]
    for key, g in Sc.groupby(["board", "setting", "p", "B"]):
        B = key[3]
        di = int(np.flatnonzero(((g.rule == default[B][0]) & (g.k == default[B][1])).to_numpy())[0])
        arr = {"J": g.J.to_numpy(), "di": di, "imag_point": g.imag_point.to_numpy()}
        for t in TAUS:
            arr[f"m{t:g}"], arr[f"s{t:g}"] = g[f"bmean_tau{t:g}"].to_numpy(), g[f"bstd_tau{t:g}"].to_numpy()
        groups.append(arr)

    def mean_J(meth, tau, beta, d):
        tot = 0.0
        for a in groups:
            sc = a["imag_point"] if meth == "point" else a[f"m{tau:g}"] - beta * a[f"s{tau:g}"]
            i = int(np.argmax(sc))
            tot += a["J"][i] if sc[i] - sc[a["di"]] > d else a["J"][a["di"]]
        return tot / len(groups)

    for name, cfgs in grid.items():
        best = None
        for meth, tau, beta, d in cfgs:
            v = mean_J(meth, tau, beta, d)
            key = (round(v, 9), -d, -beta, -(tau if tau and np.isfinite(tau) else 1e9))
            if best is None or key > best[0]:
                best = (key, (meth, tau, beta, d), v)
        tun[name] = {"method": best[1][0], "tau": best[1][1], "beta": best[1][2], "delta": best[1][3], "val_select_mean_J": best[2]}
    (out / "tuning_val_select.json").write_text(json.dumps({"tuned_k": tuned_k, "default_rule": {B: list(v) for B, v in default.items()},
                                                             "selection": tun}, indent=2, default=str))
    print("[b1] tuning:", json.dumps(tun, default=str), f"({time.time() - t0:.0f}s)", flush=True)
    # ---------------- phase 2: val-gate (evaluated once)
    klist_gate = {B: {r: sorted({B, tuned_k[B][r]}) for r in RULES} for B in (8, 16)}
    G = run_phase("vgate", klist_gate, out, args.workers)
    methods = {name: (*score_of(c["method"], c["tau"], c["beta"])[:1], c["delta"], score_of(c["method"], c["tau"], c["beta"])[1])
               for name, c in tun.items()}
    methods["point IMAGINE (no fallback)"] = ("imag_point", 0.0, "imag_point")
    E = evaluate(G, default, pd.Series(True, index=G.index), methods)
    E["group"] = np.where(E.setting.isin(SHORT), "short", "original")
    E.to_csv(out / "gate_eval_rows.csv", index=False)
    summ = (E.groupby(["group", "B", "method"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                                     fail_rate=("J", lambda v: float((v <= FAIL).mean())),
                                                     fallback_rate=("fallback", "mean"), n=("J", "size")).round(3).reset_index())
    pooled = (E.groupby(["method"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                        fail_rate=("J", lambda v: float((v <= FAIL).mean())), fallback_rate=("fallback", "mean"))
              .round(3).reset_index().sort_values("J_mean", ascending=False))
    def contrast(a, b, sub):
        W = sub.groupby(["board", "method"]).J.mean().unstack()
        m_, lo, hi = paired_bootstrap_mean_ci((W[a] - W[b]).to_numpy())
        return {"dJ": round(m_, 3), "ci": [round(lo, 3), round(hi, 3)]}
    pairs = {"R1 point IMAGINE - best fixed rule": ("point IMAGINE", "best fixed rule"),
             "R2 Bayes-mean - point IMAGINE": ("Bayes-mean IMAGINE", "point IMAGINE"),
             "R3 Bayes-LCB - Bayes-mean": ("Bayes-LCB IMAGINE", "Bayes-mean IMAGINE"),
             "GO-a Bayes-LCB - best fixed rule": ("Bayes-LCB IMAGINE", "best fixed rule"),
             "GO-b Bayes-LCB - point IMAGINE": ("Bayes-LCB IMAGINE", "point IMAGINE"),
             "Bayes-mean - best fixed rule": ("Bayes-mean IMAGINE", "best fixed rule")}
    con = {"pooled": {k: contrast(a, b, E) for k, (a, b) in pairs.items()}}
    for grp in ("original", "short"):
        for B in (8, 16):
            con[f"{grp}_B{B}"] = {k: contrast(a, b, E[(E.group == grp) & (E.B == B)]) for k, (a, b) in pairs.items()}
    c = con["pooled"]
    verdict = {"R1_replicates": c["R1 point IMAGINE - best fixed rule"]["ci"][0] > 0,
               "R2_bayes_improves_over_point": c["R2 Bayes-mean - point IMAGINE"]["ci"][0] > 0,
               "R3_risk_adds_benefit": (tun["Bayes-LCB IMAGINE"]["beta"] > 0) and c["R3 Bayes-LCB - Bayes-mean"]["ci"][0] > 0,
               "GO": c["GO-a Bayes-LCB - best fixed rule"]["ci"][0] > 0 and c["GO-b Bayes-LCB - point IMAGINE"]["dJ"] >= 0}
    # failure / reconstruction analysis (true board used only here, after all selections are fixed)
    inst = G.drop_duplicates(["board", "setting", "p"])[["board", "setting", "p", "p_hat", "recon_err_point", "n_obs_squares",
                                                          "true_stale_frac"] + [f"recon_err_bayes_tau{t:g}" for t in TAUS]]
    F = E.merge(inst, on=["board", "setting", "p"])
    F["fail"] = F.J <= FAIL
    tau_star = tun["Bayes-LCB IMAGINE"]["tau"]
    fail_an = (F[F.method.isin(["best fixed rule", "point IMAGINE", "Bayes-mean IMAGINE", "Bayes-LCB IMAGINE"])]
               .groupby(["method", "fail"]).agg(n=("J", "size"), recon_err_point=("recon_err_point", "mean"),
                                                recon_err_bayes_tau_star=(f"recon_err_bayes_tau{tau_star:g}", "mean"),
                                                imag_minus_true=("imag_err", "mean"), short_share=("group", lambda g: float((g == "short").mean())),
                                                p_zero_share=("p", lambda v: float((v == 0).mean()))).round(3).reset_index())
    recon = inst.assign(group=np.where(inst.setting.isin(SHORT), "short", "original")).groupby("group")[
        ["recon_err_point"] + [f"recon_err_bayes_tau{t:g}" for t in TAUS] + ["n_obs_squares", "p_hat"]].mean().round(3)
    report = {"label": "PRE-REGISTERED VALIDATION (val-gate), not test evidence; model-based selection, not learned memory management",
              "tuning": tun, "default_rule": {B: list(v) for B, v in default.items()}, "tuned_k": tuned_k,
              "contrasts": con, "verdict": verdict, "seconds": round(time.time() - t0)}
    summ.to_csv(out / "gate_summary_by_group.csv", index=False); pooled.to_csv(out / "gate_summary_pooled.csv", index=False)
    fail_an.to_csv(out / "gate_failure_analysis.csv", index=False); recon.to_csv(out / "gate_reconstruction_error.csv")
    (out / "gate_report.json").write_text(json.dumps(report, indent=2, default=str))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(pooled.to_string(index=False)); print(summ.to_string(index=False)); print(fail_an.to_string(index=False)); print(recon)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
