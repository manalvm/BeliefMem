"""Experiment A — C5-B1 confirmatory study 2 (see PREREGISTRATION.md). MODEL-BASED CONTEXT SELECTION, not learned
memory management. Everything here is frozen: no function in this module tunes anything on study boards.

run_study(cfg, out, dpt_seeds, workers)  -> per-candidate rows (resumable, one shard per job)
analyse(cfg, rows, out)                   -> pre-registered primary / secondary / exploratory results + figures
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
SHORT = {"S1-NS-short", "S1-REC-short"}
RULES = ["fifo", "dedup_latest", "jump_priority", "removal_effect"]
N, H, FAIL = 30, 32, -60.0


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- integrity
def check_seed_ranges(cfg: dict) -> list[tuple[int, int]]:
    """Study / quick board seeds (and their +50000 layout seeds) must not intersect any earlier range."""
    def span(lo, n):
        return [(lo, lo + n - 1), (lo + 50_000, lo + 50_000 + n - 1)]
    mine = span(cfg["study_seed_offset"], cfg["n_boards_full"]) + span(cfg["quick_seed_offset"], cfg["n_boards_quick"])
    for a, b in mine:
        for c, d in cfg["used_seed_ranges"]:
            if not (b < c or d < a):
                raise AssertionError(f"seed range {a}-{b} overlaps earlier range {c}-{d}")
    (a, b), (c, d) = span(cfg["study_seed_offset"], cfg["n_boards_full"])[0], span(cfg["quick_seed_offset"], cfg["n_boards_quick"])[0]
    assert b < c or d < a
    return mine


def frozen_params(cfg: dict, root: Path) -> dict:
    T = json.loads((root / cfg["frozen_tuning"]).read_text())
    tuned_k = {int(B): {r: int(k) for r, k in v.items()} for B, v in T["tuned_k"].items()}
    default = {int(B): (v[0], int(v[1])) for B, v in T["default_rule"].items()}
    sel = T["selection"]
    out = {"tuned_k": tuned_k, "default": default,
           "point_delta": float(sel["point IMAGINE"]["delta"]),
           "bayes_tau": float(sel["Bayes-LCB IMAGINE"]["tau"]), "bayes_beta": float(sel["Bayes-LCB IMAGINE"]["beta"]),
           "bayes_delta": float(sel["Bayes-LCB IMAGINE"]["delta"])}
    # the pre-registered values (PREREGISTRATION.md); a mismatch means the frozen file was altered
    assert out["default"] == {8: ("jump_priority", 8), 16: ("jump_priority", 8)}, out["default"]
    assert out["tuned_k"] == {8: dict(fifo=8, dedup_latest=8, jump_priority=8, removal_effect=8),
                              16: dict(fifo=14, dedup_latest=12, jump_priority=8, removal_effect=10)}, out["tuned_k"]
    assert (out["point_delta"], out["bayes_tau"], out["bayes_beta"], out["bayes_delta"]) == (2.0, 16.0, 0.0, 0.0)
    return out


# ----------------------------------------------------------------------------- one job
def build_instance(seed: int, setting: str, p: float):
    from smart_dice import generate_layout_family

    from .c4 import SETTING_CODE, phases
    from .env import GOAL_REACHING_REWARDS, Regime, generate_history
    from .pilot import COUNTS
    s, l = COUNTS[N]
    fam = generate_layout_family(N, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    A, Bl = Regime(fam[0], p), Regime(fam[1], p)
    regs = {"S1": [A], "S1-NS": [A, Bl], "S1-REC": [A, Bl, A], "S1-NS-short": [A, Bl], "S1-REC-short": [A, Bl, A]}[setting]
    bank = generate_history(regs, phases(H, setting), np.random.default_rng([seed, H, int(p * 100), SETTING_CODE[setting]]))
    return bank, regs[-1], s + l


def job(spec: dict) -> tuple[dict, list[dict]]:
    """One (board, setting, p, DPT seed): every candidate set's TRUE return (+ success probability) and its imagined
    scores. Selection itself happens in `select` from these frozen columns."""
    import torch
    torch.set_num_threads(1)
    from .bayes_imagine import estimate_slip, imagined_stats, posterior_board_samples, weighted_posterior
    from .agents import BayesPlanner
    from .c3 import agent_for
    from .env import kernel_from_successors
    from .heuristics import HEURISTICS
    from .oracle import SubsetEvaluator
    from .planning import evaluate_policy
    from .structure import estimated_successors
    seed, st, p, dseed = spec["seed"], spec["setting"], spec["p"], spec["dpt_seed"]
    bank, cur, n_jumps = build_instance(seed, st, p)
    mem = bank.public(); m = len(mem["s"]); cands = list(range(m))
    agent = agent_for(spec["ckpt"], "cpu")
    ev = SubsetEvaluator(agent, mem, cur.P, 4 * N)
    orders = {r: list(HEURISTICS[r](mem, cands, m, n=N, p=p, agent=agent)) for r in RULES}
    sidx = SETTINGS.index(st)
    tau = spec["bayes_tau"]
    kern = {"bayes": posterior_board_samples(mem, N, n_jumps, tau, spec["n_samples"], np.random.default_rng([seed, int(p * 100), sidx, 77, 1]))[0],
            "bayes_tauinf": posterior_board_samples(mem, N, n_jumps, float("inf"), spec["n_samples"], np.random.default_rng([seed, int(p * 100), sidx, 77, 2]))[0]}
    # privileged ablation (EXPLORATORY): same posterior but with the TRUE slip level instead of the estimate
    bp_true = BayesPlanner(N, n_jumps, p)
    s_, a_, s2_, t_ = (np.asarray(mem[k]).astype(np.int64) for k in ("s", "a", "s2", "t"))
    w = np.exp(-(t_.max() - t_) / tau)
    post = weighted_posterior(bp_true, s_, a_, s2_, w)
    rng = np.random.default_rng([seed, int(p * 100), sidx, 77, 3])
    from .env import successor_table_from_jumps
    kt = []
    for _ in range(spec["n_samples"]):
        jumps = {x: y for x in range(2, N) if (y := int(rng.choice(N + 1, p=post[x] / post[x].sum()))) != x}
        kt.append(kernel_from_successors(successor_table_from_jumps(N, jumps), p))
    kern["bayes_truep_PRIV"] = kt
    P_point = kernel_from_successors(estimated_successors(mem, N), 0.1)
    # reconstruction error on observed squares (ANALYSIS ONLY: uses the true board after all scores are fixed)
    true = {x: x for x in range(2, N)}; true.update({**cur.board.ladders, **cur.board.snakes})
    F_hat = estimated_successors(mem, N)
    x_obs = sorted({int(x) for x in (s_ + a_) if 2 <= x <= N - 1})
    bp = BayesPlanner(N, n_jumps, estimate_slip(mem, N))
    post_b = weighted_posterior(bp, s_, a_, s2_, w)
    inst = {"seed": seed, "board": spec["board"], "setting": st, "p": p, "dpt_seed": dseed, "p_hat": estimate_slip(mem, N),
            "n_obs_squares": len(x_obs), "recon_err_point": sum(int(F_hat[x - 1, 1]) != true[x] for x in x_obs),
            "recon_err_bayes": sum(int(np.argmax(post_b[x])) != true[x] for x in x_obs),
            "stale_frac": float(np.mean(bank.regime != bank.regime.max())) if st != "S1" else 0.0}
    rows = []
    for B in (8, 16):
        keys = sorted({(r, k) for r in RULES for k in spec["klist"][B][r]})
        sets = [tuple(sorted(orders[r][:k])) for r, k in keys]
        pols = agent.policies(mem, [list(x) for x in sets])
        true_eval = [evaluate_policy(cur.P, pi, 4 * N) for pi in pols]
        point = [evaluate_policy(P_point, pi, 4 * N)[0] for pi in pols]
        st_ = {k: imagined_stats(v, pols, 4 * N) for k, v in kern.items()}
        for i, (r, k) in enumerate(keys):
            row = {**inst, "B": B, "rule": r, "k": k, "J": true_eval[i][0], "success": true_eval[i][1], "imag_point": point[i]}
            for kk, (mu, sd) in st_.items():
                row[f"{kk}_mean"], row[f"{kk}_std"] = mu[i], sd[i]
            rows.append(row)
    return spec, rows


def _job_name(s):
    return f"d{s['dpt_seed']}_{s['setting']}_{s['p']}_{s['board']}.pkl"


def run_study(cfg: dict, root: Path, out: Path, mode: str, dpt_seeds, workers: int, log=print) -> pd.DataFrame:
    fp = frozen_params(cfg, root)
    nb = cfg["n_boards_full"] if mode == "full" else cfg["n_boards_quick"]
    off = cfg["study_seed_offset"] if mode == "full" else cfg["quick_seed_offset"]
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in RULES} for B in (8, 16)}
    sh = out / "shards"; sh.mkdir(parents=True, exist_ok=True)
    allspecs = []
    for d in dpt_seeds:  # seed 0 first: the primary analysis is complete earliest
        allspecs += [{"seed": off + b, "board": b, "setting": st, "p": p, "dpt_seed": d, "klist": klist,
                      "ckpt": str(root / cfg["checkpoints"][d]), "bayes_tau": fp["bayes_tau"], "n_samples": cfg["n_posterior_samples"]}
                     for b in range(nb) for st, p in product(SETTINGS, cfg["slip_p"])]
    todo = [s for s in allspecs if not (sh / _job_name(s)).exists()]
    log(f"[A] {len(allspecs) - len(todo)} of {len(allspecs)} jobs already done; running {len(todo)} with {workers} workers")
    t0 = time.time(); done = 0
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for s, rows in pool.imap_unordered(job, todo, chunksize=1):
                tmp = sh / (_job_name(s) + ".tmp"); pd.to_pickle(rows, tmp); os.replace(tmp, sh / _job_name(s)); done += 1
                if done % 250 == 0 or done == len(todo):
                    el = time.time() - t0
                    log(f"[A] {done}/{len(todo)} jobs, {el / 60:.1f} min, ETA {el / done * (len(todo) - done) / 60:.1f} min")
    return pd.concat([pd.DataFrame(pd.read_pickle(sh / _job_name(s))) for s in allspecs], ignore_index=True)


# ----------------------------------------------------------------------------- selection (frozen)
def select(rows: pd.DataFrame, fp: dict) -> pd.DataFrame:
    """One row per (dpt_seed, board, setting, p, B, method) with the TRUE return of the chosen candidate."""
    def pick(g, score, delta, di):
        i = int(np.argmax(score))
        return i if score[i] - score[di] > delta else di
    out = []
    for key, g in rows.groupby(["dpt_seed", "board", "setting", "p", "B"], sort=False):
        B = key[4]
        g = g.reset_index(drop=True)
        di = int(np.flatnonzero(((g.rule == fp["default"][B][0]) & (g.k == fp["default"][B][1])).to_numpy())[0])
        J, succ = g.J.to_numpy(), g.success.to_numpy()
        meths = {"best fixed rule": di,
                 "point IMAGINE": pick(g, g.imag_point.to_numpy(), fp["point_delta"], di),
                 "Bayesian IMAGINE": pick(g, g.bayes_mean.to_numpy() - fp["bayes_beta"] * g.bayes_std.to_numpy(), fp["bayes_delta"], di),
                 "EXPL point IMAGINE no fallback": pick(g, g.imag_point.to_numpy(), 0.0, di),
                 "EXPL Bayesian tau=inf": pick(g, g.bayes_tauinf_mean.to_numpy(), fp["bayes_delta"], di),
                 "EXPL Bayesian true slip (privileged)": pick(g, g.bayes_truep_PRIV_mean.to_numpy(), fp["bayes_delta"], di),
                 "privileged best candidate": int(np.argmax(J))}
        imag = {"point IMAGINE": g.imag_point.to_numpy(), "Bayesian IMAGINE": g.bayes_mean.to_numpy()}
        base = dict(zip(["dpt_seed", "board", "setting", "p", "B"], key))
        for mname, i in meths.items():
            out.append({**base, "method": mname, "J": J[i], "success": succ[i], "chosen": f"{g.rule[i]}_k{g.k[i]}",
                        "fallback": int(i == di), "imag_minus_true": (imag[mname][i] - J[i]) if mname in imag else np.nan,
                        "recon_err_point": g.recon_err_point[0], "recon_err_bayes": g.recon_err_bayes[0],
                        "p_hat": g.p_hat[0], "stale_frac": g.stale_frac[0]})
    S = pd.DataFrame(out)
    S["group"] = np.where(S.setting.isin(SHORT), "short", "original")
    return S


# ----------------------------------------------------------------------------- statistics
def boot(d, n=10_000, seed=2026, level=0.95):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    a = (1 - level) / 2
    p_two = float(min(1.0, 2 * min(((means <= 0).sum() + 1) / (n + 1), ((means >= 0).sum() + 1) / (n + 1))))  # never exactly 0
    return float(d.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a)), p_two


def board_diff(S, a, b, mask=None, stat="mean"):
    T = S if mask is None else S[mask]
    W = T.groupby(["board", "method"]).J.mean().unstack()
    return (W[a] - W[b]).dropna().to_numpy()


def holm(p: dict) -> dict:
    items = sorted(p.items(), key=lambda kv: kv[1]); m = len(items); run = 0.0; out = {}
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v)); out[k] = run
    return out


def decide(d, lo95, hi95, lo90, hi90, sesoi):
    if lo95 > 0 and d >= sesoi:
        return "meaningful improvement"
    if lo95 > 0:
        return "statistically real but practically negligible"
    if lo90 > -sesoi and hi90 < sesoi:
        return "evidence against a meaningful improvement"
    if hi95 < 0:
        return "evidence of harm"
    return "inconclusive (no claim)"


def analyse(cfg: dict, root: Path, rows: pd.DataFrame, out: Path, log=print) -> dict:
    from scipy import stats as sps
    fp = frozen_params(cfg, root)
    S = select(rows, fp)
    S.to_csv(out / "selected_returns.csv.gz", index=False)
    sesoi = cfg["sesoi"]
    A, P, R = "Bayesian IMAGINE", "point IMAGINE", "best fixed rule"
    s0 = S[S.dpt_seed == 0]
    rep = {"label": "Experiment A — pre-registered confirmatory study 2 (model-based context selection, NOT a learned memory manager)",
           "n_boards": int(s0.board.nunique()), "dpt_seeds": sorted(S.dpt_seed.unique().tolist())}
    # ---- primary H1
    d1 = board_diff(s0, A, P)
    m, lo, hi, p = boot(d1)
    _, lo90, hi90, _ = boot(d1, level=0.90)
    t = sps.ttest_1samp(d1, 0.0)
    rep["H1_primary"] = {"estimate": m, "ci95": [lo, hi], "ci90": [lo90, hi90], "bootstrap_p_two_sided": p,
                         "paired_t": float(t.statistic), "paired_t_p": float(t.pvalue), "board_sd": float(d1.std(ddof=1)),
                         "decision": decide(m, lo, hi, lo90, hi90, sesoi)}
    # ---- secondary family (Holm)
    sec, pv = {}, {}
    def add(name, d):
        mm, l, h, pp = boot(d); sec[name] = {"estimate": mm, "ci95": [l, h], "p_boot": pp}; pv[name] = pp
    add("H2 Bayes - best fixed rule", board_diff(s0, A, R))
    add("H3 point - best fixed rule", board_diff(s0, P, R))
    Wf = s0.assign(f=(s0.J <= FAIL).astype(float)).groupby(["board", "method"]).f.mean().unstack()
    add("H4 failure-rate difference (Bayes - point)", (Wf[A] - Wf[P]).to_numpy())
    # H5: difference of medians of instance-level J, bootstrap over boards
    boards = s0.board.unique(); rng = np.random.default_rng(2026)
    JA = {b: g.J.to_numpy() for b, g in s0[s0.method == A].groupby("board")}
    JP = {b: g.J.to_numpy() for b, g in s0[s0.method == P].groupby("board")}
    md = np.median(np.concatenate(list(JA.values()))) - np.median(np.concatenate(list(JP.values())))
    bs = []
    for _ in range(2000):
        bb = rng.choice(boards, size=len(boards))
        bs.append(np.median(np.concatenate([JA[x] for x in bb])) - np.median(np.concatenate([JP[x] for x in bb])))
    bs = np.array(bs)
    sec["H5 median difference (Bayes - point)"] = {"estimate": float(md), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                                  "p_boot": float(min(1, 2 * min(((bs <= 0).sum() + 1) / (len(bs) + 1), ((bs >= 0).sum() + 1) / (len(bs) + 1))))}
    pv["H5 median difference (Bayes - point)"] = sec["H5 median difference (Bayes - point)"]["p_boot"]
    for ds, tag in ((1, "H6a"), (2, "H6b")):
        if ds in rep["dpt_seeds"]:
            add(f"{tag} H1 on DPT seed {ds}", board_diff(S[S.dpt_seed == ds], A, P))
    add("H7 H1 in short-history settings", board_diff(s0, A, P, s0.group == "short"))
    for k, v in holm(pv).items():
        sec[k]["p_holm"] = v
    rep["secondary"] = sec
    # ---- pre-specified meta-analysis: Study-1 test + Study-2 (seed 0), fixed effect
    st1 = pd.read_csv(root / cfg["study1_board_diffs"]).bayes_minus_point.to_numpy()
    w1, w2 = len(st1) / st1.var(ddof=1), len(d1) / d1.var(ddof=1)
    mm = (w1 * st1.mean() + w2 * d1.mean()) / (w1 + w2); se = 1 / np.sqrt(w1 + w2)
    rep["meta_study1_test_plus_study2"] = {"estimate": float(mm), "ci95": [float(mm - 1.96 * se), float(mm + 1.96 * se)],
                                           "study1": {"n": int(len(st1)), "estimate": float(st1.mean())},
                                           "study2": {"n": int(len(d1)), "estimate": float(d1.mean())}}
    # ---- descriptive tables (all seeds), exploratory contrasts
    agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("J", lambda v: float((v <= FAIL).mean())),
               fallback_rate=("fallback", "mean"), n=("J", "size"))
    tabs = {"summary_by_seed": S.groupby(["dpt_seed", "method"]).agg(**agg).reset_index(),
            "summary_by_group_B": S.groupby(["dpt_seed", "group", "B", "method"]).agg(**agg).reset_index(),
            "summary_by_p": S.groupby(["dpt_seed", "p", "method"]).agg(**agg).reset_index(),
            "summary_by_setting": S.groupby(["dpt_seed", "setting", "method"]).agg(**agg).reset_index()}
    expl = {}
    for name, a, b in [("EXPL tau=16 vs tau=inf", A, "EXPL Bayesian tau=inf"),
                       ("EXPL estimated vs true slip", A, "EXPL Bayesian true slip (privileged)"),
                       ("EXPL point fallback vs none", P, "EXPL point IMAGINE no fallback")]:
        mm2, l2, h2, _ = boot(board_diff(s0, a, b)); expl[name] = {"estimate": mm2, "ci95": [l2, h2]}
    for grp in ("original", "short"):
        for B in (8, 16):
            mm2, l2, h2, _ = boot(board_diff(s0, A, P, (s0.group == grp) & (s0.B == B)))
            expl[f"EXPL H1 in {grp}, B={B}"] = {"estimate": mm2, "ci95": [l2, h2]}
    rep["exploratory"] = expl
    # ---- failure / catastrophic-loop analysis (seed 0)
    F = s0[s0.method.isin([R, P, A])].assign(fail=lambda x: x.J <= FAIL, loop=lambda x: x.success < 0.5)
    tabs["failure_analysis"] = (F.groupby(["method", "fail"]).agg(n=("J", "size"), catastrophic_loop_share=("loop", "mean"),
                                imag_minus_true=("imag_minus_true", "mean"), recon_err_point=("recon_err_point", "mean"),
                                recon_err_bayes=("recon_err_bayes", "mean"), p0_share=("p", lambda v: float((v == 0).mean())),
                                short_share=("group", lambda g: float((g == "short").mean()))).reset_index())
    for k, v in tabs.items():
        v.round(4).to_csv(out / f"{k}.csv", index=False)
    rep["seconds_analysis"] = None
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    figures(S, d1, out)
    return {"report": rep, "tables": tabs, "selected": S}


def figures(S, d1, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, P = "Bayesian IMAGINE", "point IMAGINE"
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.grid": True, "grid.color": "#e4e3df",
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})
    # forest plot of Bayes - point by condition and DPT seed
    rows = []
    for ds in sorted(S.dpt_seed.unique()):
        Sd = S[S.dpt_seed == ds]
        rows.append((f"seed {ds} - pooled", *boot(board_diff(Sd, A, P))[:3]))
        for grp in ("original", "short"):
            for B in (8, 16):
                rows.append((f"seed {ds} - {grp}, B={B}", *boot(board_diff(Sd, A, P, (Sd.group == grp) & (Sd.B == B)))[:3]))
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m, lo, hi) in zip(y, rows):
        col = "#2a78d6" if "pooled" in lab else "#8a8984"
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=3)
    ax.axvline(0, color="#52514e", lw=1); ax.axvspan(-0.3, 0.3, color="#e4e3df", alpha=0.5, lw=0)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8); ax.set_xlabel("J(Bayesian IMAGINE) - J(point IMAGINE), moves (95% board bootstrap CI)")
    ax.set_title("Experiment A: Bayesian vs point IMAGINE (shaded = +-SESOI 0.3)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_forest_bayes_vs_point.png", dpi=160); plt.close(fig)
    # distribution of per-board differences (seed 0)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(np.clip(d1, -15, 15), bins=60, color="#2a78d6")
    ax.axvline(0, color="#52514e"); ax.set_xlabel("per-board mean difference Bayes - point (clipped to +-15)"); ax.set_ylabel("boards")
    ax.set_title("Seed 0: per-board differences (heavy tails = catastrophic games)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_board_diff_hist.png", dpi=160); plt.close(fig)
    # mean / median / failure by method and group (seed 0)
    s0 = S[S.dpt_seed == 0]
    ms = ["best fixed rule", "point IMAGINE", "Bayesian IMAGINE", "privileged best candidate"]
    cols = {"best fixed rule": "#8a8984", "point IMAGINE": "#eb6834", "Bayesian IMAGINE": "#2a78d6", "privileged best candidate": "#1baf7a"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, (stat, lab) in enumerate((("mean", "mean J"), ("fail", "failure rate (J <= -60)"))):
        ax = axes[j]
        for i, mth in enumerate(ms):
            vals = []
            for grp in ("original", "short"):
                for B in (8, 16):
                    x = s0[(s0.method == mth) & (s0.group == grp) & (s0.B == B)].J
                    vals.append(x.mean() if stat == "mean" else (x <= FAIL).mean())
            ax.bar(np.arange(4) + (i - 1.5) * 0.2, vals, 0.2, color=cols[mth], label=mth)
        ax.set_xticks(range(4), ["orig B8", "orig B16", "short B8", "short B16"]); ax.set_ylabel(lab)
    axes[0].legend(fontsize=7.5); fig.suptitle("Seed 0: returns and failures by condition (privileged = upper bound only)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_returns_failures.png", dpi=160); plt.close(fig)
