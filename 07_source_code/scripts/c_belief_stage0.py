"""Experiment C Stage 0 — belief quality (protocol: C_BELIEF_STAGE0.md, committed before running).
Phases: data -> train (2 variants; select on validation NLL) -> tune (validation subset) -> test (once) -> report.
Usage: python scripts/c_belief_stage0.py --workers 4"""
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

N = 30
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
SHORT = {"S1-NS-short", "S1-REC-short"}
P_LEVELS = [0.0, 0.1, 0.2]
TRAIN_OFF, N_TRAIN_BOARDS, N_TRAIN = 4_000_000, 20_000, 60_000
VAL_OFF, N_VAL, N_TUNE = 4_100_000, 100, 40
TEST_OFF, N_TEST = 4_200_000, 100
TAUS = [8.0, 16.0, 32.0, float("inf")]
OUT = _common.ROOT / "results" / "c_belief_stage0"


# ----------------------------------------------------------------------------- data
def make_example(i_seed_setting_p):
    from boardmem import c5confirm as A
    from boardmem.belief import board_vector, legacy_log_marginals, memory_tokens
    seed, st, p = i_seed_setting_p
    bank, cur, _ = A.build_instance(seed, st, p)
    mem = bank.public()
    return {"tok": memory_tokens(mem, N), "prior": legacy_log_marginals(mem, N), "label": board_vector(cur.board, N)[2:N] - 2,
            "slip": P_LEVELS.index(p), "seed": seed, "setting": st, "p": p}


def gen_examples(specs, workers, path: Path):
    if path.exists():
        return pd.read_pickle(path)
    with mp.get_context("spawn").Pool(workers) as pool:
        ex = pool.map(make_example, specs, chunksize=64)
    pd.to_pickle(ex, path)
    return ex


def to_tensors(ex):
    import torch
    tok = torch.as_tensor(np.stack([e["tok"] for e in ex]))
    pad = torch.zeros(tok.shape[:2], dtype=torch.bool)
    prior = torch.as_tensor(np.stack([e["prior"] for e in ex]))
    lab = torch.as_tensor(np.stack([e["label"] for e in ex]), dtype=torch.long)
    slip = torch.as_tensor([e["slip"] for e in ex], dtype=torch.long)
    return tok, pad, prior, lab, slip


def train_variant(residual, tr, va, log):
    import torch
    import torch.nn.functional as F
    from boardmem.belief import build_belief_net
    torch.manual_seed(0)
    net = build_belief_net(N, residual=residual)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    tok, pad, prior, lab, slip = tr
    best = (np.inf, None, None)
    hist = []
    for step in range(1, 8001):
        net.train()
        bi = torch.as_tensor(rng.choice(len(tok), 256, replace=False))
        lg, sl = net(tok[bi], pad[bi], prior[bi])
        loss = F.cross_entropy(lg.reshape(-1, N - 2), lab[bi].reshape(-1)) + F.cross_entropy(sl, slip[bi])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            net.eval()
            with torch.no_grad():
                vlg, vsl = net(va[0], va[1], va[2])
                vnll = float(F.cross_entropy(vlg.reshape(-1, N - 2), va[3].reshape(-1)))
                vslip = float((vsl.argmax(-1) == va[4]).float().mean())
            hist.append({"residual": residual, "step": step, "train_loss": float(loss), "val_nll": vnll, "val_slip_acc": vslip})
            log(f"[belief] residual={residual} step {step} train {float(loss):.3f} val NLL {vnll:.4f} slip acc {vslip:.3f}")
            if vnll < best[0]:
                best = (vnll, {k: v.clone() for k, v in net.state_dict().items()}, step)
    return best, hist


# ----------------------------------------------------------------------------- per-instance evaluation
_NET = {}


def _net(path, residual):
    import torch
    from boardmem.belief import build_belief_net
    if path not in _NET:
        net = build_belief_net(N, residual=residual); net.load_state_dict(torch.load(path)); net.eval(); _NET[path] = net
    return _NET[path]


def eval_instance(spec):
    import torch
    torch.set_num_threads(1)
    from boardmem import c5confirm as A
    from boardmem.bayes_imagine import estimate_slip
    from boardmem.belief import (RobustLikelihood, board_vector, is_valid_layout, jump_evidence_pairs, learned_marginals,
                                 legacy_log_marginals, marginals_from_samples, mh_factorized, mh_valid,
                                 sample_factorized_marginals)
    from boardmem.c3 import agent_for
    from boardmem.env import kernel_from_successors, successor_table_from_jumps
    from boardmem.heuristics import HEURISTICS
    from boardmem.itmm_teacher import batched_values
    from boardmem.planning import evaluate_policy
    from boardmem.structure import estimated_successors
    from scipy.stats import spearmanr
    seed, st, p, mode = spec["seed"], spec["setting"], spec["p"], spec["mode"]
    bank, cur, nj = A.build_instance(seed, st, p)
    mem = bank.public(); cands = list(range(len(mem["s"])))
    true_b = board_vector(cur.board, N)
    p_hat = estimate_slip(mem, N)
    ev = jump_evidence_pairs(mem, N)
    sidx = SETTINGS.index(st)
    rng = lambda code: np.random.default_rng([seed, int(p * 100), sidx, code])
    prior_logm = legacy_log_marginals(mem, N)
    beliefs, cost = {}, {}

    def timed(name, f):
        t0 = time.time(); beliefs[name] = f(); cost[name] = time.time() - t0

    if mode == "tune":
        for tau in TAUS:
            lik = RobustLikelihood(mem, N, p_hat, tau)
            timed(f"B-fact tau={tau:g}", lambda: mh_factorized(lik, N, ev, rng(10 + TAUS.index(tau))))
            timed(f"B-valid tau={tau:g}", lambda: mh_valid(lik.loglik, N, ev, rng(20 + TAUS.index(tau))))
    else:
        for name, tau in (("B-fact", spec["tau_fact"]), ("B-valid", spec["tau_valid"])):
            lik = RobustLikelihood(mem, N, p_hat, tau)
            if name == "B-fact":
                timed(name, lambda: mh_factorized(lik, N, ev, rng(1)))
            else:
                timed(name, lambda: mh_valid(lik.loglik, N, ev, rng(2)))
    net = _net(spec["net_path"], spec["residual"])
    t0 = time.time(); Ml = learned_marginals(net, mem, N, prior_logm if spec["residual"] else None); tl = time.time() - t0
    timed("L-fact", lambda: sample_factorized_marginals(Ml, N, rng(3)))
    cost["L-fact"] += tl
    logq = np.log(np.maximum(Ml, 1e-12))
    timed("L-valid", lambda: mh_valid(lambda b: float(logq[np.arange(2, N), b[2:N]].sum()), N, ev, rng(4)))
    cost["L-valid"] += tl
    Rm = np.zeros((N + 1, N + 1)); Rm[2:N, 2:N] = np.exp(prior_logm)
    timed("R legacy Bayes", lambda: sample_factorized_marginals(Rm, N, rng(5)))
    F = estimated_successors(mem, N)
    pt = np.arange(N + 1); pt[2:N] = [int(F[x - 1, 1]) for x in range(2, N)]
    beliefs["P point"] = np.tile(pt, (200, 1)); cost["P point"] = 0.0
    beliefs["O true board"] = np.tile(true_b, (200, 1)); cost["O true board"] = 0.0
    observed = sorted({int(x) for x in mem["s"] + mem["a"] if 2 <= x <= N - 1})
    base = {"seed": seed, "setting": st, "p": p, "p_hat": p_hat, "group": "short" if st in SHORT else "original"}
    belief_rows, sq_rows = [], []
    for name, S in beliefs.items():
        M = marginals_from_samples(S, N, 0.5)
        pt_true = M[np.arange(2, N), true_b[2:N]]
        mapb = M[2:N, 2:N].argmax(1) + 2
        conf = M[2:N, 2:N].max(1)
        correct = (mapb == true_b[2:N])
        is_jump_p = 1 - M[np.arange(2, N), np.arange(2, N)]
        obs_mask = np.isin(np.arange(2, N), observed)
        belief_rows.append({**base, "method": name, "nll_all": float(-np.log(pt_true).mean()),
                            "nll_obs": float(-np.log(pt_true[obs_mask]).mean()) if obs_mask.any() else np.nan,
                            "map_err_all": int((~correct).sum()), "map_err_obs": int((~correct[obs_mask]).sum()),
                            "brier_jump": float(((is_jump_p - (true_b[2:N] != np.arange(2, N))) ** 2).mean()),
                            "valid_share": float(np.mean([is_valid_layout(b, N) for b in S[::10]])), "seconds": cost[name]})
        sq_rows.append(np.stack([conf, correct.astype(float)], 1))
    if mode == "tune":
        return spec, belief_rows, sq_rows, []
    agent = agent_for(spec["ckpt"], "cpu")
    orders = {r: list(HEURISTICS[r](mem, cands, len(cands), n=N, p=p, agent=agent)) for r in A.RULES}
    reg_rows = []
    pick_idx = np.linspace(0, 199, 32).astype(int)
    kern = {name: np.stack([kernel_from_successors(successor_table_from_jumps(N, {x: int(b[x]) for x in range(2, N) if b[x] != x}), p_hat)
                            for b in S[pick_idx]]) for name, S in beliefs.items()}  # same estimated slip for every belief (pre-registered)
    for B in (8, 16):
        keys = sorted({(r, k) for r in A.RULES for k in spec["klist"][B][r]})
        sets = [tuple(sorted(orders[r][:k])) for r, k in keys]
        pols = agent.policies(mem, [list(x) for x in sets])
        Jtrue = np.array([evaluate_policy(cur.P, pi, 4 * N)[0] for pi in pols])
        for name, K in kern.items():
            Ji = np.array([batched_values(K, pi, 4 * N)[0].mean() for pi in pols])
            i = int(np.argmax(Ji))
            sp = spearmanr(Ji, Jtrue).statistic if np.ptp(Ji) > 0 and np.ptp(Jtrue) > 0 else np.nan
            reg_rows.append({**base, "method": name, "B": B, "regret": float(Jtrue.max() - Jtrue[i]),
                             "top1": float(Jtrue[i] >= Jtrue.max() - 1e-9), "spearman": sp, "J_pick": float(Jtrue[i])})
    return spec, belief_rows, sq_rows, reg_rows


def run_instances(specs, workers, shard_dir: Path, log):
    shard_dir.mkdir(parents=True, exist_ok=True)
    nm = lambda s: f"{s['setting']}_{s['p']}_{s['seed']}.pkl"
    todo = [s for s in specs if not (shard_dir / nm(s)).exists()]
    log(f"[belief] {shard_dir.name}: {len(specs) - len(todo)} done, running {len(todo)}")
    t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for s, b, q, r in pool.imap_unordered(eval_instance, todo, chunksize=1):
            tmp = shard_dir / (nm(s) + ".tmp"); pd.to_pickle((b, q, r), tmp); os.replace(tmp, shard_dir / nm(s)); done += 1
            if done % 100 == 0:
                log(f"[belief] {shard_dir.name}: {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    res = [pd.read_pickle(shard_dir / nm(s)) for s in specs]
    B = pd.DataFrame([r for b, _, _ in res for r in b])
    SQ: dict = {}
    for b_rows, q_rows, _ in res:
        for row, q in zip(b_rows, q_rows):
            SQ.setdefault(row["method"], []).append(q)
    SQ = {m: np.concatenate(v) for m, v in SQ.items()}
    R = pd.DataFrame([r for _, _, rr in res for r in rr])
    return B, SQ, R


def ece(sq: np.ndarray, bins: int = 10) -> float:
    conf, cor = sq[:, 0], sq[:, 1]
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(cor[idx == k].mean() - conf[idx == k].mean()) * (idx == k).mean() for k in range(bins) if (idx == k).any()))


def main():
    from boardmem import c5confirm as A
    from boardmem.stats import holm
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "log.txt", "a")
    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    root = _common.ROOT
    cfg = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
    used = cfg["used_seed_ranges"] + [[2_000_000, 2_001_199], [2_050_000, 2_051_199], [2_900_000, 2_900_001], [2_950_000, 2_950_001],
                                      [3_000_000, 3_000_059], [3_050_000, 3_050_059]]
    mine = [(TRAIN_OFF, TRAIN_OFF + N_TRAIN_BOARDS - 1), (VAL_OFF, VAL_OFF + N_VAL - 1), (TEST_OFF, TEST_OFF + N_TEST - 1)]
    mine += [(a + 50_000, b + 50_000) for a, b in mine]
    for a, b in mine:
        for c, d in used:
            assert b < c or d < a, f"seed overlap {a}-{b} vs {c}-{d}"
    for i, (a, b) in enumerate(mine):
        for j, (c, d) in enumerate(mine):
            if i < j:
                assert b < c or d < a, "train/val/test overlap"
    fp = A.frozen_params(cfg, root)  # Experiment A's frozen candidate definition (read only)
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    t_start = time.time()
    # ---- data
    rng = np.random.default_rng(4_000_000)
    tr_specs = [(TRAIN_OFF + int(rng.integers(N_TRAIN_BOARDS)), SETTINGS[int(rng.integers(5))], P_LEVELS[int(rng.integers(3))]) for _ in range(N_TRAIN)]
    va_specs = [(VAL_OFF + b, st, p) for b in range(N_VAL) for st, p in product(SETTINGS, P_LEVELS)]
    log("[belief] generating training / validation examples")
    tr_ex = gen_examples(tr_specs, args.workers, OUT / "train_examples.pkl")
    va_ex = gen_examples(va_specs, args.workers, OUT / "val_examples.pkl")
    log(f"[belief] examples ready: {len(tr_ex)} train, {len(va_ex)} val ({(time.time() - t_start) / 60:.1f} min)")
    # ---- train both variants; select variant + checkpoint by validation NLL
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tr, va = to_tensors(tr_ex), to_tensors(va_ex)
    hist, best = [], {}
    for residual in (False, True):
        path = OUT / f"belief_net_{'residual' if residual else 'pure'}.pt"
        if path.exists() and (OUT / f"{path.stem}.json").exists():
            info = json.loads((OUT / f"{path.stem}.json").read_text()); best[residual] = info; continue
        (vnll, sd, step), h = train_variant(residual, tr, va, log)
        torch.save(sd, path); info = {"val_nll": vnll, "step": step, "path": str(path)}
        (OUT / f"{path.stem}.json").write_text(json.dumps(info)); best[residual] = info; hist += h
    if hist:
        pd.DataFrame(hist).to_csv(OUT / "training_curves.csv", index=False)
    residual = min(best, key=lambda r: best[r]["val_nll"])
    net_path = best[residual]["path"]
    log(f"[belief] selected variant: {'residual' if residual else 'pure'} (val NLL {best[residual]['val_nll']:.4f}, step {best[residual]['step']})")
    # ---- tuning on the validation subset: tau per prior; learned cell (fact / valid)
    common = {"klist": klist, "ckpt": str(root / cfg["checkpoints"][0]), "net_path": net_path, "residual": residual}
    tune_specs = [{**common, "seed": VAL_OFF + b, "setting": st, "p": p, "mode": "tune"} for b in range(N_TUNE) for st, p in product(SETTINGS, P_LEVELS)]
    Bt, SQt, _ = run_instances(tune_specs, args.workers, OUT / "shards_tune", log)
    nll = Bt.groupby("method").nll_all.mean()
    tau_fact = min(TAUS, key=lambda t: (nll[f"B-fact tau={t:g}"], t))
    tau_valid = min(TAUS, key=lambda t: (nll[f"B-valid tau={t:g}"], t))
    lstar = "L-valid" if nll["L-valid"] < nll["L-fact"] else "L-fact"
    tuning = {"variant": "residual" if residual else "pure", "val_nll_by_variant": {("residual" if r else "pure"): v["val_nll"] for r, v in best.items()},
              "tau_fact": tau_fact, "tau_valid": tau_valid, "L_star": lstar, "tune_subset_nll": nll.round(4).to_dict()}
    (OUT / "tuning.json").write_text(json.dumps(tuning, indent=2, default=str))
    log(f"[belief] tuning: {json.dumps(tuning, default=str)}")
    # validation report with the tuned settings (same 40 boards; descriptive)
    val_specs = [{**common, "seed": VAL_OFF + b, "setting": st, "p": p, "mode": "eval", "tau_fact": tau_fact, "tau_valid": tau_valid}
                 for b in range(N_TUNE) for st, p in product(SETTINGS, P_LEVELS)]
    Bv, SQv, Rv = run_instances(val_specs, args.workers, OUT / "shards_val", log)
    # ---- the single test evaluation
    test_specs = [{**common, "seed": TEST_OFF + b, "setting": st, "p": p, "mode": "eval", "tau_fact": tau_fact, "tau_valid": tau_valid}
                  for b in range(N_TEST) for st, p in product(SETTINGS, P_LEVELS)]
    Bs, SQs, Rs = run_instances(test_specs, args.workers, OUT / "shards_test", log)
    # ---- report
    rep = {"label": "Experiment C Stage 0 (pre-registered): belief quality; no memory manager", "tuning": tuning}
    for tag, Bd, SQd, Rd in (("validation", Bv, SQv, Rv), ("test", Bs, SQs, Rs)):
        acc = Bd.groupby("method").agg(nll_all=("nll_all", "mean"), nll_obs=("nll_obs", "mean"), map_err_all=("map_err_all", "mean"),
                                       map_err_obs=("map_err_obs", "mean"), brier_jump=("brier_jump", "mean"),
                                       valid_share=("valid_share", "mean"), seconds=("seconds", "mean"))
        acc["ece"] = [ece(SQd[m]) for m in acc.index]
        reg = Rd.groupby("method").agg(regret=("regret", "mean"), top1=("top1", "mean"), spearman=("spearman", "mean"), J_pick=("J_pick", "mean"))
        tab = acc.join(reg).round(4).reset_index()
        tab.to_csv(OUT / f"{tag}_summary.csv", index=False)
        Rd.groupby(["group", "B", "method"]).regret.mean().unstack("method").round(3).to_csv(OUT / f"{tag}_regret_by_group_B.csv")
        Bd.groupby(["group", "method"]).nll_all.mean().unstack("method").round(4).to_csv(OUT / f"{tag}_nll_by_group.csv")
        rep[f"{tag}_summary"] = tab.set_index("method").to_dict(orient="index")
        log(f"\n[{tag}]\n" + tab.to_string(index=False))
    # primary decision on test
    Rb = Rs.assign(board=Rs.seed).groupby(["board", "method"]).regret.mean().unstack()
    Nb = Bs.assign(board=Bs.seed).groupby(["board", "method"]).nll_all.mean().unstack()
    prim, pv = {}, {}
    for base_m in ("B-valid", "B-fact"):
        d = (Rb[base_m] - Rb[lstar]).to_numpy()          # > 0 means L* has lower regret
        m, lo, hi, p = A.boot(d)
        prim[f"{lstar} vs {base_m}"] = {"regret_reduction": m, "ci95": [lo, hi], "p_boot": p,
                                        "nll_L*": float(Nb[lstar].mean()), f"nll_{base_m}": float(Nb[base_m].mean())}
        pv[f"{lstar} vs {base_m}"] = p
    for k, ph in holm(pv).items():
        prim[k]["p_holm"] = ph
    go = all(prim[f"{lstar} vs {bm}"]["regret_reduction"] > 0 and prim[f"{lstar} vs {bm}"]["p_holm"] < 0.05
             and prim[f"{lstar} vs {bm}"]["nll_L*"] < prim[f"{lstar} vs {bm}"][f"nll_{bm}"] for bm in ("B-valid", "B-fact"))
    # factorial (descriptive): layout constraint and learning effects on test regret / NLL
    fac = {}
    for metric, T in (("regret", Rb), ("nll", Nb)):
        fac[metric] = {"layout effect within Bayes (fact - valid)": A.boot((T["B-fact"] - T["B-valid"]).to_numpy())[:3],
                       "layout effect within learned (fact - valid)": A.boot((T["L-fact"] - T["L-valid"]).to_numpy())[:3],
                       "learning effect, factorized (Bayes - learned)": A.boot((T["B-fact"] - T["L-fact"]).to_numpy())[:3],
                       "learning effect, valid (Bayes - learned)": A.boot((T["B-valid"] - T["L-valid"]).to_numpy())[:3],
                       "B-valid vs legacy R (R - B-valid)": A.boot((T["R legacy Bayes"] - T["B-valid"]).to_numpy())[:3],
                       "B-valid vs point P (P - B-valid)": A.boot((T["P point"] - T["B-valid"]).to_numpy())[:3]}
    rep.update({"primary_test": prim, "DECISION": "GO (propose Stage 1)" if go else "NO-GO", "factorial_test": fac,
                "minutes_total": round((time.time() - t_start) / 60, 1)})
    (OUT / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    log(json.dumps({k: rep[k] for k in ("primary_test", "DECISION", "factorial_test")}, indent=1, default=float))


if __name__ == "__main__":
    main()
