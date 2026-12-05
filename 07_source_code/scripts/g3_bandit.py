"""G3-BANDIT — BeliefMem on the DPT bandit with hidden changes (pre-registration: G3_BANDIT.md, Parts 1 and 2).

Phases (each resumes from its shards):
  agents   train the 8 agents (Part 1 recipe)
  gate     ICL gate of every trained agent
  belief   train the learned beliefs (H = 100, 500, 32)
  tune     validation-select per H: tuned k per rule and B, default rule, point / Bayesian IMAGINE (tau, delta)
           (original budgets B in {8, 16}; output frozen_params.json, committed by notebook 18)
  tune_a1  Amendment 1 (G3_BANDIT.md): budgets = a quarter and a half of the history -> H = 100: B in {25, 50};
           H = 32 keeps B in {8, 16} and its frozen parameters; H = 500 is dropped. Output frozen_params_a1.json
  test     the test (Amendment 1: H = 100 primary, H = 32 reference)
Usage: python scripts/g3_bandit.py --phase agents|gate|belief|tune|tune_a1|test --mode full|quick --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from c_dlmm_stage3 import pool_run  # noqa: E402

from boardmem import bandit_env as E  # noqa: E402
from boardmem import bandit_select as SL  # noqa: E402

OUT = ROOT / "results" / "g3_bandit"
QOUT = ROOT / "results" / "g3_bandit_quick"
STUDIES = {100: ["k100_s0", "k100_s1", "k100_s2", "k100_ns0"], 500: ["k500_s0", "k500_ns0"], 32: ["k32_s0", "k32_ns0"]}
AGENT_CFG = {"k100_s0": dict(max_ctx=100, seed=0), "k100_s1": dict(max_ctx=100, seed=1), "k100_s2": dict(max_ctx=100, seed=2),
             "k100_ns0": dict(max_ctx=100, seed=0, variant="nonstationary"),
             "k500_s0": dict(max_ctx=500, seed=0), "k500_ns0": dict(max_ctx=500, seed=0, variant="nonstationary"),
             "k32_s0": dict(max_ctx=32, seed=0), "k32_ns0": dict(max_ctx=32, seed=0, variant="nonstationary")}
AGENTS = {k: f"bdpt_{v.get('variant', 'stationary')}_K{v['max_ctx']}_seed{v['seed']}.pt" for k, v in AGENT_CFG.items()}
# seed ranges: disjoint from every earlier study (G3 Dark Room 7.0-7.6 M, room checks 7.8 M / 9.98 M), checked below
SEEDS = {"gate": 9_810_000, "bel_tr": 8_000_000, "bel_va": 8_300_000, "tune": 8_400_000,
         "test100": 8_500_000, "test500": 8_600_000, "test32": 8_700_000, "quick": 9_985_000}
OFF_H = {100: 0, 500: 100_000, 32: 200_000}                     # per-H offsets inside the belief / tune ranges
MODES = {"full": dict(steps=20_000, n_gate=100, n_bel=60_000, n_belval=100, bel_steps=8000, bel_bs=256, n_tune=40,
                      n_test={100: 300, 500: 100, 32: 300}),
         "quick": dict(steps=100, n_gate=4, n_bel=300, n_belval=4, bel_steps=1000, bel_bs=16, n_tune=2,
                       n_test={100: 2, 500: 1, 32: 2})}
W, BS = 4, (8, 16)                                               # BS = original budgets (notebook 18's tune phase)
BUDGETS_A1 = {100: (25, 50), 32: (8, 16)}                        # Amendment 1: a quarter and a half of H; H = 500 dropped
_C = {}
OUTDIR = [QOUT if os.environ.get("G3B_MODE") == "quick" else OUT]          # inherited by spawned workers


OFF_TUNE = {100: 0, 500: 10_000, 32: 20_000}


def _check_seeds():
    """Every range used in full mode, [lo, hi): disjoint from each other and from every earlier study's constants."""
    iv = [(SEEDS["gate"], SEEDS["gate"] + 1_000)]                                  # +500 = swapped history
    iv += [(SEEDS["bel_tr"] + OFF_H[H], SEEDS["bel_tr"] + OFF_H[H] + 60_000) for H in OFF_H]
    iv += [(SEEDS["bel_va"] + OFF_H[H] // 10, SEEDS["bel_va"] + OFF_H[H] // 10 + 1_000) for H in OFF_H]
    iv += [(SEEDS["tune"] + OFF_TUNE[H], SEEDS["tune"] + OFF_TUNE[H] + 1_000) for H in OFF_TUNE]
    iv += [(SEEDS[f"test{H}"], SEEDS[f"test{H}"] + 1_000) for H in (100, 500, 32)]
    iv = sorted(iv)
    assert all(a[1] <= b[0] for a, b in zip(iv, iv[1:])), "G3-BANDIT seed ranges overlap"
    earlier = [(7_000_000, 7_900_000), (9_800_000, 9_801_000), (9_960_000, 9_985_000)]      # G3 Dark Room, room checks
    assert not any(lo < e1 and e0 < hi for lo, hi in iv for e0, e1 in earlier), "overlaps an earlier study"


_check_seeds()


def agent(name):
    if name not in _C:
        import torch
        torch.set_num_threads(1)
        from boardmem.bandit_dpt import BAgent
        _C[name] = BAgent(OUTDIR[0] / "agents" / AGENTS[name])
    return _C[name]


def belief_net(H):
    key = f"belief{H}"
    if key not in _C:
        import torch
        from boardmem.bandit_belief import build_net
        blob = torch.load(OUTDIR[0] / f"belief_H{H}.pt", weights_only=False, map_location="cpu")
        net = build_net(residual=blob["residual"]); net.load_state_dict(blob["state_dict"]); net.eval()
        _C[key] = (net, blob["residual"])
    return _C[key]


def seed_of(kind, mode, b, H=None):
    if mode == "quick":                                            # reserved pipeline-check range, never analysed
        return SEEDS["quick"] + {"gate": 0, "tune": 2_000, "test": 4_000}[kind] + 10 * (H or 0) + b
    if kind == "gate":
        return SEEDS["gate"] + b
    if kind == "tune":
        return SEEDS["tune"] + OFF_TUNE[H] + b
    return SEEDS[f"test{H}"] + b


# ------------------------------------------------------------------------------------------------ gate
def job_gate(spec):
    ag = agent(spec["agent"]); H = ag.cfg.max_ctx
    mem, mu = E.build_instance(spec["seed"], "S1", H)
    other, _ = E.build_instance(spec["seed"] + 500, "S1", H)
    pub, allm = E.public(mem), list(range(H))
    a, _ = ag.choose(pub, [allm, []])
    a_sw, _ = ag.choose(E.public(other), [allm])
    return spec, {**spec, "J_full": float(mu[a[0]]), "J_empty": float(mu[a[1]]), "J_swapped": float(mu[a_sw[0]]),
                  "J_opt": float(mu.max()), "best_seen": E.best_sampled(mem, mu)}


# ------------------------------------------------------------------------------------------------ selection
def candidates(ag, mem, B, tuned):
    return {f"{r}_k{k}": list(f(mem, k, ag)) for r, f in SL.RULES.items() for k in sorted({B, tuned[str(B)][r]})}


def choose(scores: dict, default: str, delta: float) -> str:
    best = max(scores, key=lambda k: (scores[k], k == default))
    return best if scores[best] >= scores[default] + delta else default


def job_tune(spec):
    """Validation-select: J of every rule at every k <= B, and each candidate's imagined value under every belief."""
    H, ag = spec["H"], agent(spec["agent"])
    mem, mu = E.build_instance(spec["seed"], spec["setting"], H)
    pub = E.public(mem)
    bel = {"point": SL.point_mean(pub), **{f"bayes_tau{t:g}": SL.bayes_mean(pub, t) for t in (8.0, 16.0, 32.0, np.inf)}}
    rows = []
    for B in spec.get("BS", BS):
        subs = {(r, k): list(f(pub, k, ag)) for r, f in SL.RULES.items() for k in range(1, B + 1)}
        arms, _ = ag.choose(pub, list(subs.values()))
        for (r, k), a in zip(subs, arms):
            rows.append({"board": spec["board"], "setting": spec["setting"], "B": B, "rule": r, "k": k, "J": float(mu[a]),
                         **{n: float(q[a]) for n, q in bel.items()}})
    return spec, rows


def tune_select(R: pd.DataFrame, budgets=BS) -> dict:
    tuned, default = {}, {}
    for B in budgets:
        m = R[R.B == B].groupby(["rule", "k"]).J.mean()
        tuned[str(B)] = {r: int(m[r].idxmax()) for r in SL.RULES}
        r_, k_ = max(((r, tuned[str(B)][r]) for r in SL.RULES), key=lambda rk: m[rk])
        default[str(B)] = f"{r_}_k{k_}"
    sel, best = {"tuned_k": tuned, "default_rule": default}, {}
    for meth, cols in (("point IMAGINE", ["point"]), ("Bayesian IMAGINE", [f"bayes_tau{t:g}" for t in (8.0, 16.0, 32.0, np.inf)])):
        res = []
        for col, delta in product(cols, (0.0, 0.02, 0.05, 0.1, 0.2)):
            tot = []
            for (b, st, B), g in R.groupby(["board", "setting", "B"]):
                cand = {f"{r}_k{k}": g[(g.rule == r) & (g.k == k)] for r in SL.RULES for k in sorted({B, tuned[str(B)][r]})}
                ch = choose({n: float(x[col].iloc[0]) for n, x in cand.items()}, default[str(B)], delta)
                tot.append(float(cand[ch].J.iloc[0]))
            res.append((np.mean(tot), col, delta))
        mj, col, delta = max(res, key=lambda x: x[0])
        best[meth] = {"col": col, "delta": delta, "val_mean_J": mj}
    sel["delta"] = {k: v["delta"] for k, v in best.items()}
    sel["bayes_tau"] = float(best["Bayesian IMAGINE"]["col"].replace("bayes_tau", ""))
    sel["selection"] = best
    sel["budgets"] = list(budgets)
    return sel


def job_eval(spec):
    """All methods for one instance (one setting of one board, one agent); both budgets from one search."""
    H, fp = spec["H"], spec["fp"]
    BS = tuple(fp.get("budgets", (8, 16)))
    ag = agent(spec["agent"])
    mem, mu = E.build_instance(spec["seed"], spec["setting"], H)
    pub = E.public(mem)
    sets, secs = {}, {}
    t0 = time.perf_counter()
    qP, qB = SL.point_mean(pub), SL.bayes_mean(pub, fp["bayes_tau"])
    for B in BS:
        cands = candidates(ag, pub, B, fp["tuned_k"])
        default = fp["default_rule"][str(B)]
        sets[("best fixed rule", B)] = cands[default]
        arms, _ = ag.choose(pub, list(cands.values()))
        for meth, q in (("point IMAGINE", qP), ("Bayesian IMAGINE", qB)):
            sets[(meth, B)] = cands[choose(dict(zip(cands, q[arms])), default, fp["delta"][meth])]
    secs["comparators"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    net, res = belief_net(H)
    from boardmem.bandit_belief import learned_mean
    qL = learned_mean(net, pub, res)
    out = SL.beam(ag, pub, qL, BS, W)
    secs["T-L-fact"] = time.perf_counter() - t0
    for B in BS: sets[("T-L-fact", B)] = out[B]
    t0 = time.perf_counter()
    out = SL.beam(ag, pub, qL, BS, 1)
    secs["T-L-fact-lite"] = time.perf_counter() - t0
    for B in BS: sets[("T-L-fact-lite", B)] = out[B]
    t0 = time.perf_counter()
    out = SL.beam(ag, pub, qB, BS, W)
    secs["T-legacy"] = time.perf_counter() - t0
    for B in BS: sets[("T-legacy", B)] = out[B]
    out = SL.greedy_true(ag, pub, mu, BS)
    for B in BS: sets[("privileged greedy oracle", B)] = out[B]
    imag = {"T-L-fact": qL, "T-L-fact-lite": qL, "T-legacy": qB, "point IMAGINE": qP, "Bayesian IMAGINE": qB}
    keys = list(sets)
    arms, _ = ag.choose(pub, [sets[k] for k in keys])
    a_all, _ = ag.choose(pub, [list(range(H)), []])
    st = E.stale(mem)
    base = {**{k: spec[k] for k in ("board", "setting", "H", "agent")}, "best_seen": E.best_sampled(mem, mu),
            "stale_any": bool(st.any()), "J_opt": float(mu.max()),
            "belief_err_learned": float(np.abs(qL - mu).mean()), "belief_err_bayes": float(np.abs(qB - mu).mean()),
            "belief_err_point": float(np.abs(qP - mu).mean()), **{f"sec_{k}": v for k, v in secs.items()}}
    rows = []
    for (meth, B), a in zip(keys, arms):
        s = sets[(meth, B)]
        rows.append({**base, "B": B, "method": meth, "J": float(mu[a]), "arm": int(a), "size": len(s),
                     "stale_frac": float(st[s].mean()) if s else 0.0,
                     "imag_minus_true": float(imag[meth][a] - mu[a]) if meth in imag else np.nan})
    for B in BS:
        for meth, a, size, sf in ((f"full history ({H}, over budget; reference)", a_all[0], H, float(st.mean())),
                                  ("empty memory (reference)", a_all[1], 0, 0.0)):
            rows.append({**base, "B": B, "method": meth, "J": float(mu[a]), "arm": int(a), "size": size, "stale_frac": sf,
                         "imag_minus_true": np.nan})
    for r in rows:
        r["regret"] = r["J_opt"] - r["J"]; r["fail"] = r["regret"] >= E.FAIL_REGRET
    return spec, rows


# ------------------------------------------------------------------------------------------------ belief training
def train_belief(H, m, mode, log, out):
    import torch
    from boardmem import bandit_belief as BL
    path = out / f"belief_H{H}.pt"
    if path.exists():
        log(f"[skip] {path.name}"); return
    q = mode == "quick"
    tr = BL.make_examples(m["n_bel"], H, SEEDS["quick"] + 6_000 + H if q else SEEDS["bel_tr"] + OFF_H[H])
    va = BL.make_examples(m["n_belval"] * len(E.SETTINGS), H, SEEDS["quick"] + 8_000 + H if q else SEEDS["bel_va"] + OFF_H[H] // 10)
    res, hist = {}, []
    for residual in (False, True):
        best, h = BL.train(tr, va, residual, steps=m["bel_steps"], bs=m["bel_bs"], log=log); res[residual] = best; hist += h
    pick = min(res, key=lambda r: res[r][0])
    torch.save({"state_dict": res[pick][1], "residual": pick, "val_mse": res[pick][0], "step": res[pick][2]}, path)
    pd.DataFrame(hist).to_csv(out / f"belief_H{H}_training.csv", index=False)
    log(f"[belief H{H}] picked residual={pick} step {res[pick][2]} val MSE {res[pick][0]:.5f}")


# ------------------------------------------------------------------------------------------------ main
def nm(s):
    return f"{s.get('agent', '')}_{s.get('setting', '')}_{s['board']}.pkl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["agents", "gate", "belief", "tune", "tune_a1", "test"])
    ap.add_argument("--mode", default="quick", choices=list(MODES)); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); m = MODES[a.mode]
    out = OUT if a.mode == "full" else QOUT; out.mkdir(parents=True, exist_ok=True); OUTDIR[0] = out
    os.environ["G3B_MODE"] = a.mode
    logf = open(out / "log.txt", "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    if a.phase == "agents":
        from boardmem.bandit_dpt import BConfig, train
        for name, kw in AGENT_CFG.items():
            q = {} if a.mode == "full" else {"batch_size": 16}          # quick = pipeline check only (tiny batches)
            log(f"[agents] {name} -> {train(BConfig(**kw, steps=m['steps'], **q), out / 'agents', log_every=1000)}")
    elif a.phase == "gate":
        rows = []
        from boardmem.c5confirm import boot
        for name in AGENTS:
            if not (out / "agents" / AGENTS[name]).exists():
                log(f"[gate] {name}: not trained yet"); continue
            specs = [{"agent": name, "board": b, "seed": seed_of("gate", a.mode, b)} for b in range(m["n_gate"])]
            g = pd.DataFrame(pool_run(job_gate, specs, out / "gate", nm, a.workers, log))
            fe, fs = boot((g.J_full - g.J_empty).to_numpy()), boot((g.J_full - g.J_swapped).to_numpy())
            rows.append({"agent": name, "n": len(g), "J_opt": g.J_opt.mean(), "J_full": g.J_full.mean(), "J_empty": g.J_empty.mean(),
                         "J_swapped": g.J_swapped.mean(), "full_minus_empty": fe[0], "fe_ci": (round(fe[1], 4), round(fe[2], 4)),
                         "full_minus_swapped": fs[0], "fs_ci": (round(fs[1], 4), round(fs[2], 4)), "best_seen": g.best_seen.mean(),
                         "PASS": bool(fe[1] > 0 and fs[1] > 0)})
        pd.DataFrame(rows).to_csv(out / "gate.csv", index=False); log(pd.DataFrame(rows).to_string())
    elif a.phase == "belief":
        for H in STUDIES:
            train_belief(H, m, a.mode, log, out)
    elif a.phase == "tune":
        sels = {}
        for H, ags in STUDIES.items():
            specs = [{"agent": ags[0], "H": H, "board": b, "setting": st, "seed": seed_of("tune", a.mode, b, H)}
                     for b in range(m["n_tune"]) for st in E.SETTINGS]
            res = pool_run(job_tune, specs, out / f"tune_H{H}", nm, a.workers, log)
            sels[str(H)] = tune_select(pd.DataFrame([r for rr in res for r in rr]))
        (out / "frozen_params.json").write_text(json.dumps(sels, indent=1)); log(json.dumps(sels)[:3000])
    elif a.phase == "tune_a1":                                     # Amendment 1: same validation seeds, new budgets
        old = json.loads((out / "frozen_params.json").read_text())
        sels = {}
        for H, budgets in BUDGETS_A1.items():
            if tuple(old[str(H)].get("budgets", BS)) == budgets:
                sels[str(H)] = {**old[str(H)], "budgets": list(budgets)}; log(f"[tune_a1 H{H}] budgets unchanged: kept"); continue
            specs = [{"agent": STUDIES[H][0], "H": H, "board": b, "setting": st, "seed": seed_of("tune", a.mode, b, H), "BS": budgets}
                     for b in range(m["n_tune"]) for st in E.SETTINGS]
            res = pool_run(job_tune, specs, out / f"tune_a1_H{H}", nm, a.workers, log)
            sels[str(H)] = tune_select(pd.DataFrame([r for rr in res for r in rr]), budgets)
        (out / "frozen_params_a1.json").write_text(json.dumps(sels, indent=1)); log(json.dumps(sels)[:3000])
    elif a.phase == "test":
        fps = json.loads((out / "frozen_params_a1.json").read_text())
        for H in BUDGETS_A1:
            ags = STUDIES[H]
            specs = [{"agent": ag_, "H": H, "board": b, "setting": st, "seed": seed_of("test", a.mode, b, H), "fp": fps[str(H)]}
                     for b in range(m["n_test"][H]) for st in E.SETTINGS for ag_ in ags]
            res = pool_run(job_eval, specs, out / f"test_H{H}", nm, a.workers, log)
            pd.DataFrame([r for rr in res for r in rr]).to_csv(out / f"rows_H{H}.csv.gz", index=False)
            log(f"[test H{H}] {len(specs)} instances done")


if __name__ == "__main__":
    main()
