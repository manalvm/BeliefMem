"""C4 (EXPLORATORY): structure-aware memory selection on the frozen DPT.

Differences from C3 (everything else -- backbone, labels, oracle, heuristics, kappa -- is identical):
  * extra observable features (structure.py): observed jumps, jump size/support/recency, square-level
    contradictions, estimated decision relevance (visitation of the agent's own policy on the board
    reconstructed from the history) and the estimated value of each memory's claim;
  * set-conditional relation inputs at every greedy step (same jump / same (s,a) / same square / conflict);
  * an optional diversity rule (greedy minus mu * redundancy, mu tuned on validation);
  * a non-learned structure baseline `jump_cover`;
  * two extra settings with a SHORT current-regime segment (last 4 of 32 memories), where stale memories
    are common: S1-NS-short (A x28, B x4; evaluated on B) and S1-REC-short (A x14, B x14, A x4; on A).

Boards (disjoint from DPT pretraining 100000+, C3 val 200000+, C3 test 300000+):
  train: original settings reuse the C3 training boards 400000+ (identical construction, so the C3 labels
         can be imported and are checked); short settings 800000+;  val 600000+;  test 700000+.
Stages: pilot (train data + first val boards, seed-0 models, gate on VALIDATION only) -> full (only if the
gate passes or is overridden): remaining val boards, test boards, extra manager seeds, summary.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from smart_dice import generate_layout_family

from .c3 import _atomic_pickle, agent_for, load_cached
from .env import GOAL_REACHING_REWARDS, Regime, consistency_labels, generate_history
from .heuristics import HEURISTICS
from .manager import ManagerConfig, item_features, save_manager, train_manager
from .oracle import SubsetEvaluator, banzhaf_utilities, beam_oracle, greedy_oracle, random_baseline
from .pilot import COUNTS
from .planning import evaluate_policy, greedy_policy
from .stats import paired_bootstrap_mean_ci, ratio_of_means_ci, wilcoxon_p
from .structure import jump_cover, pair_relations, structure_features

ORIG = ["S1", "S1-NS", "S1-REC"]
SHORT = ["S1-NS-short", "S1-REC-short"]
SETTING_CODE = {"S1": 1, "S1-NS": 2, "S1-REC": 3, "S1-NS-short": 4, "S1-REC-short": 5}
OFFSET = {"train_orig": 400_000, "train_short": 800_000, "val": 600_000, "test": 700_000}
HEUR = list(HEURISTICS)
BASELINES = HEUR + ["jump_cover", "random", "valid_fifo_PRIV"]


def phases(H: int, setting: str) -> list[int]:
    return {"S1": [H], "S1-NS": [H // 2, H - H // 2], "S1-REC": [H // 3, H // 3, H - 2 * (H // 3)],
            "S1-NS-short": [H - 4, 4], "S1-REC-short": [(H - 4) // 2, H - 4 - (H - 4) // 2, 4]}[setting]


def combos(settings, ps):
    return [(st, p) for st in settings for p in ps]


def instances(cfg, split: str, boards: range | None = None) -> list[dict]:
    if split == "train":
        out = []
        for group, sts in (("train_orig", ORIG), ("train_short", SHORT)):
            cs = combos(sts, cfg["slip_p"])
            nb = cfg["n_train_orig"] if group == "train_orig" else cfg["n_train_short"]
            out += [{"split": group, "board": i, "setting": cs[i % len(cs)][0], "p": cs[i % len(cs)][1]} for i in range(nb)]
        return out
    nb = cfg["n_val_boards"] if split == "val" else cfg["n_test_boards"]
    boards = boards if boards is not None else range(nb)
    return [{"split": split, "board": b, "setting": st, "p": p} for b in boards for st, p in combos(cfg["settings"], cfg["slip_p"])]


def inst_name(j) -> str:
    return f"{j['split']}_{j['setting']}_{j['p']}_{j['board']}"


def build_instance(j: dict, cfg) -> dict:
    n, H, p, st = cfg["n"], cfg["H"], j["p"], j["setting"]
    seed = OFFSET[j["split"]] + j["board"]
    s, l = COUNTS[n]
    fam = generate_layout_family(n, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    A, Bl = Regime(fam[0], p), Regime(fam[1], p)
    regs = {"S1": [A], "S1-NS": [A, Bl], "S1-REC": [A, Bl, A], "S1-NS-short": [A, Bl], "S1-REC-short": [A, Bl, A]}[st]
    rng = np.random.default_rng([seed, H, int(p * 100), SETTING_CODE[st]])  # == C3 / C1 seeding for ORIG settings
    bank = generate_history(regs, phases(H, st), rng)
    return {"seed": seed, "bank": bank, "mem": bank.public(), "current": regs[-1]}


# ----------------------------------------------------------------------------- data
def data_job(job: dict) -> dict:
    cfg = job["cfg"]
    if cfg.get("_worker"):
        import torch
        torch.set_num_threads(1)
    n, T = cfg["n"], 4 * cfg["n"]
    inst = build_instance(job, cfg)
    mem, bank, cur = inst["mem"], inst["bank"], inst["current"]
    agent = agent_for(cfg["backbone_path"], cfg.get("device"))
    cands = list(range(len(bank)))
    pol_full = agent.policy(mem, cands)
    out = {**{k: job[k] for k in ("split", "board", "setting", "p")}, "seed": inst["seed"],
           "X_c3": item_features(mem, n, agent), "X_struct": structure_features(mem, n, pol_full),
           "pair": pair_relations(mem, n), "valid": consistency_labels(bank, cur), "t": np.asarray(mem["t"])}
    ev = SubsetEvaluator(agent, mem, cur.P, T)
    out["J_opt"] = evaluate_policy(cur.P, greedy_policy(cur.P, T)[0], T)[0]
    out["J_empty"], out["J_full"] = ev.value(()), ev.value(cands)
    if job["split"].startswith("train"):
        c3 = Path(cfg["c3_data_dir"]) / f"train_{job['setting']}_{job['p']}_{job['board']}.pkl" if cfg.get("c3_data_dir") else None
        if job["split"] == "train_orig" and c3 is not None and c3.exists():
            old = pd.read_pickle(c3)
            if not (np.array_equal(old["t"], out["t"]) and np.allclose(old["X"], out["X_c3"], atol=1e-5)):
                raise RuntimeError(f"imported C3 labels do not match the rebuilt history: {c3}")
            for k in [f"u_{B}" for B in cfg["budgets"]] + ["greedy_chosen", "greedy_gains"]:
                out[k] = old[k]
            out["labels_from"] = "c3"
            return out
        for B in cfg["budgets"]:  # identical label recipe and RNG seeding as C3
            u = banzhaf_utilities(ev, cands, B, cfg["banzhaf_samples"], np.random.default_rng([inst["seed"], B, 11]))
            out[f"u_{B}"] = np.array([u[i] for i in cands], np.float32)
        K = cfg["greedy_steps"]
        _, _, trace = greedy_oracle(ev, cands, K)
        chosen, gains = [], np.full((K, len(cands)), np.nan, np.float32)
        for k, step in enumerate(trace):
            for c, g in step.items():
                gains[k, c] = g
            chosen.append(max(step.items(), key=lambda kv: (kv[1], -kv[0]))[0])
        out["greedy_chosen"], out["greedy_gains"], out["labels_from"] = np.array(chosen), gains, "computed"
        return out
    for B in cfg["budgets"]:
        sel = {h: list(f(mem, cands, B, n=n, p=job["p"], agent=agent)) for h, f in HEURISTICS.items()}
        sel["jump_cover"] = jump_cover(mem, cands, B, n=n, agent=agent)
        valid = out["valid"]
        vf = sorted([c for c in cands if valid[c]], key=lambda i: -int(mem["t"][i]))
        sel["valid_fifo_PRIV"] = (vf + sorted([c for c in cands if not valid[c]], key=lambda i: -int(mem["t"][i])))[:B]
        for (name, s_), J in zip(sel.items(), ev.values([tuple(v) for v in sel.values()])):
            out[f"J_{name}_B{B}"], out[f"sel_{name}_B{B}"] = J, s_
        out[f"J_random_B{B}"] = random_baseline(ev, cands, B, cfg["random_samples"], np.random.default_rng([inst["seed"], B, 7]))
        J_g, _, _ = greedy_oracle(ev, cands, B)
        cand = [J_g] + [out[f"J_{h}_B{B}"] for h in HEUR + ["jump_cover"]]
        if job["split"] == "test":
            J_b, _ = beam_oracle(ev, cands, B, cfg["beam_width"])
            cand.append(J_b)
        out[f"J_star_B{B}"] = max(cand)  # val: greedy (+heuristics); test: greedy + beam (+heuristics), as C3
    return out


def _run_data(job):
    return job, data_job(job)


def _pool_run(fn, jobs, workers, save, label):
    t0 = time.time(); done = 0
    if workers > 1 and jobs:
        with mp.get_context("spawn").Pool(workers) as pool:
            for j, res in pool.imap_unordered(fn, [{**j, "cfg": {**j["cfg"], "_worker": True}} for j in jobs], chunksize=1):
                save(j, res); done += 1
                if done % 50 == 0:
                    print(f"[c4 {label}] {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for j in jobs:
            save(j, fn(j)[1]); done += 1


def run_data(cfg, out: Path, jobs_spec: list[dict], workers: int) -> None:
    d = out / "data"; d.mkdir(parents=True, exist_ok=True)
    todo = [{**j, "cfg": cfg} for j in jobs_spec if not (d / f"{inst_name(j)}.pkl").exists()]
    print(f"[c4 data] {len(jobs_spec) - len(todo)} of {len(jobs_spec)} instances done; running {len(todo)}", flush=True)
    _pool_run(_run_data, todo, workers, lambda j, r: _atomic_pickle(r, d / f"{inst_name(j)}.pkl"), "data")


def load(out: Path, specs) -> list[dict]:
    return [pd.read_pickle(out / "data" / f"{inst_name(j)}.pkl") for j in specs]


# ----------------------------------------------------------------------------- models
MODEL_SPECS = {  # name -> (feature set, d_set, loss variant, training target, selection rule)
    "U": ("c3", 0, "U", "c3", "greedy"),            # C3 utility-only manager, retrained on the C4 training boards
    "UV": ("c3", 0, "UV", "c3", "greedy"),          # C3 utility + validity
    "S": ("struct", 4, "U", "c3", "greedy"),        # structure features + set-conditional relations (C3 objective)
    "S-noset": ("struct", 0, "U", "c3", "greedy"),  # ablation: structure features without set-conditional relations
    "SV": ("struct", 4, "UV", "c3", "greedy"),      # structure-aware + validity auxiliary loss
    "R": ("c3", 0, "U", "rank", "pointwise"),       # added after the C3 diagnostics: rank-based objective, C3 features
    "RS": ("struct", 0, "U", "rank", "pointwise"),  # rank-based objective + structure features
}
C4_CANDIDATES = ["S", "S-noset", "SV", "S-div", "R", "RS"]


def board_view(d: dict, feats: str) -> dict:
    X = d["X_c3"] if feats == "c3" else np.hstack([d["X_c3"], d["X_struct"]])
    v = {"X": X.astype(np.float32), "valid": d["valid"], "pair": d["pair"]}
    for k in ("u_8", "u_16", "greedy_chosen", "greedy_gains"):
        if k in d:
            v[k] = d[k]
    return v


def train_model(cfg, out: Path, train: list[dict], name: str, seed: int) -> Path:
    mdir = out / "models"; mdir.mkdir(parents=True, exist_ok=True)
    path = mdir / f"{name}_s{seed}.pt"
    if path.exists():
        return path
    feats, d_set, variant, target, _ = MODEL_SPECS[name]
    boards = [board_view(d, feats) for d in train]
    mc = ManagerConfig(variant=variant, n_utility_boards=len(boards), lambda_v=cfg["lambda_v"], seed=seed,
                       steps=cfg["manager_steps"], budgets=tuple(cfg["budgets"]), max_greedy_steps=cfg["greedy_steps"],
                       d_set=d_set, target=target)
    t0 = time.time()
    sd, log = train_manager(mc, boards, boards, device="cpu")
    save_manager(path, mc, boards[0]["X"].shape[1], sd, log)
    print(f"[c4 train] {name}_s{seed} {time.time() - t0:.0f}s final {log[-1]}", flush=True)
    return path


# ----------------------------------------------------------------------------- evaluation
def eval_job(job: dict) -> dict:
    cfg = job["cfg"]
    if cfg.get("_worker"):
        import torch
        torch.set_num_threads(1)
    d = pd.read_pickle(Path(job["out"]) / "data" / f"{inst_name(job)}.pkl")
    inst = build_instance(job, cfg)
    ev = SubsetEvaluator(agent_for(cfg["backbone_path"], cfg.get("device")), inst["mem"], inst["current"].P, 4 * cfg["n"])
    res = {}
    for B in cfg["budgets"]:
        sels = {}
        for meth, (path, feats, rule, mu) in job["methods"].items():
            X = board_view(d, feats)["X"]
            sels[meth] = load_cached(Path(path)).select(X, d["t"], B, rule=rule, pair=d["pair"], mu=mu)
        for (m, s_), J in zip(sels.items(), ev.values([tuple(s) for s in sels.values()])):
            res[(m, B)] = {"J": J, "stale_frac": float(np.mean(1 - d["valid"][s_]))}
    return res


def _run_eval(job):
    return job, eval_job(job)


def run_eval(cfg, out: Path, specs: list[dict], methods: dict, workers: int) -> None:
    d = out / "eval"; d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for j in specs:
        f = d / f"{inst_name(j)}.pkl"
        have = pd.read_pickle(f) if f.exists() else {}
        miss = {m: v for m, v in methods.items() if (m, cfg["budgets"][0]) not in have}
        if miss:
            jobs.append({**j, "cfg": cfg, "methods": {m: (str(v[0]), *v[1:]) for m, v in miss.items()}, "out": str(out)})
    print(f"[c4 eval] {len(jobs)} instances need evaluation", flush=True)

    def save(j, r):
        f = d / f"{inst_name(j)}.pkl"
        have = pd.read_pickle(f) if f.exists() else {}
        have.update(r); _atomic_pickle(have, f)
    _pool_run(_run_eval, jobs, workers, save, "eval")


def long_table(cfg, out: Path, specs: list[dict], methods: list[str]) -> pd.DataFrame:
    rows = []
    for j in specs:
        d = pd.read_pickle(out / "data" / f"{inst_name(j)}.pkl")
        ev = pd.read_pickle(out / "eval" / f"{inst_name(j)}.pkl") if (out / "eval" / f"{inst_name(j)}.pkl").exists() else {}
        base = {k: j[k] for k in ("split", "board", "setting", "p")}
        for B in cfg["budgets"]:
            for m in BASELINES:
                rows.append({**base, "B": B, "method": m, "J": d[f"J_{m}_B{B}"],
                             "stale_frac": np.nan if m == "random" else float(np.mean(1 - d["valid"][d[f"sel_{m}_B{B}"]]))})
            rows.append({**base, "B": B, "method": "oracle", "J": d[f"J_star_B{B}"], "stale_frac": np.nan})
            rows.append({**base, "B": B, "method": "full_history_NOBUDGET", "J": d["J_full"], "stale_frac": float(np.mean(1 - d["valid"]))})
            for m in methods:
                if (m, B) in ev:
                    rows.append({**base, "B": B, "method": m, **ev[(m, B)]})
    L = pd.DataFrame(rows)
    L["group"] = np.where(L.setting.isin(SHORT), "short", "original")
    L["family"] = L.method.str.replace(r"_s\d+$", "", regex=True)
    return L


def kappa_table(L: pd.DataFrame, hstar_split: str, eval_split: str, by: list[str], families: list[str]) -> pd.DataFrame:
    """kappa_m = mean(J_m - J_h*) / mean(J* - J_h*), h* = best of the 4 C3 heuristics per (setting, p, B) on
    `hstar_split`; manager J averaged over manager seeds; board-level paired bootstrap (combos pooled)."""
    v = L[(L.split == hstar_split) & L.family.isin(HEUR)].groupby(["setting", "p", "B", "family"]).J.mean().reset_index()
    hs = {(r.setting, r.p, r.B): r.family for r in v.loc[v.groupby(["setting", "p", "B"]).J.idxmax()].itertuples()}
    E = L[L.split == eval_split].groupby(["board", "setting", "p", "B", "group", "family"]).J.mean().unstack("family")
    E["h_star"] = [E.loc[i, hs[(i[1], i[2], i[3])]] for i in E.index]
    E = E.reset_index()
    out = []
    for key, g in (E.groupby(by) if by else [((), E)]):
        pb = g.groupby("board")
        den = (pb.oracle.mean() - pb.h_star.mean()).to_numpy()
        for f in families:
            if f not in g or g[f].isna().all():
                continue
            num = (pb[f].mean() - pb.h_star.mean()).to_numpy()
            k, lo, hi = ratio_of_means_ci(num, den)
            dJ, dlo, dhi = paired_bootstrap_mean_ci(num)
            kt = key if isinstance(key, tuple) else (key,)
            out.append({**dict(zip(by, kt)), "family": f, "n_boards": len(num), "J_mean": float(pb[f].mean().mean()),
                        "J_median": float(g[f].median()), "J_hstar": float(pb.h_star.mean().mean()),
                        "J_oracle": float(pb.oracle.mean().mean()), "kappa": k, "kappa_lo": lo, "kappa_hi": hi,
                        "dJ_vs_hstar": dJ, "dJ_lo": dlo, "dJ_hi": dhi})
    return pd.DataFrame(out)


def contrast(L: pd.DataFrame, a: str, b: str, split: str, hstar_split: str, by: list[str]) -> pd.DataFrame:
    v = L[(L.split == hstar_split) & L.family.isin(HEUR)].groupby(["setting", "p", "B", "family"]).J.mean().reset_index()
    hs = {(r.setting, r.p, r.B): r.family for r in v.loc[v.groupby(["setting", "p", "B"]).J.idxmax()].itertuples()}
    E = L[L.split == split].groupby(["board", "setting", "p", "B", "group", "family"]).J.mean().unstack("family")
    E["h_star"] = [E.loc[i, hs[(i[1], i[2], i[3])]] for i in E.index]
    E = E.reset_index()
    out = []
    for key, g in (E.groupby(by) if by else [((), E)]):
        pb = g.groupby("board")
        den = (pb.oracle.mean() - pb.h_star.mean()).to_numpy()
        da = (pb[a].mean() - pb[b].mean()).to_numpy()
        dk, klo, khi = ratio_of_means_ci(da, den)
        dJ, lo, hi = paired_bootstrap_mean_ci(da)
        kt = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, kt)), "a": a, "b": b, "n_boards": len(da), "d_kappa": dk, "d_kappa_lo": klo,
                    "d_kappa_hi": khi, "dJ": dJ, "dJ_lo": lo, "dJ_hi": hi, "wilcoxon_p": wilcoxon_p(pb[a].mean(), pb[b].mean())})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- orchestration
def methods_for(out: Path, seeds, mu_star: float | None) -> dict:
    meth = {}
    for s in seeds:
        for name, (feats, _d, _v, _t, rule) in MODEL_SPECS.items():
            meth[f"{name}_s{s}"] = (out / "models" / f"{name}_s{s}.pt", feats, rule, 0.0)
        if mu_star is not None:
            meth[f"S-div_s{s}"] = (out / "models" / f"S_s{s}.pt", "struct", "greedy_div", mu_star)
    return meth


def run_pilot(cfg, out: Path, workers: int) -> dict:
    """Training data, first `pilot_val_boards` validation boards, seed-0 models, mu tuning and the gate.
    Uses NO test boards."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "c4_config_used.json").write_text(json.dumps(cfg, indent=2, default=str))
    tr_specs = instances(cfg, "train")
    val_specs = instances(cfg, "val", range(cfg["pilot_val_boards"]))
    run_data(cfg, out, tr_specs + val_specs, workers)
    train = load(out, tr_specs)
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for name in MODEL_SPECS:
        train_model(cfg, out, train, name, 0)
    tune = {f"S-div_mu{mu:g}_s0": (out / "models" / "S_s0.pt", "struct", "greedy_div", mu) for mu in cfg["tune_mu"]}
    run_eval(cfg, out, val_specs, {**methods_for(out, [0], None), **tune}, workers)
    L = long_table(cfg, out, val_specs, list(methods_for(out, [0], None)) + list(tune))
    mu_mean = {mu: L[L.method == f"S-div_mu{mu:g}_s0"].J.mean() for mu in cfg["tune_mu"]}
    mu_star = max(cfg["tune_mu"], key=lambda mu: (round(mu_mean[mu], 9), -mu))
    L.loc[L.method == f"S-div_mu{mu_star:g}_s0", "family"] = "S-div"
    fams = ["U", "UV"] + C4_CANDIDATES + ["jump_cover", "valid_fifo_PRIV", "random"] + HEUR
    K = kappa_table(L, "val", "val", [], fams)
    Kg = kappa_table(L, "val", "val", ["group", "B"], fams)
    best = max(C4_CANDIDATES, key=lambda f: L[(L.family == f)].J.mean())
    cU = contrast(L, best, "U", "val", "val", [])
    kb, ku = K.set_index("family").kappa[best], K.set_index("family").kappa["U"]
    gate = {"best_c4_method_on_val": best, "kappa_val_best": kb, "kappa_val_U": ku, "d_kappa_vs_U": kb - ku,
            "dJ_vs_U": float(cU.dJ[0]), "dJ_vs_U_ci": [float(cU.dJ_lo[0]), float(cU.dJ_hi[0])],
            "criteria": {"d_kappa_vs_U >= min_dkappa": bool(kb - ku >= cfg["gate_min_dkappa"]),
                         "CI(dJ vs U) > 0": bool(cU.dJ_lo[0] > 0), "kappa_val_best >= 0 (matches val-chosen h*)": bool(kb >= 0)},
            "mu_star": mu_star, "val_mean_J_by_mu": mu_mean, "n_val_boards": cfg["pilot_val_boards"]}
    gate["PASS"] = all(gate["criteria"].values())
    (out / "c4_pilot_gate.json").write_text(json.dumps(gate, indent=2, default=float))
    K.to_csv(out / "c4_pilot_kappa_val.csv", index=False); Kg.to_csv(out / "c4_pilot_kappa_val_by_group.csv", index=False)
    L.to_csv(out / "c4_pilot_long.csv.gz", index=False)
    print("[c4 pilot] gate:", json.dumps(gate, indent=1, default=float), flush=True)
    return {"gate": gate, "kappa": K, "kappa_by_group": Kg}


def run_full(cfg, out: Path, workers: int, force: bool = False) -> dict:
    gate = json.loads((out / "c4_pilot_gate.json").read_text())
    if not gate["PASS"] and not force:
        raise RuntimeError("C4 pilot gate did not pass; full run not launched (set force=True to override).")
    mu_star = gate["mu_star"]
    tr_specs = instances(cfg, "train")
    val_specs, test_specs = instances(cfg, "val"), instances(cfg, "test")
    run_data(cfg, out, val_specs + test_specs, workers)
    train = load(out, tr_specs)
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for s in cfg["manager_seeds"]:
        for name in MODEL_SPECS:
            train_model(cfg, out, train, name, s)
    meth = methods_for(out, cfg["manager_seeds"], mu_star)
    run_eval(cfg, out, val_specs + test_specs, meth, workers)
    L = long_table(cfg, out, val_specs + test_specs, list(meth))
    L.to_csv(out / "c4_long.csv.gz", index=False)
    fams = ["U", "UV"] + C4_CANDIDATES + ["jump_cover", "valid_fifo_PRIV", "random", "full_history_NOBUDGET"] + HEUR
    tabs = {"c4_kappa_test": kappa_table(L, "val", "test", ["B"], fams),
            "c4_kappa_test_by_group": kappa_table(L, "val", "test", ["group", "B"], fams),
            "c4_kappa_test_by_setting": kappa_table(L, "val", "test", ["setting", "B"], fams),
            "c4_kappa_test_by_p": kappa_table(L, "val", "test", ["p", "B"], fams)}
    pairs = [("S", "U"), ("S", "UV"), ("S-div", "S"), ("S", "S-noset"), ("SV", "S"), ("R", "U"), ("RS", "R"),
             ("RS", "U"), ("RS", "S"), ("R", "jump_priority"), ("RS", "jump_priority"), ("RS", "jump_cover"),
             ("jump_cover", "jump_priority")]
    tabs["c4_contrasts_test"] = pd.concat([contrast(L, a, b, "test", "val", ["group", "B"]) for a, b in pairs], ignore_index=True)
    T = L[L.split == "test"]
    tabs["c4_stale_frac_test"] = T.groupby(["group", "B", "family"]).stale_frac.mean().unstack("family").reset_index()
    for k, v in tabs.items():
        v.to_csv(out / f"{k}.csv", index=False)
    try:
        from .figures import c4_figure
        c4_figure(out, tabs["c4_kappa_test_by_group"])
    except Exception as e:
        print("[c4] figure error:", repr(e), flush=True)
    return tabs
