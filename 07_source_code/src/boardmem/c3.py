"""C3 experiment (proposal E4, setting S1 / S1-NS / S1-REC, frozen DPT backbone).

Stages (all resumable; every finished unit is written atomically and skipped on re-run):
  1. data   per instance (split, board, setting, p): history, manager features, validity labels;
            train: oracle labels (Banzhaf u_B, greedy marginal-gain trace);
            val/test: heuristic / random / oracle returns (+ DPT-NS backbone returns on test).
  2. tune   on VALIDATION boards only: lambda_v (UV) and lambda_p (UVpen) at n_utility = tune_n.
  3. train  final managers: U and UV for every n_utility budget x seed; V (validity-only) per seed.
  4. eval   every manager on val + test instances (exact J with the frozen DPT).
  5. summarize  kappa (gap closed vs best heuristic h*), label-efficiency curves, PE3, tables, figures.

Board seeds: train 400000+i (disjoint from DPT pretraining 100000+, val 200000+, test 300000+).
History generation is identical to the C1 pilot (same RNG seeding), so test boards 0..49 at
|H| = 32 reproduce the C1 DPT pilot's heuristic returns exactly (checked in `crosscheck_c1`).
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
from smart_dice import generate_layout_family

from .env import GOAL_REACHING_REWARDS, Regime, consistency_labels, generate_history
from .heuristics import HEURISTICS
from .manager import ManagerConfig, item_features, load_manager, save_manager, train_manager
from .oracle import SubsetEvaluator, banzhaf_utilities, beam_oracle, greedy_oracle, random_baseline
from .pilot import COUNTS, SETTING_CODE, split_phases
from .planning import evaluate_policy, greedy_policy
from .stats import paired_bootstrap_mean_ci, ratio_of_means_ci, wilcoxon_p

SPLIT_OFFSET = {"train": 400_000, "val": 200_000, "test": 300_000}
HEUR = list(HEURISTICS)


# ----------------------------------------------------------------------------- helpers
def _atomic_pickle(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.to_pickle(obj, tmp)
    os.replace(tmp, path)


def combos(cfg) -> list[tuple[str, float]]:
    return list(product(cfg["settings"], cfg["slip_p"]))


def instances(cfg, split: str) -> list[dict]:
    if split == "train":  # one (setting, p) per training board, balanced cycle; budgets are nested prefixes
        cs = combos(cfg)
        return [{"split": "train", "board": i, "setting": cs[i % len(cs)][0], "p": cs[i % len(cs)][1]}
                for i in range(cfg["n_train_boards"])]
    nb = cfg["n_val_boards"] if split == "val" else cfg["n_test_boards"]
    return [{"split": split, "board": b, "setting": st, "p": p} for b in range(nb) for st, p in combos(cfg)]


def inst_name(j: dict) -> str:
    return f"{j['split']}_{j['setting']}_{j['p']}_{j['board']}"


def build_instance(j: dict, cfg) -> dict:
    """Same construction as pilot.run_board (identical RNG seeding)."""
    n, H, p, setting = cfg["n"], cfg["H"], j["p"], j["setting"]
    seed = SPLIT_OFFSET[j["split"]] + j["board"]
    s, l = COUNTS[n]
    fam = generate_layout_family(n, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    A, Bl = Regime(fam[0], p), Regime(fam[1], p)
    regs = {"S1": [A], "S1-NS": [A, Bl], "S1-REC": [A, Bl, A]}[setting]
    rng = np.random.default_rng([seed, H, int(p * 100), SETTING_CODE[setting]])
    bank = generate_history(regs, split_phases(H, setting), rng)
    return {"seed": seed, "bank": bank, "mem": bank.public(), "current": regs[-1], "n_regs": len(regs)}


_AGENTS: dict = {}


def agent_for(path: str, device: str | None):
    if path not in _AGENTS:
        from .dpt import DPTAgent
        _AGENTS[path] = DPTAgent(path, device=device)
    return _AGENTS[path]


def _set_threads(cfg):
    import torch
    if cfg.get("_worker"):
        torch.set_num_threads(1)


# ----------------------------------------------------------------------------- stage 1: data
def data_job(job: dict) -> dict:
    cfg = job["cfg"]
    _set_threads(cfg)
    n, T = cfg["n"], 4 * cfg["n"]
    inst = build_instance(job, cfg)
    mem, bank, cur = inst["mem"], inst["bank"], inst["current"]
    agent = agent_for(cfg["backbone_path"], cfg.get("device"))
    cands = list(range(len(bank)))
    X = item_features(mem, n, agent)
    valid = consistency_labels(bank, cur)
    out = {**{k: job[k] for k in ("split", "board", "setting", "p")}, "seed": inst["seed"], "X": X,
           "valid": valid, "t": np.asarray(mem["t"]), "old_regime": (bank.regime != inst["n_regs"] - 1).astype(int)}
    ev = SubsetEvaluator(agent, mem, cur.P, T)
    pi_opt, _ = greedy_policy(cur.P, T)
    out["J_opt"] = evaluate_policy(cur.P, pi_opt, T)[0]
    out["J_empty"], out["J_full"] = ev.value(()), ev.value(cands)
    if job["split"] == "train":
        for B in cfg["budgets"]:
            u = banzhaf_utilities(ev, cands, B, cfg["banzhaf_samples"], np.random.default_rng([inst["seed"], B, 11]))
            out[f"u_{B}"] = np.array([u[i] for i in cands], np.float32)
        K = cfg["greedy_steps"]
        _, _, trace = greedy_oracle(ev, cands, K)
        chosen, gains = [], np.full((K, len(cands)), np.nan, np.float32)
        for k, step in enumerate(trace):
            for c, g in step.items():
                gains[k, c] = g
            c_best = max(step.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            chosen.append(c_best)
        out["greedy_chosen"], out["greedy_gains"] = np.array(chosen), gains
        return out
    for B in cfg["budgets"]:
        sel = {h: list(f(mem, cands, B, n=n, p=job["p"], agent=agent)) for h, f in HEURISTICS.items()}
        vf = sorted([c for c in cands if valid[c]], key=lambda i: -int(mem["t"][i]))
        rest = sorted([c for c in cands if not valid[c]], key=lambda i: -int(mem["t"][i]))
        sel["valid_fifo_PRIV"] = (vf + rest)[:B]  # privileged: uses TRUE validity labels
        Js = ev.values([tuple(v) for v in sel.values()])
        for (name, s_), J in zip(sel.items(), Js):
            out[f"J_{name}_B{B}"] = J
            out[f"sel_{name}_B{B}"] = s_
        out[f"J_random_B{B}"] = random_baseline(ev, cands, B, cfg["random_samples"],
                                                np.random.default_rng([inst["seed"], B, 7]))
        if job["split"] == "test":
            J_g, _, _ = greedy_oracle(ev, cands, B)
            J_b, _ = beam_oracle(ev, cands, B, cfg["beam_width"])
            out[f"J_greedy_B{B}"], out[f"J_beam_B{B}"] = J_g, J_b
            out[f"J_star_B{B}"] = max([J_g, J_b] + [out[f"J_{h}_B{B}"] for h in HEUR])
    if job["split"] == "test" and cfg.get("backbone_ns_path"):
        ns = agent_for(cfg["backbone_ns_path"], cfg.get("device"))
        evn = SubsetEvaluator(ns, mem, cur.P, T)
        out["NS_J_empty"], out["NS_J_full"] = evn.value(()), evn.value(cands)
        for B in cfg["budgets"]:
            for h, f in HEURISTICS.items():  # heuristics recomputed with the NS agent where they use it
                out[f"NS_J_{h}_B{B}"] = evn.value(tuple(f(mem, cands, B, n=n, p=job["p"], agent=ns)))
    return out


def _run_data(job):
    return job, data_job(job)


def run_stage_data(cfg, out: Path, workers: int, splits=("train", "val", "test")) -> None:
    d = out / "data"; d.mkdir(parents=True, exist_ok=True)
    jobs = [{**j, "cfg": cfg} for sp in splits for j in instances(cfg, sp)]
    todo = [j for j in jobs if not (d / f"{inst_name(j)}.pkl").exists()]
    print(f"[c3 data] {len(jobs) - len(todo)} of {len(jobs)} instances done; running {len(todo)}", flush=True)
    t0 = time.time()
    done = 0
    if workers > 1 and todo:
        wcfg = {**cfg, "_worker": True}
        with mp.get_context("spawn").Pool(workers) as pool:
            for j, res in pool.imap_unordered(_run_data, [{**j, "cfg": wcfg} for j in todo], chunksize=1):
                _atomic_pickle(res, d / f"{inst_name(j)}.pkl"); done += 1
                if done % 50 == 0:
                    print(f"[c3 data] {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for j in todo:
            _atomic_pickle(data_job(j), d / f"{inst_name(j)}.pkl"); done += 1
            if done % 50 == 0:
                print(f"[c3 data] {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def load_split(cfg, out: Path, split: str) -> list[dict]:
    return [pd.read_pickle(out / "data" / f"{inst_name(j)}.pkl") for j in instances(cfg, split)]


# ----------------------------------------------------------------------------- stage 2/3: training
def model_name(variant: str, n_util: int | None, seed: int, lambda_v: float | None = None, tag: str = "") -> str:
    lv = "" if lambda_v is None else f"_lv{lambda_v:g}"
    nu = "" if n_util is None else f"_n{n_util}"
    return f"{tag}{variant}{nu}{lv}_s{seed}"


def train_one(cfg, out: Path, train: list[dict], variant: str, n_util: int, seed: int, lambda_v: float,
              tag: str = "") -> Path:
    mdir = out / "models"; mdir.mkdir(parents=True, exist_ok=True)
    name = model_name(variant, None if variant == "V" else n_util, seed, None if variant == "U" else lambda_v, tag)
    path = mdir / f"{name}.pt"
    if path.exists():
        return path
    mc = ManagerConfig(variant=variant, n_utility_boards=n_util, lambda_v=lambda_v, seed=seed,
                       steps=cfg["manager_steps"], budgets=tuple(cfg["budgets"]), max_greedy_steps=cfg["greedy_steps"])
    t0 = time.time()
    sd, log = train_manager(mc, train[:n_util], train, device="cpu")
    save_manager(path, mc, train[0]["X"].shape[1], sd, log)
    print(f"[c3 train] {name} {time.time() - t0:.0f}s final {log[-1]}", flush=True)
    return path


# ----------------------------------------------------------------------------- stage 4: evaluation
def eval_methods(models: dict[str, tuple[Path, str, float]], X, t, B) -> dict[str, list[int]]:
    """models: method name -> (model path, rule, lambda_p)."""
    out = {}
    for name, (path, rule, lp) in models.items():
        out[name] = load_cached(path).select(X, t, B, rule=rule, lambda_p=lp)
    return out


_MODELS: dict = {}


def load_cached(path: Path):
    k = str(path)
    if k not in _MODELS:
        _MODELS[k] = load_manager(path)
    return _MODELS[k]


def eval_job(job: dict) -> dict:
    cfg, models = job["cfg"], job["models"]
    _set_threads(cfg)
    d = pd.read_pickle(Path(job["out"]) / "data" / f"{inst_name(job)}.pkl")
    inst = build_instance(job, cfg)
    T = 4 * cfg["n"]
    ev = SubsetEvaluator(agent_for(cfg["backbone_path"], cfg.get("device")), inst["mem"], inst["current"].P, T)
    evn = None
    if job["split"] == "test" and cfg.get("backbone_ns_path"):
        evn = SubsetEvaluator(agent_for(cfg["backbone_ns_path"], cfg.get("device")), inst["mem"], inst["current"].P, T)
    res = {}
    for B in cfg["budgets"]:
        sels = eval_methods(models, d["X"], d["t"], B)
        Js = ev.values([tuple(s) for s in sels.values()])
        for (name, s_), J in zip(sels.items(), Js):
            res[(name, B)] = {"J": J, "stale_frac": float(np.mean(1 - d["valid"][s_])),
                              "J_NS": evn.values([tuple(s_)])[0] if evn is not None else np.nan}
    return res


def _run_eval(job):
    return job, eval_job(job)


def run_stage_eval(cfg, out: Path, models: dict, workers: int, splits=("val", "test"), tag: str = "eval") -> pd.DataFrame:
    """Per-instance shards keyed by method; only missing (instance, method) pairs are computed."""
    d = out / tag; d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sp in splits:
        for j in instances(cfg, sp):
            f = d / f"{inst_name(j)}.pkl"
            have = pd.read_pickle(f) if f.exists() else {}
            missing = {m: v for m, v in models.items() if all((m, B) not in have for B in cfg["budgets"])}
            if missing:
                jobs.append({**j, "cfg": cfg, "models": missing, "out": str(out)})
    print(f"[c3 {tag}] {len(jobs)} instances need {sum(len(j['models']) for j in jobs)} method evaluations", flush=True)

    def save(j, res):
        f = d / f"{inst_name(j)}.pkl"
        have = pd.read_pickle(f) if f.exists() else {}
        have.update(res)
        _atomic_pickle(have, f)

    if workers > 1 and jobs:
        wjobs = [{**j, "cfg": {**cfg, "_worker": True}} for j in jobs]
        with mp.get_context("spawn").Pool(workers) as pool:
            for j, res in pool.imap_unordered(_run_eval, wjobs, chunksize=1):
                save(j, res)
    else:
        for j in jobs:
            save(j, eval_job(j))
    rows = []
    for sp in splits:
        for j in instances(cfg, sp):
            have = pd.read_pickle(d / f"{inst_name(j)}.pkl")
            for (m, B), v in have.items():
                if m in models:
                    rows.append({**{k: j[k] for k in ("split", "board", "setting", "p")}, "method": m, "B": B, **v})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- orchestration
def run_c3(cfg: dict, out: Path, workers: int = 1) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "c3_config_used.json").write_text(json.dumps(cfg, indent=2, default=str))
    timings = {}

    def stage(name, fn):
        t = time.time(); r = fn(); timings[name] = round(time.time() - t, 1)
        print(f"[c3] stage {name}: {timings[name]} s", flush=True)
        return r

    stage("data", lambda: run_stage_data(cfg, out, workers))
    train = load_split(cfg, out, "train")
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    # --- tuning on validation boards only
    tn = cfg["tune_n_utility"]
    tune_models = {"U": (train_one(cfg, out, train, "U", tn, 0, 0.0, tag="tune_"), "greedy", 0.0)}
    for lv in cfg["tune_lambda_v"]:
        tune_models[f"UV_lv{lv:g}"] = (train_one(cfg, out, train, "UV", tn, 0, lv, tag="tune_"), "greedy", 0.0)
    val = stage("tune_eval_lv", lambda: run_stage_eval(cfg, out, {f"tune_{k}": v for k, v in tune_models.items()},
                                                         workers, splits=("val",), tag="eval"))
    mean_lv = {lv: val[val.method == f"tune_UV_lv{lv:g}"].J.mean() for lv in cfg["tune_lambda_v"]}
    lam_v = max(cfg["tune_lambda_v"], key=lambda lv: (round(mean_lv[lv], 9), -lv))
    pen_models = {f"tune_UVpen_lp{lp:g}": (tune_models[f"UV_lv{lam_v:g}"][0], "greedy_pen", lp) for lp in cfg["tune_lambda_p"]}
    valp = stage("tune_eval_lp", lambda: run_stage_eval(cfg, out, pen_models, workers, splits=("val",), tag="eval"))
    mean_lp = {lp: valp[valp.method == f"tune_UVpen_lp{lp:g}"].J.mean() for lp in cfg["tune_lambda_p"]}
    lam_p = max(cfg["tune_lambda_p"], key=lambda lp: (round(mean_lp[lp], 9), -lp))
    tuning = {"lambda_v_star": lam_v, "val_mean_J_by_lambda_v": mean_lv,
              "lambda_p_star": lam_p, "val_mean_J_by_lambda_p": mean_lp,
              "val_mean_J_U_tune": float(val[val.method == "tune_U"].J.mean())}
    (out / "tuning.json").write_text(json.dumps(tuning, indent=2))
    print("[c3] tuning:", tuning, flush=True)

    # --- final managers
    models = {}
    def _train_all():
        for seed in cfg["manager_seeds"]:
            for nu in cfg["utility_budgets"]:
                pu = train_one(cfg, out, train, "U", nu, seed, 0.0)
                puv = train_one(cfg, out, train, "UV", nu, seed, lam_v)
                models[f"U_n{nu}_s{seed}"] = (pu, "greedy", 0.0)
                models[f"UV_n{nu}_s{seed}"] = (puv, "greedy", 0.0)
                models[f"UVpen_n{nu}_s{seed}"] = (puv, "greedy_pen", lam_p)
            pv = train_one(cfg, out, train, "V", len(train), seed, 1.0)
            models[f"V_s{seed}"] = (pv, "validity", 0.0)
    stage("train", _train_all)
    res = stage("eval", lambda: run_stage_eval(cfg, out, models, workers, splits=("val", "test"), tag="eval"))
    res.to_csv(out / "c3_manager_returns.csv.gz", index=False)
    tables = stage("summarize", lambda: summarize_c3(cfg, out))
    (out / "c3_timing.json").write_text(json.dumps(timings, indent=2))
    return tables


# ----------------------------------------------------------------------------- stage 5: analysis
def long_table(cfg, out: Path) -> pd.DataFrame:
    """One row per (test or val instance, B, method) with J; includes baselines from the data stage."""
    res = pd.read_csv(out / "c3_manager_returns.csv.gz")
    res = res[~res.method.str.startswith("tune_")]
    res["family"] = res.method.str.replace(r"_s\d+$", "", regex=True)
    res["mseed"] = res.method.str.extract(r"_s(\d+)$").astype(int)
    rows = []
    for sp in ("val", "test"):
        for d in load_split(cfg, out, sp):
            for B in cfg["budgets"]:
                base = {k: d[k] for k in ("split", "board", "setting", "p")}
                base["B"] = B
                for m in HEUR + ["random", "valid_fifo_PRIV"]:
                    rows.append({**base, "family": m, "mseed": -1, "J": d[f"J_{m}_B{B}"],
                                 "stale_frac": np.nan if m == "random" else float(np.mean(1 - d["valid"][d[f"sel_{m}_B{B}"]])),
                                 "J_NS": d.get(f"NS_J_{m}_B{B}", np.nan)})
                rows.append({**base, "family": "full_history_NOBUDGET", "mseed": -1, "J": d["J_full"],
                             "stale_frac": float(np.mean(1 - d["valid"])), "J_NS": d.get("NS_J_full", np.nan)})
                if sp == "test":
                    rows.append({**base, "family": "oracle", "mseed": -1, "J": d[f"J_star_B{B}"], "stale_frac": np.nan,
                                 "J_NS": np.nan})
    base = pd.DataFrame(rows)
    keep = ["split", "board", "setting", "p", "B", "family", "mseed", "J", "stale_frac", "J_NS"]
    return pd.concat([base[keep], res[keep]], ignore_index=True)


def _h_star(L: pd.DataFrame) -> dict:
    v = L[(L.split == "val") & L.family.isin(HEUR)]
    m = v.groupby(["setting", "p", "B", "family"]).J.mean().reset_index()
    return {(r.setting, r.p, r.B): r.family for r in m.loc[m.groupby(["setting", "p", "B"]).J.idxmax()].itertuples()}


def kappa_frame(L: pd.DataFrame, families: list[str], by: list[str]) -> pd.DataFrame:
    """kappa_m = mean(J_m - J_h*) / mean(J* - J_h*); board-level paired bootstrap (combos pooled per board).
    Manager J is first averaged over manager seeds (per instance)."""
    hs = _h_star(L)
    T = L[L.split == "test"]
    J = T.groupby(["board", "setting", "p", "B", "family"]).J.mean().unstack("family")
    J["h_star"] = [J.loc[i, hs[(i[1], i[2], i[3])]] for i in J.index]
    J = J.reset_index()
    out = []
    groups = [((), J)] if not by else J.groupby(by)
    for key, g in groups:
        pb = g.groupby("board")
        den = (pb.oracle.mean() - pb.h_star.mean()).to_numpy()
        for f in families:
            if f not in g:
                continue
            num = (pb[f].mean() - pb.h_star.mean()).to_numpy()
            k, lo, hi = ratio_of_means_ci(num, den)
            dJ, dlo, dhi = paired_bootstrap_mean_ci(num)
            key_t = key if isinstance(key, tuple) else (key,)
            out.append({**dict(zip(by, key_t)), "family": f, "n_boards": len(num), "J_mean": float(pb[f].mean().mean()),
                        "J_hstar": float(pb.h_star.mean().mean()), "J_oracle": float(pb.oracle.mean().mean()),
                        "kappa": k, "kappa_lo": lo, "kappa_hi": hi, "dJ_vs_hstar": dJ, "dJ_lo": dlo, "dJ_hi": dhi,
                        "wilcoxon_p_vs_hstar": wilcoxon_p(pb[f].mean(), pb.h_star.mean())})
    return pd.DataFrame(out)


def paired_diff(L: pd.DataFrame, a: str, b: str, by: list[str]) -> pd.DataFrame:
    """Difference a - b in kappa and in J (board-level bootstrap, seeds averaged)."""
    hs = _h_star(L)
    T = L[L.split == "test"]
    J = T.groupby(["board", "setting", "p", "B", "family"]).J.mean().unstack("family")
    J["h_star"] = [J.loc[i, hs[(i[1], i[2], i[3])]] for i in J.index]
    J = J.reset_index()
    out = []
    for key, g in (J.groupby(by) if by else [((), J)]):
        pb = g.groupby("board")
        den = (pb.oracle.mean() - pb.h_star.mean()).to_numpy()
        da = (pb[a].mean() - pb[b].mean()).to_numpy()
        dk, klo, khi = ratio_of_means_ci(da, den)
        dJ, lo, hi = paired_bootstrap_mean_ci(da)
        key_t = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, key_t)), "a": a, "b": b, "n_boards": len(da), "d_kappa": dk, "d_kappa_lo": klo,
                    "d_kappa_hi": khi, "dJ": dJ, "dJ_lo": lo, "dJ_hi": hi, "wilcoxon_p": wilcoxon_p(pb[a].mean(), pb[b].mean())})
    return pd.DataFrame(out)


def summarize_c3(cfg, out: Path) -> dict:
    L = long_table(cfg, out)
    L.to_csv(out / "c3_long.csv.gz", index=False)
    nus = cfg["utility_budgets"]
    fams = (HEUR + ["random", "valid_fifo_PRIV"] + [f"{v}_n{n}" for v in ("U", "UV", "UVpen") for n in nus] + ["V"])
    main = kappa_frame(L, fams, ["B"])
    by_setting = kappa_frame(L, fams, ["B", "setting"])
    by_p = kappa_frame(L, fams, ["B", "p"])
    pe = pd.concat([paired_diff(L, f"UV_n{n}", f"U_n{n}", ["B"]).assign(n_utility=n) for n in nus], ignore_index=True)
    pe_set = pd.concat([paired_diff(L, f"UV_n{n}", f"U_n{n}", ["B", "setting"]).assign(n_utility=n) for n in nus],
                       ignore_index=True)
    other = pd.concat([paired_diff(L, f"UVpen_n{n}", f"U_n{n}", ["B"]).assign(n_utility=n) for n in nus]
                      + [paired_diff(L, f"U_n{n}", "V", ["B"]).assign(n_utility=n) for n in nus], ignore_index=True)
    # per manager seed (variability of the manager training)
    seed_rows = []
    T = L[L.split == "test"]
    for s in cfg["manager_seeds"]:
        Ls = pd.concat([L[L.mseed == -1], L[L.mseed == s]])
        k = kappa_frame(Ls, [f"{v}_n{n}" for v in ("U", "UV") for n in nus] + ["V"], ["B"])
        seed_rows.append(k.assign(manager_seed=s))
    per_seed = pd.concat(seed_rows, ignore_index=True)
    # DPT-NS backbone (no manager retraining): raw J with the non-stationary backbone
    ns = (T[T.J_NS.notna()].groupby(["B", "family"]).J_NS.mean().reset_index()
          .merge(T.groupby(["B", "family"]).J.mean().reset_index(), on=["B", "family"]))
    tables = {"c3_kappa": main, "c3_kappa_by_setting": by_setting, "c3_kappa_by_p": by_p,
              "c3_PE3_UV_minus_U": pe, "c3_PE3_by_setting": pe_set, "c3_other_contrasts": other,
              "c3_kappa_per_manager_seed": per_seed, "c3_backbone_NS": ns}
    for k, v in tables.items():
        v.to_csv(out / f"{k}.csv", index=False)
    try:
        from .figures import c3_figures
        c3_figures(out, tables, cfg)
    except Exception as e:  # figures must never block the numbers
        print("[c3] figure error:", repr(e), flush=True)
    return tables


def crosscheck_c1(cfg, out: Path, c1_shards: Path) -> pd.DataFrame:
    """Test boards shared with the C1 DPT pilot (same seeds, |H| = 32): heuristic, empty and full-history
    returns must be identical."""
    rows = []
    for d in load_split(cfg, out, "test"):
        f = c1_shards / f"{cfg['n']}_{d['p']}_{d['setting']}_test_{d['board']}.pkl"
        if not f.exists():
            continue
        c1 = [r for r in pd.read_pickle(f)[0] if r["H"] == cfg["H"]]
        for r in c1:
            B = r["B"]
            if B not in cfg["budgets"]:
                continue
            for h in HEUR:
                rows.append({"board": d["board"], "setting": d["setting"], "p": d["p"], "B": B, "what": h,
                             "c3": d[f"J_{h}_B{B}"], "c1": r[f"J_{h}"]})
            rows.append({"board": d["board"], "setting": d["setting"], "p": d["p"], "B": B, "what": "full",
                         "c3": d["J_full"], "c1": r["J_full_history"]})
    df = pd.DataFrame(rows)
    if len(df):
        df["absdiff"] = (df.c3 - df.c1).abs()
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
