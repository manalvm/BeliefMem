"""Phase 2 / experiment E0: non-neural oracle-gap pilot with the InferredBoardPlanner agent.

For every (setting, p, |H|, B, board) it records exact expected returns (no Monte-Carlo) of:
optimal play, empty memory, full history, random-B (mean of samples), every heuristic, and the
oracles (exact enumeration when |H| is small; greedy and beam always). Mixed-regime settings
also record the C2 decomposition per heuristic and per-item labels (consistency, provenance,
Banzhaf signed utility) for the H2c analysis. Results: one row per (board, condition, method).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from smart_dice import generate_layout_family

from .agents import BayesPlanner
from .analysis import c2_decomposition
from .env import GOAL_REACHING_REWARDS, Regime, consistency_labels, generate_history
from .heuristics import HEURISTICS
from .oracle import (SubsetEvaluator, banzhaf_utilities, beam_oracle, exact_oracle, greedy_oracle,
                     random_baseline)
from .planning import evaluate_policy, greedy_policy

COUNTS = {30: (3, 3), 50: (5, 5), 100: (8, 8)}
SPLIT_OFFSET = {"val": 200_000, "test": 300_000}
SETTING_CODE = {"S1": 1, "S1-NS": 2, "S1-REC": 3}  # fixed ints (Python str hash is salted per process)  # disjoint board-seed ranges ("train" = 100_000 reserved)


def split_phases(H: int, setting: str) -> list[int]:
    if setting == "S1":
        return [H]
    if setting == "S1-NS":
        return [H // 2, H - H // 2]
    if setting == "S1-REC":
        a = H // 3
        return [a, a, H - 2 * a]
    raise ValueError(setting)


_AGENT_CACHE: dict = {}


def make_agent(cfg: dict, n: int, n_jumps: int, p: float):
    """'bayes' (default): BayesPlanner information-reference agent; 'dpt': frozen DPT checkpoint."""
    kind = cfg.get("agent", "bayes")
    if kind == "bayes":
        return BayesPlanner(n, n_jumps, p)
    if kind == "dpt":
        from .dpt import DPTAgent
        ck = cfg["dpt_ckpt"]
        if ck not in _AGENT_CACHE:
            _AGENT_CACHE[ck] = DPTAgent(ck, device=cfg.get("device"))
        return _AGENT_CACHE[ck]
    raise ValueError(kind)


def run_board(job: dict) -> tuple[list[dict], list[dict]]:
    n, p, setting, split, b_idx = job["n"], job["p"], job["setting"], job["split"], job["board"]
    cfg = job["cfg"]
    seed = SPLIT_OFFSET[split] + b_idx
    s, l = COUNTS[n]
    fam = generate_layout_family(n, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    A, Bl = Regime(fam[0], p), Regime(fam[1], p)
    T = 4 * n
    rows, items = [], []
    for H in cfg["history_sizes"]:
        phases = split_phases(H, setting)
        regs = {"S1": [A], "S1-NS": [A, Bl], "S1-REC": [A, Bl, A]}[setting]
        current = regs[-1]
        rng = np.random.default_rng([seed, H, int(p * 100), SETTING_CODE[setting]])
        bank = generate_history(regs, phases, rng)
        mem = bank.public()
        cands = list(range(len(bank)))
        agent = make_agent(cfg, n, s + l, p)
        ev = SubsetEvaluator(agent, mem, current.P, T)
        valid = consistency_labels(bank, current)
        pi_opt, _ = greedy_policy(current.P, T)
        J_opt = evaluate_policy(current.P, pi_opt, T)[0]
        base = {"agent": cfg.get("agent", "bayes"), "n": n, "p": p, "setting": setting, "split": split,
                "board": b_idx, "board_seed": seed, "H": H,
                "consistent_fraction_H": float(valid.mean())}
        for B in cfg["budgets"]:
            if B >= H:
                continue
            row0 = {**base, "B": B, "J_opt": J_opt, "J_empty": ev.value(()), "J_full_history": ev.value(cands)}
            t0 = time.time()
            row0["J_random"] = random_baseline(ev, cands, B, cfg["random_samples"],
                                               np.random.default_rng([seed, H, B, 7]))
            res = {}
            for name, h in HEURISTICS.items():
                sel = h(mem, cands, B, n=n, p=p, agent=agent)
                res[name] = (ev.value(sel), sel)
            J_g, S_g, _ = greedy_oracle(ev, cands, B)
            J_b, S_b = beam_oracle(ev, cands, B, cfg["beam_width"])
            row0["J_greedy_oracle"], row0["J_beam_oracle"] = J_g, J_b
            max_B = cfg["exact_max_B"] if p == 0 else cfg.get("exact_max_B_slip", cfg["exact_max_B"])
            if H <= cfg["exact_max_H"] and B <= max_B:
                J_e, S_e = exact_oracle(ev, cands, B)
                row0["J_exact_oracle"] = J_e
                row0["exact_oracle_size"] = len(S_e)
            else:
                row0["J_exact_oracle"] = np.nan
                row0["exact_oracle_size"] = np.nan
            J_star = row0["J_exact_oracle"] if not np.isnan(row0["J_exact_oracle"]) else max(J_g, J_b)
            row0["J_oracle_used"] = J_star
            row0["oracle_kind"] = "exact" if not np.isnan(row0["J_exact_oracle"]) else "greedy/beam"
            for name, (J, sel) in res.items():
                row0[f"J_{name}"] = J
                if setting != "S1":
                    dec = c2_decomposition(ev, list(sel), cands, valid, mem["t"], B, J_star, bank.regime,
                                           recurring=(setting == "S1-REC"))
                    for k, v in dec.items():
                        row0[f"{name}__{k}"] = v
            row0["seconds"] = time.time() - t0
            rows.append(row0)
            # per-item labels for H2c (small histories only)
            if H <= cfg["exact_max_H"] and B in cfg["banzhaf_budgets"]:
                u = banzhaf_utilities(ev, cands, B, cfg["banzhaf_samples"], np.random.default_rng([seed, H, B, 11]))
                for i in cands:
                    items.append({**base, "B": B, "item": i, "s": int(mem["s"][i]), "a": int(mem["a"][i]),
                                  "s2": int(mem["s2"][i]), "t": int(mem["t"][i]), "consistent": int(valid[i]),
                                  "old_regime": int(bank.regime[i] != len(regs) - 1), "utility": u[i]})
    return rows, items


def _run_job(job: dict):
    return job, run_board(job)


def _job_name(j: dict) -> str:
    return f"{j['n']}_{j['p']}_{j['setting']}_{j['split']}_{j['board']}"


def run_pilot(cfg: dict, out_dir: Path, workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumable: every finished (board, setting, p) job is saved immediately to
    out_dir/shards/<job>.pkl; re-running skips finished jobs (safe after a Kaggle disconnect)."""
    jobs = [{"n": n, "p": p, "setting": st, "split": sp, "board": b, "cfg": cfg}
            for n in cfg["board_sizes"] for p in cfg["slip_p"] for st in cfg["settings"]
            for sp, nb in (("val", cfg["n_val_boards"]), ("test", cfg["n_test_boards"])) for b in range(nb)]
    shards = out_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (shards / f"{_job_name(j)}.pkl").exists()]
    print(f"[pilot] {len(jobs) - len(todo)} of {len(jobs)} jobs already done; running {len(todo)}", flush=True)
    t0 = time.time()

    def save(job, res):
        tmp = shards / f"{_job_name(job)}.pkl.tmp"
        pd.to_pickle(res, tmp)
        tmp.replace(shards / f"{_job_name(job)}.pkl")
        print(f"[pilot] done {_job_name(job)} ({time.time() - t0:.0f}s)", flush=True)

    if workers > 1 and todo:
        with mp.get_context("spawn").Pool(workers) as pool:
            # unordered: a slow board must not hold back saving the boards that already finished
            for job, res in pool.imap_unordered(_run_job, todo, chunksize=1):
                save(job, res)
    else:
        for job in todo:
            save(job, run_board(job))
    results = [pd.read_pickle(shards / f"{_job_name(j)}.pkl") for j in jobs]
    rows = pd.DataFrame([r for rs, _ in results for r in rs])
    items = pd.DataFrame([i for _, its in results for i in its])
    rows.to_csv(out_dir / "pilot_rows.csv.gz", index=False, compression="gzip")
    items.to_csv(out_dir / "pilot_items.csv.gz", index=False, compression="gzip")
    (out_dir / "timing.txt").write_text(f"{len(jobs)} jobs ({len(todo)} run now), {time.time() - t0:.1f} s wall, "
                                        f"{workers} workers\n")
    return rows, items
