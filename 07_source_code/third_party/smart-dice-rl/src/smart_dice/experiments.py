"""Experiment orchestration: builds RunSpecs from YAML configs, runs them (in parallel), and saves
all artifacts. Directory layout (static and dynamic never mixed):

results/
  boards/                         board JSONs (static + every dynamic layout)
  static/N{N}/{algo}/seed{s}/     episodes.csv.gz, evaluations.csv.gz, transitions.csv.gz, q_table.npy,
                                  policy.csv, run_config.yaml
  static/references.csv           BFS / VI references
  static/random_baseline.csv
  static/summary_runs.csv, static/summary_aggregate.csv
  dynamic/N{N}/{condition}/{algo}/seed{s}/   same files + layout_changes.csv, q_end_layout*.npy
  dynamic/references.csv, dynamic/random_baseline.csv
  dynamic/change_metrics.csv, dynamic/change_aggregate.csv, dynamic/segment_summary.csv
  case_study_misaligned/...
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .agents import RandomAgent
from .agents.base import AgentConfig
from .board import REQUIRED_CONFIGS, BoardSpec
from .board_generator import GeneratorOptions, generate_board, generate_layout_family
from .evaluation.metrics import (ConvergenceCriterion, aggregate, dynamic_change_metrics, static_run_summary)
from .rewards import RewardConfig
from .rules import GameRules
from .training import RunSpec, compute_references, evaluate_policy, run_training

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


# ------------------------------------------------------------------ config loading
def load_configs(config_dir: str | Path = CONFIG_DIR) -> dict[str, Any]:
    d = Path(config_dir)
    return {name: yaml.safe_load((d / f"{name}.yaml").read_text()) for name in ("boards", "algorithms", "experiments")}


def generator_options(cfg) -> GeneratorOptions:
    g = cfg["boards"]["generator"]
    return GeneratorOptions(max_attempts=g["max_attempts"], max_jump_retries=g["max_jump_retries"],
                            require_goal_aligned=g["require_goal_aligned"], alignment_gamma=g["alignment_gamma"])


def rules_rewards(cfg) -> tuple[GameRules, RewardConfig]:
    return GameRules.from_dict(cfg["experiments"]["rules"]), RewardConfig.from_dict(cfg["experiments"]["rewards"])


def agent_config(cfg, mode: str, n: int) -> AgentConfig:
    a = cfg["algorithms"]
    return AgentConfig(**a["defaults"], epsilon_decay=float(a["epsilon_decay"][mode][n]))


def _check_required(n: int, s: int, l: int) -> None:
    if REQUIRED_CONFIGS.get(n) != (s, l):
        raise ValueError(f"board config N={n}, snakes={s}, ladders={l} is not one of the required "
                         f"configurations {REQUIRED_CONFIGS}")


def static_boards(cfg) -> list[BoardSpec]:
    rules, rewards = rules_rewards(cfg)
    out = []
    for b in cfg["boards"]["static_boards"]:
        _check_required(b["board_size"], b["snakes"], b["ladders"])
        out.append(generate_board(b["board_size"], b["snakes"], b["ladders"], b["seed"], rules, rewards,
                                  generator_options(cfg)))
    return out


def dynamic_families(cfg) -> dict[int, list[BoardSpec]]:
    rules, rewards = rules_rewards(cfg)
    out = {}
    for b in cfg["boards"]["dynamic_layouts"]:
        _check_required(b["board_size"], b["snakes"], b["ladders"])
        out[b["board_size"]] = generate_layout_family(b["board_size"], b["snakes"], b["ladders"], b["seeds"],
                                                      rules, rewards, generator_options(cfg))
    return out


# ------------------------------------------------------------------ saving
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_run(res, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res.logger.save(out_dir)
    np.save(out_dir / "q_table.npy", res.agent.q)
    for name, q in res.q_snapshots.items():
        np.save(out_dir / f"q_{name}.npy", q)
    q = res.agent.q
    pol = pd.DataFrame({"state": np.arange(1, q.shape[0] + 1), "greedy_action": res.agent.greedy_policy(),
                        **{f"q_a{a}": q[:, a - 1] for a in range(1, 7)}})
    pol.to_csv(out_dir / "policy.csv", index=False)
    s = res.spec
    meta = {"run_id": s.run_id, "algorithm": s.algorithm, "seed": s.seed, "condition": s.condition, "mode": s.mode,
            "layouts": [b.board_id for b in s.layouts], "segment_lengths": s.segment_lengths,
            "agent_config": s.agent_config.to_dict(), "rules": s.rules.to_dict(), "rewards": s.rewards.to_dict(),
            "eval_interval": s.eval_interval, "n_eval_episodes": s.n_eval_episodes,
            "log_transitions": s.log_transitions, "change_steps": s.change_steps,
            "q_table_index_convention": "row = state - 1, column = dice value - 1"}
    (out_dir / "run_config.yaml").write_text(yaml.safe_dump(_jsonable(meta), sort_keys=False))


def _worker(args):
    spec, out_dir = args
    t0 = time.time()
    res = run_training(spec)
    save_run(res, Path(out_dir))
    return {"run_id": spec.run_id, "seconds": time.time() - t0, "out_dir": str(out_dir)}


def run_specs(jobs: list[tuple[RunSpec, Path]], workers: int) -> list[dict]:
    if workers <= 1:
        return [_worker(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return list(pool.imap_unordered(_worker, jobs))


def random_baseline(boards: list[BoardSpec], rules, rewards, n_episodes: int, gamma: float, seed: int = 0):
    rows = []
    for b in boards:
        ag = RandomAgent(b.board_size, seed=seed)
        summ = evaluate_policy(ag, b, rules, rewards, n_episodes, np.random.default_rng(seed), gamma)
        rows.append({"board_id": b.board_id, "board_size": b.board_size, "layout_version": b.layout_version,
                     "policy": "random", **summ.as_row()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ static
def run_static(cfg, results_dir: Path, sizes: list[int] | None = None, seeds: list[int] | None = None,
               workers: int | None = None) -> pd.DataFrame:
    ex = cfg["experiments"]
    rules, rewards = rules_rewards(cfg)
    seeds = seeds if seeds is not None else ex["seeds"]
    workers = workers or ex["workers"]
    boards = [b for b in static_boards(cfg) if sizes is None or b.board_size in sizes]
    root = results_dir / "static"
    jobs = []
    for b in boards:
        b.save_json(results_dir / "boards" / f"static_{b.board_id}.json")
        n = b.board_size
        for algo in cfg["algorithms"]["algorithms"]:
            for seed in seeds:
                spec = RunSpec(run_id=f"static_N{n}_{algo}_seed{seed}", algorithm=algo, seed=seed, condition="static",
                               layouts=[b], segment_lengths=[ex["static"]["episodes"][n]],
                               agent_config=agent_config(cfg, "static", n), rules=rules, rewards=rewards,
                               eval_interval=ex["static"]["eval_interval"][n],
                               n_eval_episodes=ex["evaluation"]["n_eval_episodes"],
                               log_transitions=ex["logging"]["log_transitions"])
                jobs.append((spec, root / f"N{n}" / algo / f"seed{seed}"))
    timing = run_specs(jobs, workers)
    gamma = cfg["algorithms"]["defaults"]["gamma"]
    pd.concat([compute_references([b], rules, rewards, gamma) for b in boards]).to_csv(root / "references.csv",
                                                                                         index=False)
    random_baseline(boards, rules, rewards, ex["evaluation"]["n_random_baseline_episodes"], gamma).to_csv(
        root / "random_baseline.csv", index=False)
    pd.DataFrame(timing).to_csv(root / "timing.csv", index=False)
    return summarize_static(cfg, results_dir)


def summarize_static(cfg, results_dir: Path) -> pd.DataFrame:
    root = results_dir / "static"
    c = cfg["experiments"]["evaluation"]["convergence"]
    crit = ConvergenceCriterion(c["consecutive"], c["reward_tolerance"])
    rows = []
    for ep_path in sorted(root.glob("N*/*/seed*/episodes.csv.gz")):
        ep = pd.read_csv(ep_path)
        ev = pd.read_csv(ep_path.parent / "evaluations.csv.gz")
        rows.append({"board_size": int(ep.board_size.iloc[0]), "algorithm": ep.algorithm.iloc[0],
                     "seed": int(ep.seed.iloc[0]), "board_id": ep.board_id.iloc[0], "mode": "static",
                     **static_run_summary(ep, ev, crit=crit)})
    runs = pd.DataFrame(rows).sort_values(["board_size", "algorithm", "seed"])
    runs.to_csv(root / "summary_runs.csv", index=False)
    value_cols = [c for c in runs.columns if c not in ("board_size", "algorithm", "seed", "board_id", "mode")]
    agg = aggregate(runs, ["board_size", "algorithm"], value_cols)
    agg.to_csv(root / "summary_aggregate.csv", index=False)
    return agg


# ------------------------------------------------------------------ dynamic
def run_dynamic(cfg, results_dir: Path, sizes: list[int] | None = None, seeds: list[int] | None = None,
                workers: int | None = None, conditions: list[str] | None = None) -> pd.DataFrame:
    ex = cfg["experiments"]
    rules, rewards = rules_rewards(cfg)
    seeds = seeds if seeds is not None else ex["seeds"]
    workers = workers or ex["workers"]
    conditions = conditions or ex["dynamic"]["conditions"]
    fams = {n: f for n, f in dynamic_families(cfg).items() if sizes is None or n in sizes}
    root = results_dir / "dynamic"
    jobs = []
    for n, fam in fams.items():
        for b in fam:
            b.save_json(results_dir / "boards" / f"dynamic_N{n}_layout{b.layout_version}_{b.board_id}.json")
        seg = ex["dynamic"]["segment_episodes"][n]
        for cond in conditions:
            for algo in cfg["algorithms"]["algorithms"]:
                for seed in seeds:
                    spec = RunSpec(run_id=f"dynamic_N{n}_{cond}_{algo}_seed{seed}", algorithm=algo, seed=seed,
                                   condition=cond, layouts=fam, segment_lengths=[seg] * len(fam),
                                   agent_config=agent_config(cfg, "dynamic", n), rules=rules, rewards=rewards,
                                   eval_interval=ex["dynamic"]["eval_interval"][n],
                                   n_eval_episodes=ex["evaluation"]["n_eval_episodes"],
                                   log_transitions=ex["logging"]["log_transitions"])
                    jobs.append((spec, root / f"N{n}" / cond / algo / f"seed{seed}"))
    st = ex["dynamic"].get("step_boundary_test", {})
    if st.get("enabled") and (sizes is None or st["board_size"] in sizes):
        n = st["board_size"]
        fam = dynamic_families(cfg)[n]
        for algo in cfg["algorithms"]["algorithms"]:
            for seed in seeds:
                spec = RunSpec(run_id=f"dynamic_N{n}_continual_step_{algo}_seed{seed}", algorithm=algo, seed=seed,
                               condition="continual_step", layouts=fam, segment_lengths=[st["total_episodes"]],
                               change_steps=st["change_steps"], agent_config=agent_config(cfg, "dynamic", n),
                               rules=rules, rewards=rewards, eval_interval=st["eval_interval"],
                               n_eval_episodes=ex["evaluation"]["n_eval_episodes"],
                               log_transitions=ex["logging"]["log_transitions"])
                jobs.append((spec, root / f"N{n}" / "continual_step" / algo / f"seed{seed}"))
    timing = run_specs(jobs, workers)
    gamma = cfg["algorithms"]["defaults"]["gamma"]
    all_layouts = [b for fam in fams.values() for b in fam]
    pd.concat([compute_references(f, rules, rewards, gamma) for f in fams.values()]).to_csv(
        root / "references.csv", index=False)
    random_baseline(all_layouts, rules, rewards, ex["evaluation"]["n_random_baseline_episodes"], gamma).to_csv(
        root / "random_baseline.csv", index=False)
    pd.DataFrame(timing).to_csv(root / "timing.csv", index=False)
    return summarize_dynamic(cfg, results_dir)


def summarize_dynamic(cfg, results_dir: Path) -> pd.DataFrame:
    root = results_dir / "dynamic"
    r = cfg["experiments"]["evaluation"]["recovery"]
    crit = ConvergenceCriterion(r["consecutive"], r["reward_tolerance"])
    rows, seg_rows = [], []
    for ch_path in sorted(root.glob("N*/*/*/seed*/layout_changes.csv")):
        d = ch_path.parent
        ch = pd.read_csv(ch_path)
        ev = pd.read_csv(d / "evaluations.csv.gz")
        ep = pd.read_csv(d / "episodes.csv.gz")
        key = {"board_size": int(ep.board_size.iloc[0]), "condition": ep.condition.iloc[0],
               "algorithm": ep.algorithm.iloc[0], "seed": int(ep.seed.iloc[0]), "mode": "dynamic"}
        if key["condition"] == "continual_step":
            continue  # optional test, summarised separately from its own logs
        m = dynamic_change_metrics(ev, ch, crit)
        for row in m.to_dict("records"):
            rows.append({**key, **row})
        for lv, g in ep.groupby("layout_version"):
            succ = g[g.success]
            seg_rows.append({**key, "layout_version": lv, "train_episodes": len(g),
                             "train_mean_moves_all": g.steps.mean(),
                             "train_mean_moves_success": succ.steps.mean() if len(succ) else np.nan,
                             "train_success_rate": g.success.mean(), "train_mean_reward": g.total_reward.mean()})
    change = pd.DataFrame(rows).sort_values(["board_size", "condition", "algorithm", "seed", "change_index"])
    change.to_csv(root / "change_metrics.csv", index=False)
    seg = pd.DataFrame(seg_rows)
    seg.to_csv(root / "segment_summary.csv", index=False)
    vals = ["pre_reward", "post_reward", "reward_drop", "pre_success_rate", "post_success_rate", "success_drop",
            "recovery_episodes", "success_recovery_episodes", "end_reward", "end_success_rate",
            "end_reward_gap_vs_vi", "post_reward_gap_vs_vi", "new_layout_vi_reward"]
    agg = aggregate(change, ["board_size", "condition", "algorithm", "change_index"], vals)
    agg.to_csv(root / "change_aggregate.csv", index=False)
    seg_agg = aggregate(seg, ["board_size", "condition", "algorithm", "layout_version"],
                        ["train_mean_moves_all", "train_mean_moves_success", "train_success_rate",
                         "train_mean_reward"])
    seg_agg.to_csv(root / "segment_aggregate.csv", index=False)
    return agg


# ------------------------------------------------------------------ misalignment case study
def run_case_study(cfg, results_dir: Path, seeds: list[int] | None = None, workers: int | None = None):
    cs = cfg["boards"]["misaligned_case_study"]
    if not cs.get("enabled"):
        return None
    ex = cfg["experiments"]
    rules, rewards = rules_rewards(cfg)
    seeds = seeds if seeds is not None else ex["seeds"]
    opts = asdict(generator_options(cfg))
    opts["require_goal_aligned"] = False
    n = cs["board_size"]
    _check_required(n, cs["snakes"], cs["ladders"])
    board = generate_board(n, cs["snakes"], cs["ladders"], cs["seed"], rules, rewards, GeneratorOptions(**opts))
    root = results_dir / "case_study_misaligned"
    board.save_json(root / f"board_{board.board_id}.json")
    jobs = []
    for algo in ex["case_study"]["algorithms"]:
        for seed in seeds:
            spec = RunSpec(run_id=f"case_misaligned_N{n}_{algo}_seed{seed}", algorithm=algo, seed=seed,
                           condition="static", layouts=[board], segment_lengths=[ex["case_study"]["episodes"]],
                           agent_config=agent_config(cfg, "static", n), rules=rules, rewards=rewards,
                           eval_interval=ex["case_study"]["eval_interval"],
                           n_eval_episodes=ex["evaluation"]["n_eval_episodes"], log_transitions=False)
            jobs.append((spec, root / algo / f"seed{seed}"))
    run_specs(jobs, workers or ex["workers"])
    gamma = cfg["algorithms"]["defaults"]["gamma"]
    refs = compute_references([board], rules, rewards, gamma)
    refs.to_csv(root / "references.csv", index=False)
    rows = []
    for p in sorted(root.glob("*/seed*/episodes.csv.gz")):
        ep = pd.read_csv(p)
        ev = pd.read_csv(p.parent / "evaluations.csv.gz")
        fin = ev.iloc[-1]
        last = ep.tail(100)
        rows.append({"algorithm": ep.algorithm.iloc[0], "seed": int(ep.seed.iloc[0]),
                     "eval_final_success_rate": fin.success_rate, "eval_final_mean_moves": fin.mean_moves,
                     "eval_final_mean_reward": fin.mean_reward, "train_last100_success_rate": last.success.mean(),
                     "train_last100_mean_reward": last.total_reward.mean(),
                     "train_last100_mean_ladders": last.n_ladders.mean(),
                     "train_last100_mean_snakes": last.n_snakes.mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(root / "summary_runs.csv", index=False)
    return summ


# ------------------------------------------------------------------ supplementary robustness study
def run_robustness(cfg, results_dir: Path, sizes: list[int] | None = None, workers: int | None = None):
    """Static training on several extra boards per size (independent agents per board)."""
    rb = cfg["boards"].get("robustness_boards", {})
    if not rb.get("enabled"):
        return None
    ex = cfg["experiments"]
    rules, rewards = rules_rewards(cfg)
    root = results_dir / "static_robustness"
    jobs = []
    for sb in cfg["boards"]["static_boards"]:
        n = sb["board_size"]
        if sizes is not None and n not in sizes:
            continue
        for bseed in rb["board_seeds"]:
            b = generate_board(n, sb["snakes"], sb["ladders"], bseed, rules, rewards, generator_options(cfg))
            b.save_json(root / "boards" / f"{b.board_id}.json")
            for algo in cfg["algorithms"]["algorithms"]:
                for seed in ex["robustness"]["seeds"]:
                    spec = RunSpec(run_id=f"robust_N{n}_b{bseed}_{algo}_seed{seed}", algorithm=algo, seed=seed,
                                   condition="static", layouts=[b], segment_lengths=[ex["static"]["episodes"][n]],
                                   agent_config=agent_config(cfg, "static", n), rules=rules, rewards=rewards,
                                   eval_interval=ex["robustness"]["eval_interval"],
                                   n_eval_episodes=ex["evaluation"]["n_eval_episodes"],
                                   log_transitions=ex["robustness"]["log_transitions"])
                    jobs.append((spec, root / f"N{n}" / f"board{bseed}" / algo / f"seed{seed}"))
    run_specs(jobs, workers or ex["workers"])
    c = ex["evaluation"]["convergence"]
    crit = ConvergenceCriterion(c["consecutive"], c["reward_tolerance"])
    rows = []
    for p in sorted(root.glob("N*/board*/*/seed*/episodes.csv.gz")):
        ep = pd.read_csv(p)
        ev = pd.read_csv(p.parent / "evaluations.csv.gz")
        rows.append({"board_size": int(ep.board_size.iloc[0]), "board_id": ep.board_id.iloc[0],
                     "algorithm": ep.algorithm.iloc[0], "seed": int(ep.seed.iloc[0]),
                     **static_run_summary(ep, ev, crit=crit)})
    runs = pd.DataFrame(rows)
    runs["eval_final_near_optimal"] = (runs.eval_final_success_rate >= 1.0) & (
        runs.eval_final_mean_reward >= runs.vi_greedy_reward - crit.reward_tolerance * runs.vi_greedy_reward.abs())
    runs["eval_final_exact_vi"] = runs.eval_final_mean_reward >= runs.vi_greedy_reward - 1e-9
    runs.to_csv(root / "summary_runs.csv", index=False)
    agg = aggregate(runs, ["board_size", "algorithm"],
                    ["eval_final_success_rate", "eval_final_mean_reward", "eval_reward_gap_vs_vi",
                     "eval_moves_gap_vs_bfs", "eval_final_near_optimal", "eval_final_exact_vi",
                     "conv_episode_near_optimal"])
    agg.to_csv(root / "summary_aggregate.csv", index=False)
    return agg
