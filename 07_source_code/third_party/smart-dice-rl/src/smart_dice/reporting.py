"""Report-ready Markdown tables generated from the saved summary CSVs (no manual numbers)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ALGO = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA", "random": "Random"}


def _f(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/r"
    return f"{x:.{nd}f}"


def _pm(row, col, nd=1):
    m, s = row.get(f"{col}_mean"), row.get(f"{col}_std")
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "not reached"
    return f"{_f(m, nd)} ± {_f(s, nd)}" if not (isinstance(s, float) and math.isnan(s)) else _f(m, nd)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def static_tables(results: Path) -> str:
    agg = pd.read_csv(results / "static" / "summary_aggregate.csv")
    rnd = pd.read_csv(results / "static" / "random_baseline.csv")
    out = [f"## Static Board Mode ({int(agg.n_seeds.max())} seeds; mean ± sd)", "",
           "### Final greedy evaluation (epsilon = 0, no learning) vs references", ""]
    rows = []
    for r in agg.sort_values(["board_size", "algorithm"]).to_dict("records"):
        rows.append({"N": r["board_size"], "Algorithm": ALGO[r["algorithm"]],
                     "Success rate": _pm(r, "eval_final_success_rate", 2),
                     "Avg moves (all)": _pm(r, "eval_final_mean_moves_all"),
                     "Avg moves (successful)": _pm(r, "eval_final_mean_moves_success"),
                     "Avg reward": _pm(r, "eval_final_mean_reward"),
                     "BFS min moves": _f(r["bfs_min_moves_mean"], 0),
                     "VI reward": _f(r["vi_greedy_reward_mean"], 0),
                     "Moves gap vs BFS": _pm(r, "eval_moves_gap_vs_bfs"),
                     "Reward gap vs VI": _pm(r, "eval_reward_gap_vs_vi")})
    for r in rnd.to_dict("records"):
        rows.append({"N": r["board_size"], "Algorithm": "Random policy (1000 games)",
                     "Success rate": _f(r["success_rate"], 2), "Avg moves (all)": _f(r["mean_moves"]),
                     "Avg moves (successful)": _f(r["mean_moves_success"]), "Avg reward": _f(r["mean_reward"]),
                     "BFS min moves": "", "VI reward": "", "Moves gap vs BFS": "", "Reward gap vs VI": ""})
    out += [_md(pd.DataFrame(rows).sort_values("N", kind="stable")), "",
            "### Training (epsilon-greedy, learning) and convergence", ""]
    rows = []
    for r in agg.sort_values(["board_size", "algorithm"]).to_dict("records"):
        rows.append({"N": r["board_size"], "Algorithm": ALGO[r["algorithm"]],
                     "Train avg moves (all eps)": _pm(r, "train_all_mean_moves"),
                     "Train success (all eps)": _pm(r, "train_all_success_rate", 3),
                     "Train avg reward (all eps)": _pm(r, "train_all_mean_reward"),
                     "Train avg moves (last 100)": _pm(r, "train_last100_mean_moves_all", 2),
                     "Train avg moves, successful (last 100)": _pm(r, "train_last100_mean_moves_success", 2),
                     "Train success (last 100)": _pm(r, "train_last100_success_rate", 3),
                     "Train avg reward (last 100)": _pm(r, "train_last100_mean_reward"),
                     "Conv. episode (near-optimal)": _pm(r, "conv_episode_near_optimal") +
                     f" [{int(r['conv_episode_near_optimal_n_defined'])}/{int(r['n_seeds'])}]",
                     "Conv. episode (BFS length)": _pm(r, "conv_episode_bfs_length") +
                     f" [{int(r['conv_episode_bfs_length_n_defined'])}/{int(r['n_seeds'])}]"})
    out += [_md(pd.DataFrame(rows)), "",
            "Convergence = first greedy-evaluation checkpoint (every 5 episodes) that starts 5 consecutive checkpoints "
            "with 100% success and reward within 5% of the Value-Iteration reference (near-optimal), or with "
            "successful-path length equal to the BFS minimum (BFS length). [k/n] = seeds that reached it; "
            "'not reached' is reported, never imputed.", ""]
    return "\n".join(out)


def robustness_table(results: Path) -> str:
    p = results / "static_robustness" / "summary_aggregate.csv"
    if not p.exists():
        return ""
    agg = pd.read_csv(p)
    rows = []
    for r in agg.sort_values(["board_size", "algorithm"]).to_dict("records"):
        rows.append({"N": r["board_size"], "Algorithm": ALGO[r["algorithm"]], "Runs": int(r["n_seeds"]),
                     "Final success": _pm(r, "eval_final_success_rate", 2),
                     "% runs at exact VI reward": _f(100 * r["eval_final_exact_vi_mean"], 0),
                     "% runs within 5% of VI": _f(100 * r["eval_final_near_optimal_mean"], 0),
                     "Reward gap vs VI": _pm(r, "eval_reward_gap_vs_vi"),
                     "Conv. episode (converged runs only)": _pm(r, "conv_episode_near_optimal") +
                     f" [{int(r['conv_episode_near_optimal_n_defined'])}/{int(r['n_seeds'])}]"})
    runs = pd.read_csv(results / "static_robustness" / "summary_runs.csv")
    nb = runs.groupby("board_size").board_id.nunique().max()
    return "\n".join([f"## Supplementary static robustness study ({nb} extra boards x {runs.seed.nunique()} seeds "
                      "per size)", "",
                      "Each run trains a fresh agent on its own board and is evaluated on that same board "
                      "(this is NOT a generalisation test).", "", _md(pd.DataFrame(rows)), ""])


def dynamic_tables(results: Path) -> str:
    p = results / "dynamic" / "change_aggregate.csv"
    if not p.exists():
        return ""
    agg = pd.read_csv(p)
    refs = pd.read_csv(results / "dynamic" / "references.csv")
    rnd = pd.read_csv(results / "dynamic" / "random_baseline.csv")
    out = [f"## Dynamic Board Mode - Challenge 3 ({int(agg.n_seeds.max())} seeds; mean ± sd)", "",
           "### Layouts and planning references", ""]
    refs = refs.merge(rnd[["board_id", "success_rate", "mean_moves", "mean_reward"]], on="board_id")
    out += [_md(pd.DataFrame({"N": refs.board_size, "Layout": refs.layout_version.map(lambda v: "ABC"[v]),
                              "Board id": refs.board_id, "BFS min moves": refs.bfs_min_moves,
                              "VI moves": refs.vi_greedy_moves, "VI reward": refs.vi_greedy_reward,
                              "Random: success": refs.success_rate.round(2), "Random: moves": refs.mean_moves.round(1),
                              "Random: reward": refs.mean_reward.round(1)})), ""]
    out += ["### Effect of each layout change (greedy evaluation)", "",
            "pre = old layout right before the change; post = new layout right after the change, before any "
            "learning on it; end = end of the new layout's segment. Recovery = training episodes after the change "
            "until 3 consecutive checkpoints are within 5% of the new layout's VI reward with 100% success; "
            f"[k/{int(agg.n_seeds.max())}] = seeds recovered.", ""]
    rows = []
    for r in agg.sort_values(["board_size", "condition", "algorithm", "change_index"]).to_dict("records"):
        rows.append({"N": r["board_size"], "Condition": r["condition"], "Algorithm": ALGO[r["algorithm"]],
                     "Change": "A→B" if r["change_index"] == 0 else "B→C",
                     "Pre reward": _pm(r, "pre_reward"), "Post reward": _pm(r, "post_reward"),
                     "Reward drop": _pm(r, "reward_drop"), "Post success": _pm(r, "post_success_rate", 2),
                     "Success-recovery eps": _pm(r, "success_recovery_episodes") +
                     f" [{int(r['success_recovery_episodes_n_defined'])}/{int(r['n_seeds'])}]",
                     "Near-opt. recovery eps": _pm(r, "recovery_episodes") +
                     f" [{int(r['recovery_episodes_n_defined'])}/{int(r['n_seeds'])}]",
                     "End reward": _pm(r, "end_reward"), "New-layout VI": _f(r["new_layout_vi_reward_mean"], 0)})
    out += [_md(pd.DataFrame(rows)), ""]
    seg = pd.read_csv(results / "dynamic" / "segment_aggregate.csv")
    rows = []
    for r in seg.sort_values(["board_size", "condition", "algorithm", "layout_version"]).to_dict("records"):
        rows.append({"N": r["board_size"], "Condition": r["condition"], "Algorithm": ALGO[r["algorithm"]],
                     "Layout": "ABC"[int(r["layout_version"])],
                     "Train avg moves": _pm(r, "train_mean_moves_all"),
                     "Train avg moves (successful)": _pm(r, "train_mean_moves_success"),
                     "Train success": _pm(r, "train_success_rate", 3),
                     "Train avg reward": _pm(r, "train_mean_reward")})
    out += ["### Training-episode metrics per layout segment (epsilon-greedy, learning)", "", _md(pd.DataFrame(rows)),
            ""]
    return "\n".join(out)


def case_study_table(results: Path) -> str:
    p = results / "case_study_misaligned" / "summary_runs.csv"
    if not p.exists():
        return ""
    df = pd.read_csv(p)
    ref = pd.read_csv(results / "case_study_misaligned" / "references.csv").iloc[0]
    g = df.groupby("algorithm").mean(numeric_only=True).drop(columns="seed").round(2).reset_index()
    g["algorithm"] = g.algorithm.map(ALGO)
    return "\n".join(["## Case study: reward/goal-misaligned board (N=30, generated without the alignment "
                      "constraint)", "",
                      f"Board `{ref.board_id}`; BFS minimum moves = {ref.bfs_min_moves}; VI policy reaches goal: "
                      f"{ref.vi_reaches_goal}; VI rollout from square 1: `{ref.vi_path[:60]}...`", "",
                      _md(g), ""])


def write_tables(results: Path) -> list[Path]:
    results = Path(results)
    out = results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in (("static", static_tables), ("robustness", robustness_table), ("dynamic", dynamic_tables),
                     ("case_study", case_study_table)):
        text = fn(results)
        if text:
            p = out / f"{name}_tables.md"
            p.write_text(text)
            paths.append(p)
    return paths
