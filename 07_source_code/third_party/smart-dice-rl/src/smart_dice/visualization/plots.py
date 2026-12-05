"""Report figures. Every function reads ONLY saved run logs under ``results/`` -- nothing is
simulated or hand-constructed here. Training curves (epsilon-greedy, learning) and greedy
evaluation curves (epsilon = 0, no learning) are always drawn in separate, labelled panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots 1-3 (all-pairs safe) for the three algorithms; neutral greys for
# references and baselines.
ALGO_COLORS = {"q_learning": "#2a78d6", "sarsa": "#eb6834", "expected_sarsa": "#1baf7a"}
ALGO_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA"}
COND_LABELS = {"continual": "Continual learning (Q-table carried over)",
               "reset_on_change": "Reset-on-change baseline (fresh Q-table)",
               "fixed_policy": "Fixed-policy baseline (no updates after layout A)"}
PHASE_COLORS = {"pre": "#2a78d6", "post": "#eb6834", "end": "#1baf7a"}
INK, INK2, GRID, REF, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984", "#fcfcfb"
ALGOS = ["q_learning", "sarsa", "expected_sarsa"]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2.0,
    })


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ loading

def _n(results: Path, rel: str, col: str = "seed") -> int:
    """Number of distinct values of ``col`` in a saved summary CSV (so titles state the real counts)."""
    p = results / rel
    return int(pd.read_csv(p)[col].nunique()) if p.exists() else 0


def _dyn_counts(results: Path) -> tuple[int, int]:
    cm = pd.read_csv(results / "dynamic" / "change_metrics.csv")
    return int(cm.seed.nunique()), int(cm.change_index.nunique())

def load_runs(root: Path, pattern: str, file: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(root.glob(f"{pattern}/{file}"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _rolling_by_segment(ep: pd.DataFrame, col: str, window: int) -> pd.Series:
    keys = ["seed", "layout_version"] if "layout_version" in ep else ["seed"]
    return ep.groupby(keys, sort=False)[col].transform(lambda x: x.rolling(window, min_periods=1).mean())


def _seed_band(ep: pd.DataFrame, col: str, window: int) -> pd.DataFrame:
    ep = ep.copy()
    ep["_smooth"] = _rolling_by_segment(ep, col, window)
    g = ep.groupby("episode_id")["_smooth"]
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0)}).reset_index()


def _eval_mean(ev: pd.DataFrame, col: str) -> pd.DataFrame:
    ev = ev.copy()
    ev["_order"] = ev.groupby(["seed"]).cumcount()  # chronological order of checkpoints within a run
    g = ev.groupby("_order").agg(x=("checkpoint_episode", "first"), mean=(col, "mean"), std=(col, "std"))
    return g.reset_index(drop=True)


# ------------------------------------------------------------------ static figures
STATIC_METRICS = {
    "reward": ("total_reward", "mean_reward", "Episode reward (undiscounted)", "vi_greedy_reward",
               "Value-Iteration reference"),
    "moves": ("steps", "mean_moves", "Moves per episode (all episodes)", "bfs_min_moves", "BFS minimum moves"),
    "success": ("success", "success_rate", "Success rate", None, None),
}


def static_metric_figure(results: Path, metric: str, window: int = 50, xlog: bool = True) -> Path:
    _style()
    root = results / "static"
    refs = pd.read_csv(root / "references.csv")
    rnd = pd.read_csv(root / "random_baseline.csv")
    tcol, ecol, ylabel, refcol, reflabel = STATIC_METRICS[metric]
    sizes = sorted(refs.board_size.unique())
    fig, axes = plt.subplots(2, len(sizes), figsize=(4.6 * len(sizes), 7.4), squeeze=False)
    for j, n in enumerate(sizes):
        for algo in ALGOS:
            ep = load_runs(root, f"N{n}/{algo}/seed*", "episodes.csv.gz")
            ev = load_runs(root, f"N{n}/{algo}/seed*", "evaluations.csv.gz")
            if ep.empty:
                continue
            ep["success"] = ep["success"].astype(float)
            band = _seed_band(ep, tcol, window)
            x = band.episode_id + 1
            ax = axes[0, j]
            ax.plot(x, band["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
            ax.fill_between(x, band["mean"] - band["std"], band["mean"] + band["std"], color=ALGO_COLORS[algo],
                            alpha=0.12, linewidth=0)
            em = _eval_mean(ev, ecol)
            axes[1, j].plot(em.x.clip(lower=1), em["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
        r = refs[refs.board_size == n].iloc[0]
        rb = rnd[rnd.board_size == n].iloc[0]
        for i in range(2):
            ax = axes[i, j]
            if refcol is not None:
                ax.axhline(r[refcol], color=REF, linestyle=":", linewidth=1.6, label=reflabel)
            if metric != "success":
                ax.axhline(rb[ecol], color=REF, linestyle="--", linewidth=1.2, label="Random policy (1000 games)")
            if xlog:
                ax.set_xscale("log")
            ax.set_xlabel("Training episodes" + (" (log scale)" if xlog else ""))
            ax.set_ylabel(ylabel)
        axes[0, j].set_title(f"N={n} | static | TRAINING (epsilon-greedy)\nrolling mean of {window} episodes, "
                             f"band = ±1 sd over seeds", fontsize=9.5)
        axes[1, j].set_title(f"N={n} | static | GREEDY EVALUATION (epsilon=0, no updates)\n"
                             f"mean over seeds at each checkpoint", fontsize=9.5)
        if metric == "success":
            for i in range(2):
                axes[i, j].set_ylim(-0.03, 1.05)
    axes[0, 0].legend(loc="lower right", fontsize=8.5)
    axes[1, 0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(f"Static Board Mode - {ylabel} vs training episodes (Q-Learning, SARSA, Expected SARSA; "
                 f"{_n(results, 'static/summary_runs.csv')} seeds)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / f"static_{metric}_vs_episodes.png")


def static_q_vs_sarsa_figure(results: Path, window: int = 50) -> Path:
    _style()
    root = results / "static"
    refs = pd.read_csv(root / "references.csv")
    agg = pd.read_csv(root / "summary_aggregate.csv")
    sizes = sorted(refs.board_size.unique())
    fig, axes = plt.subplots(3, len(sizes), figsize=(4.6 * len(sizes), 10.5), squeeze=False)
    for j, n in enumerate(sizes):
        for algo in ("q_learning", "sarsa"):
            ep = load_runs(root, f"N{n}/{algo}/seed*", "episodes.csv.gz")
            ev = load_runs(root, f"N{n}/{algo}/seed*", "evaluations.csv.gz")
            band = _seed_band(ep, "total_reward", window)
            axes[0, j].plot(band.episode_id + 1, band["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
            axes[0, j].fill_between(band.episode_id + 1, band["mean"] - band["std"], band["mean"] + band["std"],
                                    color=ALGO_COLORS[algo], alpha=0.12, linewidth=0)
            band = _seed_band(ep, "steps", window)
            axes[1, j].plot(band.episode_id + 1, band["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
            em = _eval_mean(ev, "mean_reward")
            axes[2, j].plot(em.x.clip(lower=1), em["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
        r = refs[refs.board_size == n].iloc[0]
        axes[0, j].axhline(r.vi_greedy_reward, color=REF, linestyle=":", linewidth=1.6, label="VI reference")
        axes[1, j].axhline(r.bfs_min_moves, color=REF, linestyle=":", linewidth=1.6, label="BFS minimum moves")
        axes[2, j].axhline(r.vi_greedy_reward, color=REF, linestyle=":", linewidth=1.6, label="VI reference")
        conv = {a: agg[(agg.board_size == n) & (agg.algorithm == a)].iloc[0] for a in ("q_learning", "sarsa")}
        txt = "  |  ".join(f"{ALGO_LABELS[a]}: conv. ep {c.conv_episode_near_optimal_mean:.0f}"
                           f" ± {c.conv_episode_near_optimal_std:.0f} ({int(c.conv_episode_near_optimal_n_defined)}/"
                           f"{int(c.n_seeds)} seeds)" for a, c in conv.items())
        axes[2, j].text(0.02, 0.04, txt, transform=axes[2, j].transAxes, fontsize=7.5, color=INK2)
        titles = [f"N={n} | static | TRAINING reward (rolling {window})",
                  f"N={n} | static | TRAINING moves (rolling {window})",
                  f"N={n} | static | GREEDY EVALUATION reward"]
        for i in range(3):
            axes[i, j].set_xscale("log")
            axes[i, j].set_title(titles[i])
            axes[i, j].set_xlabel("Training episodes (log scale)")
        axes[0, j].set_ylabel("Episode reward")
        axes[1, j].set_ylabel("Moves per episode")
        axes[2, j].set_ylabel("Greedy episode reward")
    for i in range(3):
        axes[i, 0].legend(loc="lower right" if i != 1 else "upper right", fontsize=8.5)
    fig.suptitle(f"Static Board Mode - Q-Learning vs SARSA ({_n(results, 'static/summary_runs.csv')} seeds, mean ± 1 sd)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / "static_q_learning_vs_sarsa.png")


def static_convergence_figure(results: Path) -> Path:
    _style()
    agg = pd.read_csv(results / "static" / "summary_aggregate.csv")
    rob_path = results / "static_robustness" / "summary_aggregate.csv"
    rob = pd.read_csv(rob_path) if rob_path.exists() else None
    ncols = 2 if rob is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.4), squeeze=False)
    sizes = sorted(agg.board_size.unique())
    w = 0.26
    ax = axes[0, 0]
    for k, algo in enumerate(ALGOS):
        sub = agg[agg.algorithm == algo].set_index("board_size").loc[sizes]
        xs = np.arange(len(sizes)) + (k - 1) * w
        ax.bar(xs, sub.conv_episode_near_optimal_mean, w - 0.03, yerr=sub.conv_episode_near_optimal_std.fillna(0),
               color=ALGO_COLORS[algo], label=ALGO_LABELS[algo], capsize=3, error_kw={"ecolor": INK2, "lw": 1})
        for x, (_, row) in zip(xs, sub.iterrows()):
            ax.text(x, row.conv_episode_near_optimal_mean + (row.conv_episode_near_optimal_std or 0) + 0.5,
                    f"{int(row.conv_episode_near_optimal_n_defined)}/{int(row.n_seeds)}", ha="center", fontsize=7.5,
                    color=INK2)
    ax.set_xticks(np.arange(len(sizes)), [f"N={n}" for n in sizes])
    ax.set_ylabel("Training episodes to convergence")
    ax.set_title("Static | required boards | episodes to near-optimal convergence\n(greedy eval, 5 consecutive "
                 "checkpoints within 5% of VI; label = seeds converged)", fontsize=9)
    ax.legend(fontsize=8.5)
    if rob is not None:
        ax = axes[0, 1]
        for k, algo in enumerate(ALGOS):
            sub = rob[rob.algorithm == algo].set_index("board_size").loc[sizes]
            xs = np.arange(len(sizes)) + (k - 1) * w
            ax.bar(xs, sub.eval_final_exact_vi_mean * 100, w - 0.03, color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
            for x, v in zip(xs, sub.eval_final_exact_vi_mean * 100):
                ax.text(x, v + 1, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(np.arange(len(sizes)), [f"N={n}" for n in sizes])
        ax.set_ylim(0, 110)
        ax.set_ylabel("% of runs whose final greedy policy\nattains the VI-optimal reward")
        ax.set_title(f"Static | robustness study: {_n(results, 'static_robustness/summary_runs.csv', 'board_id') // 3} extra boards x "
                     f"{_n(results, 'static_robustness/summary_runs.csv')} seeds per size\n(final GREEDY EVALUATION; "
                     "independent agent per board)", fontsize=9)
        ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    return _save(fig, results / "figures" / "static_convergence_and_robustness.png")


def case_study_figure(results: Path, window: int = 50) -> Path | None:
    root = results / "case_study_misaligned"
    if not root.exists():
        return None
    _style()
    refs = pd.read_csv(root / "references.csv").iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    algos = sorted({p.parent.parent.name for p in root.glob("*/seed*/episodes.csv.gz")})
    for algo in algos:
        ep = load_runs(root, f"{algo}/seed*", "episodes.csv.gz")
        ep["success"] = ep.success.astype(float)
        for ax, col in zip(axes, ("total_reward", "success", "n_ladders")):
            band = _seed_band(ep, col, window)
            ax.plot(band.episode_id + 1, band["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo])
    axes[0].axhline(100, color=REF, linestyle=":", label="Goal reward (+100)")
    axes[0].set_ylabel("Episode reward (undiscounted)")
    axes[1].set_ylabel("Success rate (goal reached)")
    axes[2].set_ylabel("Ladders climbed per episode")
    for ax, t in zip(axes, ("reward", "success rate", "ladders climbed")):
        ax.set_title(f"N=30 | static | misaligned board | TRAINING {t}\n(rolling {window}, {_n(results, 'case_study_misaligned/summary_runs.csv')} seeds)", fontsize=9)
        ax.set_xlabel("Training episodes")
    axes[0].legend(fontsize=8.5)
    fig.suptitle(f"Case study - reward/goal misalignment on board {refs.board_id}: VI-optimal policy loops "
                 f"({refs.vi_path[:40]}...)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / "case_study_misaligned_board.png")


# ------------------------------------------------------------------ dynamic figures
def _change_markers(ax, change_eps, label=True):
    for i, c in enumerate(change_eps):
        ax.axvline(c, color=INK2, linestyle="--", linewidth=1.1, label="Layout change" if (label and i == 0) else None)


def dynamic_metric_figure(results: Path, n: int, metric: str, window: int = 25) -> Path:
    _style()
    root = results / "dynamic"
    refs = pd.read_csv(root / "references.csv")
    refs = refs[refs.board_size == n].sort_values("layout_version")
    conds = [c for c in COND_LABELS if (root / f"N{n}" / c).exists()]
    tcol, ecol, ylabel = {"reward": ("total_reward", "mean_reward", "Episode reward"),
                          "success": ("success", "success_rate", "Success rate")}[metric]
    fig, axes = plt.subplots(len(conds), 2, figsize=(14, 3.5 * len(conds)), squeeze=False)
    change_eps = None
    for i, cond in enumerate(conds):
        for algo in ALGOS:
            ep = load_runs(root, f"N{n}/{cond}/{algo}/seed*", "episodes.csv.gz")
            ev = load_runs(root, f"N{n}/{cond}/{algo}/seed*", "evaluations.csv.gz")
            if ep.empty:
                continue
            ep["success"] = ep.success.astype(float)
            if change_eps is None:
                ch = load_runs(root, f"N{n}/{cond}/{algo}/seed0", "layout_changes.csv")
                change_eps = list(ch.episode_index)
            band = _seed_band(ep, tcol, window)
            axes[i, 0].plot(band.episode_id + 1, band["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo],
                            linewidth=1.5)
            em = _eval_mean(ev, ecol)
            axes[i, 1].plot(em.x, em["mean"], color=ALGO_COLORS[algo], label=ALGO_LABELS[algo], linewidth=1.5)
        one = ep[ep.seed == ep.seed.iloc[0]] if not ep.empty else ep
        seg_len = one.groupby("layout_version").size().iloc[0] if not one.empty else 0  # per run
        for k in (0, 1):
            ax = axes[i, k]
            _change_markers(ax, change_eps or [])
            if metric == "reward":
                for lv, r in enumerate(refs.itertuples()):
                    ax.hlines(r.vi_greedy_reward, lv * seg_len, (lv + 1) * seg_len, color=REF, linestyle=":",
                              linewidth=1.6, label="VI reference (per layout)" if lv == 0 else None)
                ax.set_ylim(bottom=max(ax.get_ylim()[0], -350))
            else:
                ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("Training episodes (layouts A | B | C)")
            ax.set_ylabel(ylabel)
        axes[i, 0].set_title(f"N={n} | dynamic | {COND_LABELS[cond]}\nTRAINING (epsilon-greedy), rolling {window} "
                             f"within each layout, mean of {_dyn_counts(results)[0]} seeds", fontsize=9)
        axes[i, 1].set_title(f"N={n} | dynamic | {COND_LABELS[cond]}\nGREEDY EVALUATION on the active layout "
                             f"(epsilon=0, no updates)", fontsize=9)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    note = " (y-axis clipped at -350; full values in change_metrics.csv)" if metric == "reward" else ""
    fig.suptitle(f"Dynamic Board Mode (Challenge 3), N={n}: {ylabel.lower()} vs training episodes with layout "
                 f"changes{note}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / f"dynamic_{metric}_N{n}.png")


def dynamic_before_after_figure(results: Path) -> Path:
    _style()
    cm = pd.read_csv(results / "dynamic" / "change_metrics.csv")
    conds = [c for c in ("continual", "reset_on_change", "fixed_policy") if c in set(cm.condition)]
    sizes = sorted(cm.board_size.unique())
    fig, axes = plt.subplots(len(conds), len(sizes), figsize=(4.8 * len(sizes), 3.6 * len(conds)), squeeze=False)
    w = 0.26
    for i, cond in enumerate(conds):
        for j, n in enumerate(sizes):
            ax = axes[i, j]
            sub = cm[(cm.condition == cond) & (cm.board_size == n)]
            for k, (col, lab, key) in enumerate((("pre_reward", "Before change (old layout)", "pre"),
                                                  ("post_reward", "Right after change (new layout, no learning)",
                                                   "post"),
                                                  ("end_reward", "End of new layout's segment", "end"))):
                g = sub.groupby("algorithm")[col].agg(["mean", "std"]).reindex(ALGOS)
                xs = np.arange(len(ALGOS)) + (k - 1) * w
                ax.bar(xs, g["mean"], w - 0.03, yerr=g["std"].fillna(0), color=PHASE_COLORS[key], label=lab,
                       capsize=2.5, error_kw={"ecolor": INK2, "lw": 0.9})
            vi = sub.new_layout_vi_reward.mean()
            ax.axhline(vi, color=REF, linestyle=":", linewidth=1.5, label="Mean VI reference of new layouts")
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_xticks(np.arange(len(ALGOS)), [ALGO_LABELS[a] for a in ALGOS], fontsize=8)
            ax.set_ylabel("Greedy evaluation reward")
            ax.set_title(f"N={n} | dynamic | {cond}\nGREEDY EVALUATION, mean ± sd over {_dyn_counts(results)[0]} seeds x "
                         f"{_dyn_counts(results)[1]} changes",
                         fontsize=9)
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Dynamic Board Mode - performance before vs after a layout change", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / "dynamic_before_after_change.png")


def dynamic_recovery_figure(results: Path) -> Path:
    _style()
    cm = pd.read_csv(results / "dynamic" / "change_metrics.csv")
    conds = [c for c in ("continual", "reset_on_change") if c in set(cm.condition)]
    sizes = sorted(cm.board_size.unique())
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 8.2), squeeze=False)
    w = 0.38
    for j, n in enumerate(sizes):
        for row, (col, ylab) in enumerate((("success_recovery_episodes", "Episodes until success rate recovers"),
                                           ("recovery_episodes", "Episodes until near-optimal (within 5% of VI)"))):
            ax = axes[row, j]
            labels = []
            for k, cond in enumerate(conds):
                sub = cm[(cm.condition == cond) & (cm.board_size == n)]
                color = ["#2a78d6", "#eb6834"][k]
                for a_i, algo in enumerate(ALGOS):
                    vals = sub[sub.algorithm == algo][col]
                    ok = vals.dropna().to_numpy()
                    x = a_i + (k - 0.5) * w
                    if len(ok):
                        med = float(np.median(ok))
                        ax.bar(x, med, w - 0.04, color=color, alpha=0.85,
                               label=COND_LABELS[cond].split(" (")[0] if a_i == 0 else None)
                        ax.errorbar(x, med, yerr=[[med - ok.min()], [ok.max() - med]], color=INK2, capsize=2.5,
                                    lw=0.9)
                        jitter = np.linspace(-w / 5, w / 5, len(ok)) if len(ok) > 1 else np.zeros(1)
                        ax.scatter(x + jitter, ok, s=9, color=INK, zorder=4, linewidths=0)
                    labels.append((x, ok.max() if len(ok) else 0.0, f"{len(ok)}/{len(vals)}"))
            # scale-aware label placement (an all-zero panel must not push labels off the axes)
            ymax = max([v for _, v, _ in labels] + [0.0])
            ytop = max(ymax * 1.2, 1.0)
            ax.set_ylim(0, ytop)
            for x, v, txt in labels:
                ax.text(x, v + 0.03 * ytop, txt, ha="center", fontsize=7, color=INK2)
            ax.set_xticks(np.arange(len(ALGOS)), [ALGO_LABELS[a] for a in ALGOS], fontsize=8)
            ax.set_ylabel(ylab, fontsize=8.5)
            ax.set_title(f"N={n} | dynamic | GREEDY EVALUATION (every 5 episodes)", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Dynamic Board Mode - adaptation / recovery time by algorithm ({_dyn_counts(results)[0]} seeds x "
                 f"{_dyn_counts(results)[1]} changes)\nbar = median, whisker = min-max, dots = individual changes; "
                 f"label = changes recovered / total (unrecovered changes are excluded from bars)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, results / "figures" / "dynamic_recovery_comparison.png")


def generate_all(results: Path) -> list[Path]:
    results = Path(results)
    out = [static_metric_figure(results, m) for m in ("reward", "moves", "success")]
    out += [static_q_vs_sarsa_figure(results), static_convergence_figure(results)]
    cs = case_study_figure(results)
    if cs:
        out.append(cs)
    if (results / "dynamic" / "change_metrics.csv").exists():
        sizes = sorted(pd.read_csv(results / "dynamic" / "references.csv").board_size.unique())
        for n in sizes:
            out += [dynamic_metric_figure(results, n, "reward"), dynamic_metric_figure(results, n, "success")]
        out += [dynamic_before_after_figure(results), dynamic_recovery_figure(results)]
    return out
