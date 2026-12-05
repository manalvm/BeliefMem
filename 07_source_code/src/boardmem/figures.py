"""Figures for E0/C1/C2/H2c, drawn ONLY from the saved summary CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

P_COLORS = {0.0: "#2a78d6", 0.1: "#eb6834", 0.2: "#1baf7a"}
INK2, GRID, SURFACE, REF = "#52514e", "#e4e3df", "#fcfcfb", "#8a8984"
SETTING_LABEL = {"S1": "S1 stationary", "S1-NS": "S1-NS (A then B, evaluated on B)",
                 "S1-REC": "S1-REC (A, B, A, evaluated on A)"}


def _style():
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 10, "legend.frameon": False,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def rho_figure(gap: pd.DataFrame, out: Path, agent: str, threshold: float = 0.10) -> Path:
    _style()
    settings = [s for s in SETTING_LABEL if s in set(gap.setting)]
    Hs = sorted(gap.H.unique())
    fig, axes = plt.subplots(len(Hs), len(settings), figsize=(4.6 * len(settings), 3.6 * len(Hs)), squeeze=False)
    for i, H in enumerate(Hs):
        for j, st in enumerate(settings):
            ax = axes[i, j]
            budgets = sorted(gap.B.unique())
            pos = {b: k for k, b in enumerate(budgets)}  # categorical x axis (robust to NaN / single B)
            any_finite = False
            for p, g in gap[(gap.H == H) & (gap.setting == st)].groupby("p"):
                g = g.sort_values("B")
                ok = np.isfinite(g.rho.to_numpy())
                if ok.any():
                    any_finite = True
                    gg = g[ok]
                    lo = np.nan_to_num(gg.rho - gg.rho_ci_lo); hi = np.nan_to_num(gg.rho_ci_hi - gg.rho)
                    ax.errorbar([pos[b] for b in gg.B], gg.rho, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
                                color=P_COLORS.get(p), marker="o", ms=5, lw=2, capsize=3, label=f"p = {p}")
            if not any_finite:
                ax.text(0.5, 0.5, "rho not defined\n(oracle vs random gap not > 0)", ha="center", va="center",
                        transform=ax.transAxes, color=INK2, fontsize=8.5)
            ax.axhline(threshold, color=REF, ls=":", lw=1.5, label=f"gate threshold {threshold}")
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
            ax.set_xlim(-0.5, len(budgets) - 0.5)
            kind = gap[(gap.H == H)].oracle.iloc[0] if len(gap[(gap.H == H)]) else ""
            ax.set_title(f"{SETTING_LABEL[st]}\n|H| = {H}, oracle: {kind}", fontsize=9)
            ax.set_xlabel("memory budget B")
            ax.set_ylabel("normalized oracle gap rho")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"C1 - oracle gap vs best heuristic (chosen on validation boards), agent = {agent}\n"
                 "rho = mean(J* - J_h*) / mean(J* - J_random); bars = 95% paired bootstrap CI over test boards",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    path = out / f"fig_c1_rho_{agent}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def c2_figure(c2: pd.DataFrame, out: Path, agent: str, H: int, B: int) -> Path:
    _style()
    sub = c2[(c2.H == H) & (c2.B == B)]
    settings = [s for s in ("S1-NS", "S1-REC") if s in set(sub.setting)]
    fig, axes = plt.subplots(1, len(settings), figsize=(6.2 * len(settings), 4.0), squeeze=False)
    comp = [("L_stale", "stale-memory loss", "#e34948"), ("L_select", "valid-selection loss", "#2a78d6"),
            ("residual", "residual to oracle", "#b9b8b3")]
    for j, st in enumerate(settings):
        ax = axes[0, j]
        g = sub[sub.setting == st]
        labels = [f"{h}\np={p}" for h, p in zip(g.heuristic, g.p)]
        x = np.arange(len(g))
        bottom_pos, bottom_neg = np.zeros(len(g)), np.zeros(len(g))
        for col, lab, colr in comp:
            v = g[col].to_numpy()
            b = np.where(v >= 0, bottom_pos, bottom_neg)
            ax.bar(x, v, 0.7, bottom=b, color=colr, label=lab, edgecolor=SURFACE, linewidth=1)
            bottom_pos += np.where(v >= 0, v, 0); bottom_neg += np.where(v < 0, v, 0)
        ax.scatter(x, g.total_gap, color="#0b0b0b", zorder=5, s=14, label="total gap J* - J(M)")
        ax.set_xticks(x, labels, fontsize=7, rotation=0)
        ax.set_ylabel("expected return lost (moves)")
        ax.set_title(f"{SETTING_LABEL[st]}, |H| = {H}, B = {B}", fontsize=9)
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle(f"C2 - decomposition of the gap to the oracle, agent = {agent} (test boards, mean)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    path = out / f"fig_c2_decomposition_{agent}_H{H}_B{B}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def h2c_figure(h2c: pd.DataFrame, out: Path, agent: str) -> Path:
    _style()
    sub = h2c[h2c.setting != "S1"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [f"{s}\np={p}, B={b}" for s, p, b in zip(sub.setting, sub.p, sub.B)]
    x = np.arange(len(sub)); w = 0.27
    ax.bar(x - w, sub["P(harmful|inconsistent)"], w, color="#e34948", label="P(harmful | inconsistent)")
    ax.bar(x, sub["P(helpful|inconsistent)"], w, color="#1baf7a", label="P(helpful | inconsistent)")
    ax.bar(x + w, sub["P(harmful|consistent)"], w, color="#2a78d6", label="P(harmful | consistent)")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 1); ax.set_ylabel("fraction of memories")
    ax.set_title(f"H2c - is an inconsistent (stale) memory harmful? Banzhaf signed utility, agent = {agent}",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / f"fig_h2c_{agent}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def all_figures(results_dir: Path, agent: str) -> list[Path]:
    gap = pd.read_csv(results_dir / "oracle_gap.csv")
    c2 = pd.read_csv(results_dir / "c2_decomposition.csv")
    h2c = pd.read_csv(results_dir / "h2c_validity_vs_harm.csv")
    paths = [rho_figure(gap, results_dir, agent)]
    for H in sorted(c2.H.unique()):
        for B in sorted(c2[c2.H == H].B.unique())[:2]:
            paths.append(c2_figure(c2, results_dir, agent, H, B))
    if len(h2c):
        paths.append(h2c_figure(h2c, results_dir, agent))
    return paths


C3_COLORS = {"U": "#2a78d6", "UV": "#eb6834", "UVpen": "#8a5cd1", "V": "#1baf7a", "valid_fifo_PRIV": "#b9b8b3"}
C3_LABEL = {"U": "utility-only (U)", "UV": "utility + validity aux (UV)", "UVpen": "UV, validity-penalized selection",
            "V": "validity-only (V)", "valid_fifo_PRIV": "true validity + recency (privileged)"}


def c3_figures(out: Path, tables: dict, cfg: dict) -> list[Path]:
    """kappa (gap to the oracle closed relative to the best heuristic h*) vs number of utility-labelled
    boards, one panel per budget B; plus kappa by setting at the tuning budget."""
    _style()
    k = tables["c3_kappa"]
    nus = cfg["utility_budgets"]
    Bs = sorted(k.B.unique())
    paths = []
    fig, axes = plt.subplots(1, len(Bs), figsize=(5.4 * len(Bs), 3.9), squeeze=False)
    for j, B in enumerate(Bs):
        ax = axes[0, j]
        kb = k[k.B == B]
        for v in ("U", "UV", "UVpen"):
            r = kb[kb.family.isin([f"{v}_n{n}" for n in nus])].copy()
            r["n"] = r.family.str.extract(r"_n(\d+)$").astype(int)
            r = r.sort_values("n")
            ax.plot(r.n, r.kappa, marker="o", lw=2, color=C3_COLORS[v], label=C3_LABEL[v])
            ax.fill_between(r.n, r.kappa_lo, r.kappa_hi, color=C3_COLORS[v], alpha=0.15, lw=0)
        for v in ("V", "valid_fifo_PRIV"):
            r = kb[kb.family == v]
            if len(r):
                ax.axhline(float(r.kappa.iloc[0]), color=C3_COLORS[v], ls="--", lw=1.6, label=C3_LABEL[v])
        ax.axhline(0, color=INK2, lw=0.9)
        ax.axhline(1, color=REF, ls=":", lw=1.2)
        ax.text(nus[0], 1.0, " oracle", va="bottom", color=INK2, fontsize=8)
        ax.text(nus[0], 0.0, " best heuristic h*", va="bottom", color=INK2, fontsize=8)
        ax.set_xscale("log", base=2); ax.set_xticks(nus, [str(n) for n in nus])
        ax.set_xlabel("utility-labelled training boards"); ax.set_ylabel("gap closed kappa")
        ax.set_title(f"B = {B}", fontsize=9.5)
    axes[0, 0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("C3 - learned memory manager on the frozen DPT (test boards; 95% board-bootstrap CI; manager seeds averaged)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    p = out / "fig_c3_label_efficiency.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)

    ks = tables["c3_kappa_by_setting"]
    n0 = cfg["tune_n_utility"]
    fams = [f"U_n{n0}", f"UV_n{n0}", f"UVpen_n{n0}", "V", "valid_fifo_PRIV", "fifo", "dedup_latest", "jump_priority", "removal_effect"]
    fig, axes = plt.subplots(1, len(Bs), figsize=(6.2 * len(Bs), 3.9), squeeze=False)
    for j, B in enumerate(Bs):
        ax = axes[0, j]
        sub = ks[ks.B == B]
        settings = [s for s in SETTING_LABEL if s in set(sub.setting)]
        w = 0.8 / len(fams)
        for i, f in enumerate(fams):
            r = sub[sub.family == f].set_index("setting").reindex(settings)
            base = f.split("_n")[0]
            col = C3_COLORS.get(base, "#d0cfca")
            ax.bar(np.arange(len(settings)) + (i - len(fams) / 2 + 0.5) * w, r.kappa, w, color=col,
                   edgecolor=SURFACE, label=f)
            ax.errorbar(np.arange(len(settings)) + (i - len(fams) / 2 + 0.5) * w, r.kappa,
                        yerr=[np.clip(r.kappa - r.kappa_lo, 0, None), np.clip(r.kappa_hi - r.kappa, 0, None)],
                        fmt="none", ecolor=INK2, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.9); ax.axhline(1, color=REF, ls=":", lw=1.2)
        ax.set_xticks(range(len(settings)), settings)
        ax.set_ylabel("gap closed kappa"); ax.set_title(f"B = {B}, managers at n = {n0} labelled boards", fontsize=9.5)
    axes[0, -1].legend(fontsize=6.5, ncol=2)
    fig.suptitle("C3 - gap closed by setting (heuristics < 0 means worse than the validation-chosen h*)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    p = out / "fig_c3_by_setting.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def c4_figure(out: Path, kg: pd.DataFrame) -> Path:
    """C4: kappa on test boards per setting group (original / short current regime) and budget."""
    _style()
    fams = ["U", "UV", "S", "S-noset", "SV", "S-div", "R", "RS", "jump_cover", "valid_fifo_PRIV", "jump_priority", "random"]
    cols = {"U": "#2a78d6", "UV": "#eb6834", "S": "#8a5cd1", "S-noset": "#c3a6ee", "SV": "#5b3a9e", "S-div": "#1baf7a", "R": "#e34948", "RS": "#9c1f1e",
            "jump_cover": "#e0a100", "valid_fifo_PRIV": "#b9b8b3", "jump_priority": "#52514e", "random": "#d0cfca"}
    panels = [(g, B) for g in ("original", "short") for B in sorted(kg.B.unique())]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.9), squeeze=False, sharey=True)
    for ax, (g, B) in zip(axes[0], panels):
        sub = kg[(kg.group == g) & (kg.B == B)].set_index("family").reindex(fams).dropna(subset=["kappa"])
        x = np.arange(len(sub))
        ax.bar(x, sub.kappa, 0.75, color=[cols[f] for f in sub.index])
        ax.errorbar(x, sub.kappa, yerr=[np.clip(sub.kappa - sub.kappa_lo, 0, None), np.clip(sub.kappa_hi - sub.kappa, 0, None)],
                    fmt="none", ecolor=INK2, lw=0.8)
        ax.axhline(0, color=INK2, lw=0.9); ax.axhline(1, color=REF, ls=":", lw=1.2)
        ax.set_xticks(x, sub.index, rotation=60, fontsize=7.5)
        ax.set_title(f"{g} settings, B = {B}", fontsize=9.5)
    axes[0, 0].set_ylabel("gap closed kappa (0 = best heuristic h*, 1 = oracle)")
    fig.suptitle("C4 (exploratory) - structure-aware memory selection, test boards (95% board-bootstrap CI)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    p = out / "fig_c4_kappa.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p
