"""Build and execute the Stage-2 results notebook (reads saved results only; reruns nothing).
Usage: python scripts/build_c_belief_stage2_nb.py"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Experiment C — Stage 2 results (confirmatory)

**What this notebook does.** It loads the saved Stage-2 results (`results/c_belief_stage2/`) and re-derives the
pre-registered tests, tables and figures. It does **not** rerun the experiment (that took ~10 CPU-hours;
`scripts/c_belief_stage2.py`).

**Status.** Confirmatory, pre-registered in `C_BELIEF_STAGE2.md` (git commit `78b2531`, committed before running;
SHA-256 of the protocol `427908100705e64c2e28b84178bc8a778408486c0177c799a584cb755257f392`).

**History, stated plainly.** Stage 0 did **not** meet its pre-registered GO rule. Stage 1 was an exploratory follow-up
(60 boards) that met its exploratory rule. Stage 2 tests the same frozen method on 100 new boards
(seeds 4,400,000–4,400,099) with DPT seeds 0 (primary), 1 and 2 (replication). Experiment A is untouched.

**Method tested (T-L-fact).** A frozen learned belief network → 32 boards sampled from its per-square marginals →
width-4 beam search over the whole history for the memory set (size ≤ B) with the best mean imagined return of the
frozen DPT. *The belief is learned; the selection is search, not a learned policy.*"""),
    code("""import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "results" / "c_belief_stage2").exists())
D = ROOT / "results" / "c_belief_stage2"
R = pd.read_csv(D / "rows.csv.gz"); rep = json.loads((D / "report.json").read_text())
R["fail"] = (R.J <= -60).astype(float)
R["group"] = np.where(R.setting.isin({"S1-NS-short", "S1-REC-short"}), "short", "original")
pd.set_option("display.width", 200)
print("rows:", len(R)); print(R.groupby("dpt_seed").board.nunique().rename("boards per DPT seed").to_string())
print("instances per DPT seed:", R.drop_duplicates(["dpt_seed","board","setting","p","B"]).groupby("dpt_seed").size().to_dict())"""),
    md("## 1. Pre-registered verdict"),
    code("""h1 = rep["H1"]
print("VERDICT:", rep["VERDICT"])
print(f"H1  T-L-fact - point IMAGINE (DPT seed 0): d = {h1['d']:+.2f}  95% CI [{h1['ci95'][0]:.2f}, {h1['ci95'][1]:.2f}]  p = {h1['p_two']:.4f}")
print(f"    failure rate {h1['fail_T-L-fact']:.3f} vs {h1['fail_point']:.3f}; diff CI upper {h1['fail_diff']['ci95'][1]:+.3f} (margin +0.01)")
rows = [{"hypothesis": k, "d": v["d"], "CI low": v["ci95"][0], "CI high": v["ci95"][1], "p Holm": v["p_holm"], "supported": v["supported"]}
        for k, v in rep["secondary_family"].items()]
rows += [{"hypothesis": f"Replication {k}: T-L-fact - point IMAGINE", "d": v["d"], "CI low": v["ci95"][0], "CI high": v["ci95"][1],
          "p Holm": v["p_holm"], "supported": v["replicates"]} for k, v in rep["replication"].items()]
pd.DataFrame(rows).round(4)"""),
    md("## 2. Independent re-check of the primary test from the raw rows"),
    code("""def boot(d, n=10_000, seed=2026):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.quantile(m, [0.025, 0.975])
out = []
for ds in sorted(R.dpt_seed.unique()):
    W = R[R.dpt_seed == ds].groupby(["board", "method"]).J.mean().unstack()
    for b in ["point IMAGINE", "T-legacy", "best fixed rule", "Bayesian IMAGINE"]:
        m, lo, hi = boot(W["T-L-fact"] - W[b]); out.append({"DPT seed": ds, "T-L-fact minus": b, "d": m, "CI low": lo, "CI high": hi,
                                                           "boards improved": float(((W["T-L-fact"] - W[b]) > 0).mean())})
pd.DataFrame(out).round(3)"""),
    md("## 3. Summary by method and DPT seed"),
    code("""agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), set_size=("size", "mean"), imagined_minus_true=("imag_minus_true", "mean"))
R.groupby(["dpt_seed", "method"]).agg(**agg).round(3).reset_index().sort_values(["dpt_seed", "J_mean"], ascending=[True, False])"""),
    md("## 4. Figures"),
    code("""ORDER = ["privileged greedy oracle", "T-L-fact", "T-legacy", "Bayesian IMAGINE", "point IMAGINE", "best fixed rule"]
BLUE, GRAY, INK, MUTED = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
seeds = sorted(R.dpt_seed.unique())
fig, axs = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 3.6), sharey=True, sharex=True)
for ax, ds in zip(np.atleast_1d(axs), seeds):
    W = R[R.dpt_seed == ds].groupby(["board", "method"]).J.mean().unstack()
    for i, m in enumerate(ORDER):
        mu, lo, hi = boot(W[m]); c = BLUE if m == "T-L-fact" else GRAY
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round"); ax.plot(mu, i, "o", ms=8, color=c, mec="#fcfcfb", mew=2)
        ax.text(hi + 0.2, i, f"{mu:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(ORDER)), ORDER); ax.invert_yaxis(); ax.grid(axis="x", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"DPT seed {ds}" + (" (primary)" if ds == 0 else ""), fontsize=10, color=INK, loc="left")
    ax.set_xlabel("mean true return per board (higher is better)")
fig.suptitle("Mean true return with 95% board-bootstrap CI (oracle = privileged upper bound)", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(); plt.show()"""),
    code("""W = R[R.dpt_seed == 0].groupby(["board", "method"]).J.mean().unstack()
d = (W["T-L-fact"] - W["point IMAGINE"]).sort_values().to_numpy()
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.bar(np.arange(len(d)), d, width=0.8, color=np.where(d >= 0, BLUE, "#eb6834"))
ax.axhline(0, color=MUTED, lw=1); ax.set_xlabel("board (sorted by difference)"); ax.set_ylabel("T-L-fact − point IMAGINE")
ax.set_title(f"DPT seed 0: per-board difference. Better on {np.mean(d > 0):.0%} of boards; median {np.median(d):+.2f}, mean {d.mean():+.2f}",
             fontsize=10, loc="left", color=INK)
ax.text(0, d.max(), "blue: T-L-fact better", ha="left", va="top", fontsize=8, color=INK)
ax.text(len(d) - 1, d.min(), "orange: point IMAGINE better", ha="right", va="bottom", fontsize=8, color=INK)
fig.tight_layout(); plt.show()"""),
    md("The mean gain is much larger than the median per-board gain: a large share of it comes from boards where point IMAGINE picks a very bad memory set. On roughly a quarter of boards point IMAGINE is better, mostly by small amounts."),
    code("""E = R[R.method.isin(["T-L-fact", "T-legacy", "Bayesian IMAGINE", "point IMAGINE"])].groupby(["method", "dpt_seed"]).imag_minus_true.mean().unstack()
E = E.loc[["T-L-fact", "T-legacy", "Bayesian IMAGINE", "point IMAGINE"]]
cols = ["#2a78d6", "#eb6834", "#1baf7a"]; x = np.arange(len(E)); w = 0.26
fig, ax = plt.subplots(figsize=(7, 3.2))
for j, ds in enumerate(E.columns):
    ax.bar(x + (j - 1) * w, E[ds], width=w - 0.03, color=cols[j], label=f"DPT seed {ds}")
ax.set_xticks(x, E.index); ax.set_ylabel("imagined − true return"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Optimism of the imagined score for the chosen set (closer to 0 is better)", fontsize=10, loc="left", color=INK)
ax.grid(axis="y", color="#e4e3df", lw=0.8); ax.set_axisbelow(True); fig.tight_layout(); plt.show()"""),
    md("## 5. Breakdowns (descriptive)"),
    code("""def contrast(T):
    W = T.groupby(["board", "method"]).J.mean().unstack(); m, lo, hi = boot(W["T-L-fact"] - W["point IMAGINE"]); return pd.Series({"d": m, "CI low": lo, "CI high": hi})
pd.concat({"history": R.groupby(["dpt_seed", "group"]).apply(contrast), "B": R.groupby(["dpt_seed", "B"]).apply(contrast),
           "slip p": R.groupby(["dpt_seed", "p"]).apply(contrast), "setting": R.groupby(["dpt_seed", "setting"]).apply(contrast)}).round(2)"""),
    code("""T = R.drop_duplicates(["dpt_seed", "board", "setting", "p"])
pd.DataFrame({k[4:]: [T[k].mean()] for k in T.columns if k.startswith("sec_")}, index=["mean CPU seconds per instance (both B)"]).round(2)"""),
    md("""## 6. What these results do and do not show

* **Shown (pre-registered, DPT seed 0, 100 new boards):** learned-belief imagined search gives a higher true return than
  point IMAGINE with fewer failures (H1), and beats the same search with the legacy belief (H2), the best fixed rule
  (H3) and Bayesian IMAGINE (H4). Because H2 holds the search fixed, the gain is attributable to the learned belief.
* **Mechanism:** the learned belief makes the imagined score of a memory set much less optimistic (section 4), so the
  search stops choosing sets that look good in imagination but fail on the true board.
* **Not shown:** a large gain on the typical board (the median per-board gain is well below the mean; see the per-board figure); that this is a fast or
  learned *policy* (it is search, ~11 CPU-s per instance vs < 1 s for the comparators); generalisation beyond this
  environment family, N = 30, H = 32 and these three DPT seeds."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
path = ROOT / "notebooks" / "c_belief_stage2_results.ipynb"
nbf.write(nb, path); print("wrote", path)
