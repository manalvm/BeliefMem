"""Build the standalone Kaggle notebook notebooks/kaggle/17_g3_bandit_room_check.ipynb (no dataset needed: the source
file is written by the notebook itself). Usage: python scripts/build_bandit_room_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# G3-BANDIT — feasibility ("room") check of BeliefMem on the DPT bandit with hidden changes
**Generator statistics only.** No agent is trained and no memory-selection method is run.

**Environment.** The DPT paper's multi-armed bandit:
- 5 arms, arm means ~ U[0, 1], reward noise N(0, 0.3²);
- DPT's Dirichlet roll-in of the history;
- the arm means change, unannounced, inside the history, with BoardMem's settings and phase lengths.

**Question.** How often does the best achievable belief pick the true best arm while BoardMem's point belief (newest
evidence decides) does not? Unlike Dark Room and MetaOthello, the evidence here is **noisy**: a single reward can mislead.

**Beliefs compared** (each picks the arm with the highest estimated current mean):
- **point:** the newest reward of each arm;
- **mean:** stationary sample mean (ignores changes);
- **Bayes τ:** age-discounted Gaussian posterior, BoardMem's hand-made change-robust belief;
- **IDEAL:** exact Bayesian model average over the 5 settings, i.e. what a learned belief can at best reach;
- **oracle:** knows where the last change happened (upper bound).

**Primary number (stated before the full run).** Net room vs point at H = 32 = % of instances (IDEAL right & point wrong) − % (point right & IDEAL wrong).
| net room | decision |
|---|---|
| ≥ 10 % | GO |
| 5 – 10 % | GREY |
| < 5 % | NO-GO |

The same number is reported for H = 100 and for H = 500 (DPT's own context length).

**References.** Dark Room: 0.5 % (H = 32), 3.6 % (H = 100). MetaOthello: 0.0 % / 0.0 %.
"""),
    code('''# ======================= USER SETTINGS =======================
MODE = "full"          # "full" = the recorded check | "quick" = smoke test (seconds)
# =============================================================
CFG = {"full": {"inst": 4000, "seed": 7_800_000}, "quick": {"inst": 100, "seed": 9_980_000}}[MODE]
HS = (32, 100, 500)
import os, sys, time, json, platform
from pathlib import Path
WORK = Path(os.environ.get("BOARDMEM_WORK_DIR", "/kaggle/working" if Path("/kaggle").exists() else "."))
OUT = WORK / f"g3_bandit_room_{MODE}"; OUT.mkdir(parents=True, exist_ok=True)
PKG = WORK / "bandit_src"; PKG.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(PKG))
print(MODE, CFG, platform.python_version())'''),
    md("## 1. Source code (written to disk, identical to `src/boardmem/bandit_room.py`)"),
    code("%%writefile {PKG}/bandit_room.py\n" + (ROOT / "src" / "boardmem" / "bandit_room.py").read_text()),
    code('''import importlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
import bandit_room as B; importlib.reload(B)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
t0 = time.time()
R = pd.concat([B.instances(H, CFG["inst"], CFG["seed"]) for H in HS], ignore_index=True)
print(f"{len(R)} instances in {time.time() - t0:.0f} s")'''),
    md("## 2. How often each belief picks the true best arm (%)"),
    code('''OK = [c for c in R if c.endswith("_ok")]
ACC_SET = (R.groupby(["H", "setting"])[OK].mean() * 100).round(1); ACC = (R.groupby("H")[OK].mean() * 100).round(1)
display(ACC_SET); display(ACC)'''),
    md("## 3. Mean regret (best arm mean − chosen arm mean; lower is better)"),
    code('''RG = [c for c in R if c.endswith("_regret")]
REG = R.groupby("H")[RG].mean().round(4); display(REG); display(R.groupby(["H", "setting"])[RG].mean().round(4))'''),
    md("## 4. Room (net %, IDEAL vs each simple belief) and the decision"),
    code('''RM = [c for c in R if c.startswith("room_vs_")]
ROOM_SET = (R.groupby(["H", "setting"])[RM].mean() * 100).round(1); ROOM = (R.groupby("H")[RM].mean() * 100).round(1)
display(ROOM_SET); display(ROOM)
summary = {}
for H in HS:
    x = R[R.H == H].room_vs_point.to_numpy(); lo, hi = B.boot_ci(x)
    g = R[R.H == H].regret_gain_vs_point.to_numpy(); glo, ghi = B.boot_ci(g)
    summary[f"H{H}"] = {"net_room_vs_point_pct": round(100 * x.mean(), 2), "ci95_pct": [round(100 * lo, 2), round(100 * hi, 2)],
                        "net_room_vs_bayes16_pct": round(100 * R[R.H == H].room_vs_bayes16.mean(), 2),
                        "regret_reduction_vs_point": round(float(g.mean()), 4), "regret_ci95": [round(glo, 4), round(ghi, 4)]}
r32 = summary["H32"]["net_room_vs_point_pct"]
summary["decision_H32"] = "GO" if r32 >= 10 else ("GREY" if r32 >= 5 else "NO-GO")
summary["decision_H100"] = "GO" if summary["H100"]["net_room_vs_point_pct"] >= 10 else ("GREY" if summary["H100"]["net_room_vs_point_pct"] >= 5 else "NO-GO")
summary["references_pct"] = {"darkroom": {"H32": 0.5, "H100": 3.6}, "metaothello": {"H32": 0.0, "H100": 0.0}}
print(json.dumps(summary, indent=1))'''),
    code('''fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
for a, H in zip(ax, HS):
    d = ROOM_SET.loc[H]; xs = np.arange(len(d)); w = 0.38
    a.bar(xs - w / 2, d["room_vs_point"], w, label="vs point belief", color="#c0392b")
    a.bar(xs + w / 2, d["room_vs_bayes16"], w, label="vs Bayes (tau 16)", color="#2e86c1")
    a.axhline(10, ls="--", c="k", lw=0.8); a.axhline(0, c="k", lw=0.5)
    a.set_xticks(xs); a.set_xticklabels(d.index, rotation=20); a.set_title(f"bandit, H = {H}")
ax[0].set_ylabel("net room (% of instances)"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "room_by_setting.png", dpi=150); plt.show()
plt.figure(figsize=(6.5, 3.4))
envs = ["Dark Room", "MetaOthello", "Bandit"]
for j, H in enumerate((32, 100)):
    v = [ {32: 0.5, 100: 3.6}[H], 0.0, summary[f"H{H}"]["net_room_vs_point_pct"] ]
    plt.bar(np.arange(3) + (j - 0.5) * 0.38, v, 0.38, label=f"H = {H}")
plt.xticks(range(3), envs); plt.axhline(10, ls="--", c="k", lw=0.8); plt.ylabel("room vs point (%)"); plt.legend()
plt.title("Where can a better belief help?"); plt.tight_layout(); plt.savefig(OUT / "room_three_envs.png", dpi=150); plt.show()'''),
    md("## 5. Save"),
    code('''R.to_csv(OUT / "instances.csv.gz", index=False); ACC_SET.to_csv(OUT / "accuracy_by_setting.csv")
ROOM_SET.to_csv(OUT / "room_by_setting.csv"); ROOM.to_csv(OUT / "room_pooled.csv"); REG.to_csv(OUT / "regret_pooled.csv")
(OUT / "report.json").write_text(json.dumps({"mode": MODE, "cfg": CFG, "summary": summary,
                                             "accuracy": ACC.reset_index().to_dict("records")}, indent=1, default=str))
import shutil; z = shutil.make_archive(str(WORK / f"17_g3_bandit_room_{MODE}"), "zip", OUT); print(z); print(json.dumps(summary, indent=1))'''),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "kaggle" / "17_g3_bandit_room_check.ipynb"
nbf.write(nb, out)
print(out)
