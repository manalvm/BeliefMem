"""Build the standalone Kaggle notebook notebooks/kaggle/16_g3_metaothello_room_check.ipynb (no dataset needed:
the two source files are written by the notebook itself). Usage: python scripts/build_mo_room_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "boardmem"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# G3-MO — feasibility ("room") check of BeliefMem on MetaOthello
**Generator statistics only.** No agent is trained and no memory-selection method is run, so nothing here touches any
future validation or test data.

**Question.** BeliefMem can only beat the point belief (BoardMem's point IMAGINE belief: the newest evidence decides)
in histories where the **current** hidden rule can be identified from the history **but the point belief gets it
wrong**. This notebook measures how often that happens ("room") on MetaOthello rule variants
(Chawla, Hall, Lovato, ICML 2026): Classic, NoMidFlip, DelFlank. Iago is excluded because it only permutes move tokens.

**Reference.** The same check on Dark Room gave room = **0.5 %** at H = 32 and **3.6 %** at H = 100.

**Decision rule (stated before the full run).** Primary number: room vs the point belief, H = 32, pooled over the 5 settings.
| room | decision |
|---|---|
| ≥ 10 % | GO |
| 5 – 10 % | GREY |
| < 5 % | NO-GO for the *belief* part of BeliefMem on this environment |
"""),
    code('''# ======================= USER SETTINGS =======================
MODE = "full"          # "full" = the recorded check | "quick" = smoke test (seconds)
CROSSCHECK = True      # needs Kaggle internet ON: installs the official MetaOthello engine (MIT) and compares move by move
# =============================================================
CFG = {"full":  {"games": 3000, "inst": 2000, "pos": 2000, "seed": 7_700_000, "xgames": 100},
       "quick": {"games": 100,  "inst": 100,  "pos": 100,  "seed": 9_970_000, "xgames": 5}}[MODE]
import os, sys, time, json, platform
from pathlib import Path
WORK = Path(os.environ.get("BOARDMEM_WORK_DIR", "/kaggle/working" if Path("/kaggle").exists() else "."))
OUT = WORK / f"g3_mo_room_{MODE}"; OUT.mkdir(parents=True, exist_ok=True)
PKG = WORK / "mo_src" / "boardmem_mo"; PKG.mkdir(parents=True, exist_ok=True)
(PKG / "__init__.py").write_text("")
sys.path.insert(0, str(PKG.parent))
print(MODE, CFG, platform.python_version())'''),
    md("## 1. Source code (written to disk, identical to `src/boardmem/metaothello_env.py` and `metaothello_room.py`)"),
    code("%%writefile {PKG}/metaothello_env.py\n" + (SRC / "metaothello_env.py").read_text()),
    code("%%writefile {PKG}/metaothello_room.py\n" + (SRC / "metaothello_room.py").read_text()),
    code('''import importlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
import boardmem_mo.metaothello_env as E, boardmem_mo.metaothello_room as M
importlib.reload(E); importlib.reload(M)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
LOG = []
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); LOG.append(s)'''),
    md("""## 2. Engine cross-check against the official MetaOthello engine (optional)
Our engine is re-implemented from the published rules. When Kaggle internet is ON, this cell installs the official
package at a pinned commit and compares, on positions reached by our engine:
- the full set of valid moves;
- the next board for every valid move.

All mismatch counts must be 0. If internet is OFF, the cell says so and the check is reported as not run."""),
    code('''XCHECK = {"status": "not run"}
if CROSSCHECK:
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                        "git+https://github.com/aviralchawla/metaothello@5c9869d52847bab718ca958d7ed8270956ee1320"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        t = time.time(); res = E.crosscheck_official(CFG["xgames"], seed=CFG["seed"] + 999)
        ok = all(v["valid_set_mismatch"] == 0 and v["next_board_mismatch"] == 0 for v in res.values())
        XCHECK = {"status": "PASS" if ok else "FAIL", "detail": res, "seconds": round(time.time() - t, 1)}
    else:
        XCHECK = {"status": "not run (install failed: internet off?)", "stderr": r.stderr[-500:]}
print(json.dumps(XCHECK, indent=1))'''),
    md("## 3. Transition pool and how informative a single transition is"),
    code('''t0 = time.time()
POOL = M.build_pool(CFG["games"], CFG["seed"], log=log)
INF = M.informativeness(POOL)
log(f"pool built in {time.time() - t0:.0f} s")
display(INF)
for v, p in POOL.items():
    s, c = np.unique(p["C"], axis=0, return_counts=True)
    print(f"{v:10s} consistent-set patterns (classic, nomidflip, delflank):",
          {tuple(int(z) for z in x): f"{100 * n / c.sum():.1f}%" for x, n in zip(s, c)})'''),
    md("""**How to read the patterns.**
- A transition can be consistent with exactly one rule (decisive).
- Or it can be consistent with {Classic, NoMidFlip}: the move flanked lines of at most 2 pieces, so both rules give the same board.

If no transition is ever consistent with only a *wrong* rule, the evidence is noise-free. The newest decisive
transition then always names the rule that was active when it was recorded."""),
    md("## 4. Room: identifiable current rule but wrong / uninformative belief"),
    code('''t0 = time.time()
R = pd.concat([M.instances(POOL, H, CFG["inst"], CFG["seed"] + 1) for H in (32, 100)], ignore_index=True)
log(f"{len(R)} instances in {time.time() - t0:.0f} s")
cols = ["identifiable", "point_ok", "point_elim_ok", "bayes16_ok", "bayesinf_ok",
        "room_vs_point", "room_vs_point_elim", "room_vs_bayes16", "room_vs_bayesinf"]
BY_SETTING = (R.groupby(["H", "setting"])[cols].mean() * 100).round(1)
POOLED = (R.groupby("H")[cols].mean() * 100).round(1)
display(BY_SETTING); display(POOLED)
display((R[R.setting != "S1"].groupby(["H", "pair"])[["identifiable", "room_vs_point", "room_vs_bayes16"]].mean() * 100).round(1))'''),
    code('''summary = {}
for H in (32, 100):
    x = R[R.H == H].room_vs_point.to_numpy()
    lo, hi = M.boot_ci(x)
    summary[f"H{H}"] = {"room_vs_point_pct": round(100 * x.mean(), 2), "ci95_pct": [round(100 * lo, 2), round(100 * hi, 2)]}
r32 = summary["H32"]["room_vs_point_pct"]
DECISION = "GO" if r32 >= 10 else ("GREY" if r32 >= 5 else "NO-GO (belief part)")
summary["decision_H32"] = DECISION
summary["darkroom_reference_pct"] = {"H32": 0.5, "H100": 3.6}
print(json.dumps(summary, indent=1))'''),
    code('''fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for a, H in zip(ax, (32, 100)):
    d = BY_SETTING.loc[H]
    xs = np.arange(len(d)); w = 0.27
    a.bar(xs - w, d["identifiable"], w, label="current rule identifiable", color="#9db4c0")
    a.bar(xs, d["room_vs_point"], w, label="room vs point belief", color="#c0392b")
    a.bar(xs + w, d["room_vs_bayes16"], w, label="room vs Bayes (tau 16)", color="#2e86c1")
    a.set_xticks(xs); a.set_xticklabels(d.index, rotation=20); a.set_title(f"MetaOthello, H = {H}")
    a.axhline(10, ls="--", c="k", lw=0.8); a.set_ylabel("% of instances")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "room_by_setting.png", dpi=150); plt.show()'''),
    md("""## 5. Stakes: what a wrong rule costs (agent-free)
On positions of the true rule, a player that moves greedily (maximum disc difference) under a *believed* rule:
- illegal-move rate under the true rule;
- value regret when the move is legal;
- how often it picks the same move as a player that knows the true rule."""),
    code('''t0 = time.time(); ST = M.stakes(POOL, CFG["pos"], CFG["seed"] + 2); log(f"stakes in {time.time() - t0:.0f} s"); display(ST)'''),
    md("## 6. Save"),
    code('''INF.to_csv(OUT / "informativeness.csv", index=False); R.to_csv(OUT / "instances.csv.gz", index=False)
BY_SETTING.to_csv(OUT / "room_by_setting.csv"); POOLED.to_csv(OUT / "room_pooled.csv"); ST.to_csv(OUT / "stakes.csv", index=False)
(OUT / "report.json").write_text(json.dumps({"mode": MODE, "cfg": CFG, "crosscheck": XCHECK, "summary": summary,
                                             "pooled": POOLED.reset_index().to_dict("records")}, indent=1, default=str))
(OUT / "log.txt").write_text("\\n".join(LOG))
import shutil; z = shutil.make_archive(str(WORK / f"16_g3_metaothello_room_{MODE}"), "zip", OUT)
print(z); print(json.dumps(summary, indent=1)); print("cross-check:", XCHECK["status"])'''),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "kaggle" / "16_g3_metaothello_room_check.ipynb"
nbf.write(nb, out)
print(out)
