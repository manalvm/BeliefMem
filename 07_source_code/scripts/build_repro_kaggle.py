"""Build the Kaggle reproduction package for BoardMem:
  notebooks/kaggle/01..13_*.ipynb   (one notebook per main experiment; 03 = the pre-registered Experiment A notebook, unchanged)
  dist/kaggle_repro/boardmem_repro.zip   (the single Kaggle Dataset all notebooks use)
  dist/kaggle_repro/README_KAGGLE.md
Usage: python scripts/build_repro_kaggle.py   (the git tree must be clean: the ZIP records the commit)"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks" / "kaggle"
OUT = ROOT / "dist" / "kaggle_repro"
EXCLUDE_TOP = ("results/", "external/", "dist/", "notebooks/kaggle/")

# ---------------------------------------------------------------------------------------------------------- shared cells
SETUP = r'''
import os, sys, json, time, shutil, zipfile, subprocess, importlib.util, platform, hashlib, signal, threading
from pathlib import Path
INPUT = Path(os.environ.get("BOARDMEM_INPUT_DIR", "/kaggle/input"))
WORK = Path(os.environ.get("BOARDMEM_WORK_DIR", "/kaggle/working")); WORK.mkdir(parents=True, exist_ok=True)
PROJ = WORK / ("boardmem" if MODE == "full" else "boardmem_quick")   # quick and full never share files
is_bundle = lambda p: (p / "BOARDMEM_REPRO_BUNDLE").is_file() and not (p / "results").exists()

def locate():
    found = []
    for base in (INPUT, WORK):
        if not base.exists(): continue
        for dp, dn, fn in os.walk(base):
            p = Path(dp)
            if p in (WORK / "boardmem", WORK / "boardmem_quick") or p.name.startswith("results"): dn[:] = []; continue
            if is_bundle(p): found.append(("dir", p)); dn[:] = []; continue
            if "boardmem_repro.zip" in fn: found.append(("zip", p / "boardmem_repro.zip"))
            if len(p.relative_to(base).parts) >= 6: dn[:] = []
    if not found: raise FileNotFoundError("Add the Kaggle Dataset made from boardmem_repro.zip (Add Input) and re-run.")
    kind, src = sorted(found, key=lambda x: x[0] != "dir")[0]
    keep = PROJ / "results"; tmp_keep = WORK / "_keep_results"
    if keep.exists(): shutil.rmtree(tmp_keep, ignore_errors=True); shutil.move(str(keep), str(tmp_keep))
    shutil.rmtree(PROJ, ignore_errors=True)
    if kind == "dir":
        shutil.copytree(src, PROJ, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        tmp = WORK / "_x"; shutil.rmtree(tmp, ignore_errors=True); zipfile.ZipFile(src).extractall(tmp)
        inner = next(p for p in [tmp, *tmp.iterdir()] if is_bundle(p)); shutil.move(str(inner), str(PROJ)); shutil.rmtree(tmp, ignore_errors=True)
    if tmp_keep.exists(): shutil.move(str(tmp_keep), str(keep))   # results of this session are never deleted by re-running setup
    return kind, src

kind, src = locate(); print("project:", kind, src, "->", PROJ)
need = [m for m in ("numpy", "pandas", "scipy", "matplotlib", "yaml", "torch", "gymnasium", "pytest") if importlib.util.find_spec(m) is None]
if need:
    pkg = {"yaml": "PyYAML"}
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(PROJ / "wheels"), *[pkg.get(m, m) for m in need]], capture_output=True, text=True)
    if r.returncode: r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *[pkg.get(m, m) for m in need]], capture_output=True, text=True)
    print("installed", need, "rc", r.returncode, r.stderr[-300:])
SRC = [str(PROJ / "src"), str(PROJ / "third_party" / "smart-dice-rl" / "src"), str(PROJ / "scripts")]
for s in SRC:
    if s not in sys.path: sys.path.insert(0, s)
os.environ["PYTHONPATH"] = os.pathsep.join(SRC + [os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd, yaml, torch, scipy, matplotlib
import matplotlib.pyplot as plt
try: get_ipython().run_line_magic("matplotlib", "inline")   # figures inline; subprocesses keep MPLBACKEND=Agg
except NameError: pass
import boardmem, smart_dice
from IPython.display import display, Markdown, Image
assert Path(boardmem.__file__).resolve().is_relative_to(PROJ.resolve())
WORKERS = WORKERS or os.cpu_count() or 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RES = PROJ / "results"; RES.mkdir(parents=True, exist_ok=True)
INFO = {"notebook": NOTEBOOK, "mode": MODE, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "torch": torch.__version__, "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "cpu_count": os.cpu_count(), "workers": WORKERS, "commit": (PROJ / "COMMIT").read_text().strip(),
        "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
print(json.dumps(INFO, indent=1))
if MODE == "quick": display(Markdown("> **QUICK MODE** - pipeline check on reserved non-study seeds; numbers are **NOT** results."))
'''

INTEGRITY = r'''
# Integrity checks: frozen checkpoints and pre-registered protocols are exactly the committed ones
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CHK = {}
for line in open(PROJ / "checkpoints" / "SHA256SUMS"):
    h, name = line.split(); CHK[f"checkpoint {name}"] = sha(PROJ / "checkpoints" / name) == h
for name, h in json.loads((PROJ / "reference" / "FROZEN_SHA256.json").read_text()).items():
    CHK[name] = sha(PROJ / name) == h
display(pd.Series(CHK, name="sha256 ok").to_frame())
assert all(CHK.values()), "a frozen file differs from the committed version - do not run"
if RUN_TESTS:
    for name, d in (("smart_dice", PROJ / "third_party" / "smart-dice-rl"), ("boardmem", PROJ)):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests"], cwd=d,
                           capture_output=True, text=True, env={**os.environ})
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
        print(name, "tests ->", last); INFO[f"tests_{name}"] = last
        assert r.returncode == 0, f"{name} tests failed"
'''

HELPERS = r'''
def restore(exp_dirs):
    """Resume: copy finished files of a previous (stopped) version of THIS notebook, attached via Add Input -> Notebook Output."""
    n = 0
    for dp, dn, fn in os.walk(INPUT):
        p = Path(dp)
        if p.name in exp_dirs and p.parent.name == "results" and p.parent.parent.name == PROJ.name:
            for f in p.rglob("*"):
                if f.is_file() and not f.name.endswith(".tmp"):
                    dst = RES / p.name / f.relative_to(p)
                    if not dst.exists(): dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
            dn[:] = []
    print("restored files from previous runs:", n); return n

def run(cmd, budget_h, quiet=("nested tensor", "_nested_tensor_from_mask")):
    """Run a committed script, stream its log, stop it cleanly after budget_h hours (finished work is kept)."""
    print("$", " ".join(map(str, cmd)), flush=True); t0 = time.time()
    p = subprocess.Popen(list(map(str, cmd)), cwd=PROJ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1"}, start_new_session=True)
    timer = threading.Timer(budget_h * 3600, lambda: os.killpg(p.pid, signal.SIGTERM)); timer.start()
    for line in p.stdout:
        if not any(q in line for q in quiet): print(line, end="", flush=True)
    rc = p.wait(); timer.cancel(); mins = round((time.time() - t0) / 60, 1)
    INFO.setdefault("stages", {})[" ".join(map(str, cmd[1:4]))] = {"rc": rc, "minutes": mins}
    if rc != 0:
        display(Markdown(f"> **Run stopped (rc={rc}, {mins} min).** Finished work is saved. Commit this version, then create a "
                         "new version with this version's output attached (Add Input -> Notebook Output Files) and run again: "
                         "it continues where it stopped."))
    return rc == 0

def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items(): out.update(flat(v, f"{pre}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d): out.update(flat(v, f"{pre}{i}."))
    else:
        out[pre[:-1]] = d
    return out

def compare_json(ref_path, new_path, keys=None):
    """Reference comparison: every numeric/text leaf of the reference report vs the reproduced one."""
    if MODE == "quick": print("quick mode: no reference comparison (different boards)"); return None
    if not Path(new_path).exists(): print("no reproduced report yet"); return None
    a, b = flat(json.loads(Path(ref_path).read_text())), flat(json.loads(Path(new_path).read_text()))
    rows = []
    for k, v in a.items():
        if keys and not any(k.startswith(x) for x in keys): continue
        w = b.get(k, "<missing>")
        num = isinstance(v, (int, float)) and isinstance(w, (int, float)) and not isinstance(v, bool)
        rows.append({"key": k, "reference": v, "reproduced": w, "abs_diff": abs(v - w) if num else None,
                     "match": (abs(v - w) <= 1e-6 * max(1, abs(v))) if num else (v == w)})
    df = pd.DataFrame(rows); n_bad = int((~df.match.astype(bool)).sum())
    print(f"{len(df)} reference values compared; {len(df) - n_bad} identical, {n_bad} different "
          "('minutes'/timing keys are expected to differ)")
    return df

def export(exp_dirs, skip=("train_examples.pkl",)):
    INFO["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    (RES / f"RUN_INFO_{NOTEBOOK}.json").write_text(json.dumps(INFO, indent=2, default=str))
    zp = WORK / f"{NOTEBOOK}_results_{MODE}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(RES / f"RUN_INFO_{NOTEBOOK}.json", f"RUN_INFO_{NOTEBOOK}.json")
        for e in exp_dirs:
            for f in sorted((RES / e).rglob("*")):
                if f.is_file() and f.name not in skip and not f.name.endswith(".tmp"): z.write(f, f.relative_to(RES))
    print(zp, round(zp.stat().st_size / 1e6, 1), "MB  (the full working folder is also kept as notebook output)")

INK, MUTED, BLUE, GRAY = "#0b0b0b", "#52514e", "#2a78d6", "#8a8984"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "xtick.color": MUTED, "ytick.color": MUTED})

def boot(d, n=10_000, seed=2026):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.quantile(m, [0.025, 0.975])

def method_plot(R, title, highlight=None, by="board"):
    """Mean true return per method with 95% board-bootstrap CI."""
    W = R.groupby([by, "method"]).J.mean().unstack()
    order = W.mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(order) + 1.2))
    for i, m in enumerate(order):
        mu, lo, hi = boot(W[m].dropna()); c = BLUE if m == highlight else GRAY
        ax.plot([lo, hi], [i, i], color=c, lw=2); ax.plot(mu, i, "o", ms=8, color=c, mec="#fcfcfb", mew=2)
        ax.text(hi, i - 0.25, f" {mu:.2f}", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), order); ax.invert_yaxis(); ax.grid(axis="x", color="#e4e3df"); ax.set_axisbelow(True)
    ax.set_xlabel("mean true return per board (higher is better)"); ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.tight_layout(); plt.show()
'''


def settings(extra: str, mode_note: str) -> str:
    return f'''# ======================= USER SETTINGS =======================
MODE = "quick"          # "quick" = pipeline check (minutes, reserved seeds, NOT results) | "full" = the original experiment
WORKERS = None          # None = all CPU cores (Kaggle: 4)
RUN_TESTS = True        # unit tests of both packages; the notebook stops if any test fails
TIME_BUDGET_H = 11.0    # stop the experiment cleanly after this many hours (Kaggle sessions end at 12 h); resume = re-run
{extra}# =============================================================
assert MODE in ("quick", "full")
# {mode_note}'''


NOTEBOOKS: dict[str, dict] = {}


def nb(key, title, cells):
    NOTEBOOKS[key] = {"title": title, "cells": cells}


md = lambda s: ("md", s.strip("\n"))
code = lambda s: ("code", s.strip("\n"))

# ---------------------------------------------------------------------------------------------- 01 DPT training + G2
nb("01_dpt_training_and_g2", "DPT training and gate G2", [
    md(r'''
# 01 — DPT pretraining and gate G2 (does the frozen DPT learn from its memory?)

**Purpose.** Train the six Decision-Pretrained Transformer backbones used by every BoardMem experiment
(stationary + non-stationary, seeds 0/1/2; 20,000 steps, 4,000 training boards, batch 256) and run the G2
in-context checks (own memory vs no memory vs another board's memory, k-curve) on 100 test boards per slip level.

**Frozen originals.** The checkpoints actually used by all later experiments are bundled in `checkpoints/`
(SHA-256 verified below). They are byte-identical to the ones trained in the original Kaggle run of this pipeline.
GPU training is not bit-reproducible, so a retrained model will differ slightly; G2 is therefore run on **both** the
retrained models and the frozen originals (the latter must reproduce the reference G2 table).

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x1** (training); CPU would take many times longer |
| Full | 6 models x ~55 min (measured on Kaggle T4) + G2 ~1 min each = **~5.6 h** |
| Quick | 1 model, 300 steps, 100 boards, G2 on 4 boards: ~10 min |
| Resume | training writes a resume checkpoint every 1,000 steps; finished models are skipped |
| Output | `results/dpt/*.pt` (retrained), `g2_retrained_*.csv`, `g2_frozen_*.csv`, `icl_*.csv`, `01_dpt_training_and_g2_results_full.zip` |
'''),
    md("## 1. Settings and setup"),
    code(settings('DPT_VARIANTS = ["stationary", "nonstationary"]\nDPT_SEEDS = [0, 1, 2]       # full mode; quick uses [0]\nRUN_TRAINING = True         # False = only G2 on the frozen bundled checkpoints\n',
                  "Full = the original configuration (DPTConfig defaults: d_model 128, 4 layers, 4 heads, lr 3e-4, 20k steps, 4,000 boards)")),
    code('NOTEBOOK = "01_dpt_training_and_g2"\n' + SETUP),
    code(INTEGRITY),
    code(HELPERS),
    md("## 2. Model architecture (from `src/boardmem/dpt.py`)"),
    code(r'''
import inspect
from boardmem.dpt import DPTConfig, DPTAgent, train_dpt
from boardmem.dpt_eval import icl_checks, g2_summary
print(inspect.getsource(DPTConfig))
ag = DPTAgent(str(PROJ / "checkpoints" / "dpt_stationary_N30_seed0.pt"), device=DEVICE)
print(ag.model); print("parameters:", f"{sum(p.numel() for p in ag.model.parameters()):,}")
'''),
    md("## 3. Training (data generation is inside `train_dpt`: procedurally generated boards, slips and regime changes from `smart_dice`)"),
    code(r'''
OUTD = RES / "dpt"; OUTD.mkdir(parents=True, exist_ok=True)
restore(["dpt"])
CKPTS = {}; t_start = time.time()
if RUN_TRAINING:
    for variant in DPT_VARIANTS:
        for seed in (DPT_SEEDS if MODE == "full" else [0]):
            if (time.time() - t_start) / 3600 > TIME_BUDGET_H - 1.0:
                display(Markdown(f"> time budget reached before `{variant}` seed {seed}: commit, attach this output, run again to continue")); break
            cfg = DPTConfig(variant=variant, seed=seed, steps=20_000 if MODE == "full" else 300,
                            n_train_boards=4000 if MODE == "full" else 100, batch_size=256 if MODE == "full" else 64)
            t = time.time()
            CKPTS[(variant, seed)] = train_dpt(cfg, OUTD, device=DEVICE, log_every=2000 if MODE == "full" else 100,
                                               ckpt_every=1000 if MODE == "full" else 100)
            INFO.setdefault("stages", {})[f"train_{variant}_{seed}"] = round(time.time() - t, 1)
print(CKPTS)
'''),
    md("## 4. Gate G2 — retrained models and frozen originals"),
    code(r'''
nb_g2 = 100 if MODE == "full" else 4
G2 = {}
targets = {("retrained",) + k: v for k, v in CKPTS.items()}
for f in sorted((PROJ / "checkpoints").glob("dpt_*_seed*.pt")):
    v, s = f.stem.split("_")[1], int(f.stem[-1])
    if MODE == "full" or (v, s) == ("stationary", 0): targets[("frozen", v, s)] = f
for (src_, v, s), ck in targets.items():
    df = icl_checks(DPTAgent(str(ck), device=DEVICE), 30, n_boards=nb_g2)
    tag = f"{src_}_{v}_seed{s}"
    df.to_csv(OUTD / f"icl_{tag}.csv", index=False)
    G2[(src_, v, s)] = g2_summary(df); G2[(src_, v, s)].to_csv(OUTD / f"g2_{tag}.csv", index=False)
    display(Markdown(f"**{src_} {v} seed {s}** - G2 pass: {bool(G2[(src_, v, s)].G2_pass.all())}" + (" (quick mode: 4 boards, too few for G2 to pass)" if MODE == "quick" else "")))
    display(G2[(src_, v, s)][["p", "J_opt", "J_full", "J_empty", "J_swapped", "full_minus_empty", "full_minus_empty_ci", "full_minus_swapped_ci", "G2_pass"]].round(2))
'''),
    code(r'''
# Figure: return with own memory vs no memory vs another board's memory (frozen stationary seed 0)
k = ("frozen", "stationary", 0)
if k in G2:
    g = G2[k]; x = np.arange(len(g)); w = 0.26
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for j, (col, lab, c) in enumerate([("J_full", "own memory", BLUE), ("J_empty", "no memory", "#eb6834"), ("J_swapped", "another board's memory", "#1baf7a")]):
        ax.bar(x + (j - 1) * w, g[col], width=w - 0.03, color=c, label=lab)
    ax.set_xticks(x, [f"slip p={p}" for p in g.p]); ax.set_ylabel("mean return J (higher is better)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("G2: the frozen DPT reads what its memories say", loc="left", fontsize=10); ax.grid(axis="y", color="#e4e3df"); fig.tight_layout(); plt.show()
'''),
    md("## 5. Reference comparison (frozen originals vs the original Kaggle run) and export"),
    code(r'''
if MODE == "full":
    rows = []
    for f in sorted((PROJ / "reference" / "g2").glob("g2_*.csv")):
        v, s = f.stem.split("_")[1], int(f.stem[-1]); ref = pd.read_csv(f)
        new = G2.get(("frozen", v, s))
        if new is None: continue
        for c in ("J_full", "J_empty", "J_swapped", "full_minus_empty"):
            rows.append({"model": f"{v} seed {s}", "column": c, "max_abs_diff": float(np.max(np.abs(ref[c].to_numpy() - new[c].to_numpy())))})
    display(pd.DataFrame(rows).round(6))
    ret = {k: G2[k] for k in G2 if k[0] == "retrained"}
    if ret: display(Markdown("Retrained models (not bit-identical to the frozen ones): G2 pass = " + ", ".join(f"{k[1]} s{k[2]}: {bool(v.G2_pass.all())}" for k, v in ret.items())))
export(["dpt"])
'''),
])

# ---------------------------------------------------------------------------------------------- 02 C1/C2
nb("02_c1_c2_oracle_gap", "C1/C2 oracle gap and staleness decomposition", [
    md(r'''
# 02 — C1 / C2: how far are memory heuristics from the best memory set, and why?

**Purpose.** For a frozen agent with a memory budget B, compare the best memory set (exact enumeration for small
cases, greedy/beam search otherwise) with four causal heuristics (fifo, dedup_latest, jump_priority, removal_effect;
the best one h* chosen on validation boards), and decompose the post-change loss into stale-memory imitation vs poor
choice among valid memories (C2) and the stale-vs-harmful relation (H2c). Two agents, exactly as in the original study:

* **Part A** — BayesPlanner information-reference agent, `configs/pilot.yaml` `full` (H = 16/64, B = 4..32, 50 validation +
  100 test boards).
* **Part B** — the frozen DPT (stationary seed 0, bundled), `configs/pilot.yaml` `dpt` (H = 16/32, B = 4/8/16, 25 + 50 boards).

Both parts run the committed script `scripts/run_pilot.py` unchanged. Exact policy evaluation (no Monte Carlo), so the
reproduced tables should equal the reference tables.

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x1** (Part B uses CUDA; Part A uses the 4 CPU cores of the same session) |
| Full | Part A ~3-4 h (4 CPU workers; estimated from the original run's timing) + Part B ~30 min (measured on T4) |
| Quick | ~10 min |
| Resume | every board is saved when it finishes; re-run with this notebook's previous output attached |
| Output | `results/pilot_<mode>_bayes/`, `results/pilot_<mode>_dpt/` (oracle_gap, c2_decomposition, h2c, greedy_validation, figures) |
'''),
    md("## 1. Settings and setup"),
    code(settings('RUN_PART_A = True   # BayesPlanner agent (CPU)\nRUN_PART_B = True   # frozen DPT agent (GPU recommended)\n',
                  "Full = configs/pilot.yaml sections 'full' (Part A) and 'dpt' (Part B), unchanged")),
    code('NOTEBOOK = "02_c1_c2_oracle_gap"\n' + SETUP),
    code(INTEGRITY),
    code(HELPERS),
    md("## 2. Configuration (read from the committed `configs/pilot.yaml`)"),
    code(r'''
PCFG = yaml.safe_load(open(PROJ / "configs" / "pilot.yaml"))
display(pd.DataFrame({k: {kk: str(vv) for kk, vv in PCFG[k].items()} for k in ("full", "dpt", "quick")}))
A_DIR = f"pilot_{'full' if MODE == 'full' else 'quick'}_bayes"; B_DIR = f"pilot_{'dpt' if MODE == 'full' else 'quick'}_dpt"
restore([A_DIR, B_DIR])
'''),
    md("## 3. Part A — BayesPlanner agent (data generation, oracles, heuristics, decomposition)"),
    code(r'''
t0 = time.time()
if RUN_PART_A:
    run([sys.executable, "-u", "scripts/run_pilot.py", "--mode", "full" if MODE == "full" else "quick", "--agent", "bayes",
         "--workers", WORKERS, "--out", RES / A_DIR], TIME_BUDGET_H)
'''),
    md("## 4. Part B — frozen DPT agent"),
    code(r'''
if RUN_PART_B:
    left = TIME_BUDGET_H - (time.time() - t0) / 3600
    run([sys.executable, "-u", "scripts/run_pilot.py", "--mode", "dpt" if MODE == "full" else "quick", "--agent", "dpt",
         "--ckpt", PROJ / "checkpoints" / "dpt_stationary_N30_seed0.pt", "--device", DEVICE, "--out", RES / B_DIR], max(left, 0.05))
'''),
    md("## 5. Results: oracle gap (C1), decomposition (C2), stale vs harmful (H2c), figures"),
    code(r'''
from boardmem.figures import all_figures
cols = ["setting", "p", "H", "B", "n_test", "oracle", "J_star", "J_random", "h_star(val)", "gap_mean", "gap_ci_lo", "gap_ci_hi", "rho", "rho_ci_lo", "rho_ci_hi", "gate_pass"]
for d, agent in ((A_DIR, "bayes"), (B_DIR, "dpt")):
    if not (RES / d / "oracle_gap.csv").exists(): print(d, ": not finished"); continue
    display(Markdown(f"### {agent}")); g = pd.read_csv(RES / d / "oracle_gap.csv")
    display(g[cols].round(3)); print("gate (rho CI above 0.10) passed in", int(g.gate_pass.sum()), "of", len(g), "configurations")
    display(pd.read_csv(RES / d / "c2_decomposition.csv").round(3).head(30)); display(pd.read_csv(RES / d / "h2c_validity_vs_harm.csv").round(3))
    for pth in all_figures(RES / d, agent): display(Image(filename=str(pth)))
'''),
    md("## 6. Reference comparison and export"),
    code(r'''
if MODE == "full":
    for d, ref in ((A_DIR, "c1_bayes"), (B_DIR, "c1_dpt")):
        for t in ("oracle_gap", "c2_decomposition", "h2c_validity_vs_harm"):
            f_new, f_ref = RES / d / f"{t}.csv", PROJ / "reference" / ref / f"{t}.csv"
            if not f_new.exists(): continue
            a, b = pd.read_csv(f_ref), pd.read_csv(f_new)
            num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
            diff = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(a) == len(b) else float("nan")
            print(f"{ref}/{t}: rows {len(a)} vs {len(b)}; max |difference| over numeric columns = {diff:.3g}")
export([A_DIR, B_DIR], skip=())
'''),
])

# ---------------------------------------------------------------------------------------------- script-based notebooks
def script_nb(key, title, header, script, exp_dir, protocol, extra_settings, analysis, ref_keys):
    nb(key, title, [
        md(header),
        md("## 1. Settings and setup"),
        code(settings(extra_settings, f"Full = committed `scripts/{script}.py` unchanged (protocol `{protocol}`)")),
        code(f'NOTEBOOK = "{key}"\n' + SETUP),
        code(INTEGRITY),
        code(HELPERS),
        md(f"## 2. Pre-registered protocol (`{protocol}`)"),
        code(f'display(Markdown((PROJ / "{protocol}").read_text()))'),
        md(f"## 3. The experiment code (`scripts/{script}.py`, shown in full; run unchanged in a subprocess)"),
        code(f'print((PROJ / "scripts" / "{script}.py").read_text())'),
        md("## 4. Run (resumable: every finished instance is saved; re-running skips it)"),
        code(f'restore(["{exp_dir}"])\n' + PRE_RUN.get(key, "") +
             f'OK = run([sys.executable, "-u", "scripts/kaggle_run.py", "{script}", "--workers", WORKERS] + (["--quick"] if MODE == "quick" else []), TIME_BUDGET_H)\n'
             f'D = RES / "{exp_dir}"; print("finished:", OK, "| report:", (D / "report.json").exists())'),
        md("## 5. Results, statistics and figures"),
        *analysis,
        md("## 6. Reference comparison (original run) and export"),
        code(f'cmp = compare_json(PROJ / "reference" / "{exp_dir}" / "report.json", D / "report.json", {ref_keys!r})\n'
             'if cmp is not None: display(cmp)\n'
             f'export(["{exp_dir}"])'),
    ])


PRE_RUN = {
    "05_experiment_c_stage0_belief": r'''
if REUSE_FROZEN_BELIEF_NETS:   # exact replay of the evaluation with the two networks trained in the original run
    (RES / "c_belief_stage0").mkdir(parents=True, exist_ok=True)
    for var, f, step, vnll in (("pure", "c_belief_net_pure.pt", 6000, 0.8216426968574524),
                               ("residual", "c_belief_net_residual_stage0.pt", 7000, 0.864232063293457)):
        dst = RES / "c_belief_stage0" / f"belief_net_{var}.pt"; shutil.copy2(PROJ / "checkpoints" / f, dst)
        (RES / "c_belief_stage0" / f"belief_net_{var}.json").write_text(json.dumps({"val_nll": vnll, "step": step, "path": str(dst)}))
    print("using the frozen original networks; training is skipped")
''',
}

nb_teacher_header = r'''
# 04 — Teacher test (Experiment C, step 0): is imagined search limited by the belief?

**Purpose (pre-registered, `C_TEACHER_TEST.md`).** Beam search (width 4) over the whole history, scored by imagined
returns of the frozen DPT under the legacy change-aware posterior (T-mean) or its tail (T-CVaR), versus point
IMAGINE on the TRUE return; 60 new boards (seeds 3,000,000+) x 5 settings x 3 slips x B in {8, 16}.
Original decision: **NO-GO** (T-mean +0.25 [-1.38, 1.82]) - the motivation for the learned belief.

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores) |
| Full | 900 jobs, **~1.7 h** (measured: 100 min with 4 workers) |
| Quick | 2 reserved boards (seeds 9,100,000+), ~5 min |
| Resume | one shard per (setting, slip, board) in `results/c_teacher_test/shards` |
| Output | `rows.csv.gz`, `summary.csv`, `summary_by_group_B.csv`, `failures.csv`, `report.json` |
'''
script_nb("04_teacher_test", "Teacher test", nb_teacher_header, "c_teacher_test", "c_teacher_test", "C_TEACHER_TEST.md", "",
          [code(r'''
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text()); print("DECISION:", rep["DECISION"])
    display(pd.DataFrame(rep["primary"]).T.round(4)); display(pd.DataFrame(rep["exploratory"]).T.round(3))
    display(pd.read_csv(D / "summary.csv")); display(pd.read_csv(D / "summary_by_group_B.csv").round(3))
    method_plot(pd.read_csv(D / "rows.csv.gz"), "Teacher test: true return by method", highlight="T-mean")
''')], ["primary", "DECISION", "exploratory"])

nb_s0_header = r'''
# 05 — Experiment C Stage 0: learned belief model (data, architecture, training, evaluation)

**Purpose (pre-registered, `C_BELIEF_STAGE0.md`).** Train a transformer that infers the CURRENT board layout from the
agent's own stale history, and compare its belief quality and candidate-ranking regret with point reconstruction, the
legacy posterior and two Bayesian baselines with a change-robust likelihood (factorized B-fact, exact-layout B-valid)
in a 2 x 2 factorial (learning x layout constraint).
Pipeline: 60,000 simulated training histories (seeds 4,000,000+) -> two network variants (pure / residual), 8,000 steps
each, selected by validation NLL -> tau and L* chosen on 40 validation boards -> single evaluation on 100 untouched test
boards (4,200,000+). Original decision: **NO-GO** (more accurate belief, regret gain not significant after Holm).

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores); RAM ~6-8 GB (training set ~1 GB) |
| Full | **~35 min** measured (data 1.5 min, training 2 x ~11 min, evaluation ~10 min) |
| Quick | reserved seeds 9,400,000+, 1,000 training histories, 2 test boards; the full 8,000 training steps still run (~25 min) |
| Resume | training data, each trained network and every evaluation shard are saved and reused |
| `REUSE_FROZEN_BELIEF_NETS` | False = retrain (full pipeline). True = copy the two networks of the original run and replay tuning + test exactly |
| Output | `results/c_belief_stage0/`: report.json, test/validation summaries, NLL/regret by group, tuning.json, training_curves.csv, belief_net_*.pt |

The network trained here is a reproduction; Stages 1-2 (notebooks 06-07) always use the frozen original network
`checkpoints/c_belief_net_pure.pt` (SHA-256 fixed in their protocols).
'''
script_nb("05_experiment_c_stage0_belief", "Experiment C Stage 0", nb_s0_header, "c_belief_stage0", "c_belief_stage0", "C_BELIEF_STAGE0.md",
          "REUSE_FROZEN_BELIEF_NETS = False   # True = skip training, replay evaluation with the original two networks\n",
          [code(r'''
import inspect
from boardmem.belief import build_belief_net, memory_tokens
print(inspect.getsource(build_belief_net)); net = build_belief_net(30); print(net); print("parameters:", f"{sum(p.numel() for p in net.parameters()):,}")
'''),
           code(r'''
if (D / "training_curves.csv").exists():
    tc = pd.read_csv(D / "training_curves.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for (r, g), c in zip(tc.groupby("residual"), (BLUE, "#eb6834")):
        ax.plot(g.step, g.val_nll, "o-", color=c, lw=2, label="residual" if r else "pure")
    ax.set_xlabel("training step"); ax.set_ylabel("validation NLL per square"); ax.legend(frameon=False)
    ax.set_title("Belief network training (variant/checkpoint chosen by validation NLL)", loc="left", fontsize=10); fig.tight_layout(); plt.show()
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text()); print("DECISION:", rep["DECISION"]); print("tuning:", rep["tuning"])
    display(pd.DataFrame(rep["primary_test"]).T.round(4)); display(pd.read_csv(D / "test_summary.csv"))
    for f in ("test_nll_by_group.csv", "test_regret_by_group_B.csv"): display(pd.read_csv(D / f).round(3))
    print(json.dumps(rep.get("factorial_test"), indent=1, default=float)[:3000])
''')], ["primary_test", "DECISION", "tuning", "test_summary", "factorial_test"])

nb_s1_header = r'''
# 06 — Experiment C Stage 1 (EXPLORATORY): learned belief + imagined search

**Purpose (`C_BELIEF_STAGE1.md`, committed before running; exploratory because Stage 0 was NO-GO).** Width-4 beam search
over all 32 memories scored by the frozen DPT's imagined return on 32 boards sampled from the frozen learned belief
(T-L-fact; secondary T-L-valid), versus the same search with the legacy belief (T-legacy), point IMAGINE, Bayesian
IMAGINE and the best fixed rule; 60 new boards (4,300,000+), DPT seed 0. Original verdict: **promising**
(T-L-fact - point IMAGINE +2.79 [1.63, 4.04]).

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores) |
| Full | 900 jobs, **~2.4 h** measured (4 workers) |
| Quick | 2 reserved boards (9,200,000+), ~5 min |
| Resume | one shard per (setting, slip, board) |
| Inputs | frozen belief network `checkpoints/c_belief_net_pure.pt` (SHA-256 asserted by the script), DPT seed 0 |
| Output | `results/c_belief_stage1/`: rows.csv.gz, summary.csv, summary_by_group_B.csv, report.json |
'''
script_nb("06_experiment_c_stage1", "Experiment C Stage 1", nb_s1_header, "c_belief_stage1", "c_belief_stage1", "C_BELIEF_STAGE1.md", "",
          [code(r'''
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text()); print("VERDICT (exploratory):", rep["VERDICT"]); print("primary:", rep["primary"])
    sec = {k: v for k, v in rep["secondary"].items() if isinstance(v, dict)}
    display(pd.DataFrame(sec).T.round(3)); display(pd.read_csv(D / "summary.csv")); display(pd.read_csv(D / "summary_by_group_B.csv").round(3))
    method_plot(pd.read_csv(D / "rows.csv.gz"), "Stage 1 (exploratory): true return by method", highlight="T-L-fact")
''')], ["primary", "VERDICT", "secondary"])

nb_s2_header = r'''
# 07 — Experiment C Stage 2 (CONFIRMATORY): learned belief-guided memory selection

**Purpose (pre-registered, `C_BELIEF_STAGE2.md`, commit 78b2531).** The unchanged Stage-1 method T-L-fact on 100 new
boards (4,400,000+) x 5 settings x 3 slips x B in {8, 16}, DPT seeds 0 (primary), 1, 2 (replication).
H1: T-L-fact - point IMAGINE > 0 with failure non-inferiority; then (gatekeeping, Holm) H2 vs T-legacy (mechanism),
H3 vs best fixed rule, H4 vs Bayesian IMAGINE. Original verdict: **CONFIRMED** (+4.03 [2.78, 5.34]; replicated on
seeds 1 and 2).

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores) |
| Full | 4,500 jobs, **~10 h** measured with 4 workers (DPT seed 0 = the primary analysis, first ~3.3 h). On Kaggle plan **two sessions**: the first stops cleanly at `TIME_BUDGET_H`, then commit again with the output attached |
| Quick | 2 reserved boards (9,300,000+), DPT seed 0, ~5 min |
| Resume | one shard per (DPT seed, setting, slip, board) |
| Inputs | frozen belief network (SHA-256 asserted), DPT seeds 0/1/2 (SHA-256 verified) |
| Output | `results/c_belief_stage2/`: rows.csv.gz (54,000 rows), report.json, summary*.csv |
'''
STAGE2_ANALYSIS = [code(r'''
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text()); h1 = rep["H1"]
    display(Markdown(f"**VERDICT: {rep['VERDICT']}**  \nH1 T-L-fact - point IMAGINE (seed 0): {h1['d']:+.2f} [{h1['ci95'][0]:.2f}, {h1['ci95'][1]:.2f}], "
                     f"p = {h1['p_two']:.4f}; failures {h1['fail_T-L-fact']:.3f} vs {h1['fail_point']:.3f}"))
    rows = [{"test": k, "d": v["d"], "CI": f"[{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]", "p Holm": v["p_holm"], "supported": v["supported"]} for k, v in rep["secondary_family"].items()]
    rows += [{"test": f"replication {k}", "d": v["d"], "CI": f"[{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]", "p Holm": v["p_holm"], "supported": v["replicates"]} for k, v in rep["replication"].items()]
    display(pd.DataFrame(rows).round(4)); display(pd.read_csv(D / "summary.csv"))
'''),
                   code(r'''
if (D / "rows.csv.gz").exists():
    R = pd.read_csv(D / "rows.csv.gz")
    for ds in sorted(R.dpt_seed.unique()):
        method_plot(R[R.dpt_seed == ds], f"DPT seed {ds}: true return by method (95% board-bootstrap CI)", highlight="T-L-fact")
    W = R[R.dpt_seed == 0].groupby(["board", "method"]).J.mean().unstack(); d = (W["T-L-fact"] - W["point IMAGINE"]).sort_values().to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3)); ax.bar(np.arange(len(d)), d, color=np.where(d >= 0, BLUE, "#eb6834")); ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(f"Per-board difference T-L-fact - point IMAGINE (seed 0): better on {np.mean(d > 0):.0%} of boards, median {np.median(d):+.2f}, mean {d.mean():+.2f}", loc="left", fontsize=10)
    ax.set_xlabel("board (sorted)"); fig.tight_layout(); plt.show()
    E = R[R.method.isin(["T-L-fact", "T-legacy", "Bayesian IMAGINE", "point IMAGINE"])].groupby(["method", "dpt_seed"]).imag_minus_true.mean().unstack()
    display(Markdown("**Mechanism: optimism of the imagined score of the chosen set (imagined - true; closer to 0 is better)**")); display(E.round(3))
''')]
script_nb("07_experiment_c_stage2", "Experiment C Stage 2", nb_s2_header, "c_belief_stage2", "c_belief_stage2", "C_BELIEF_STAGE2.md", "",
          STAGE2_ANALYSIS, ["H1", "secondary_family", "VERDICT", "replication", "descriptive"])



# ---------------------------------------------------------------------------------------------- 08 Stage 3 (DLMM)
nb("08_experiment_c_stage3_dlmm", "Experiment C Stage 3", [
    md(r"""
# 08 — Experiment C Stage 3 (CONFIRMATORY): BeliefMem direct learned memory manager (DLMM)

**Purpose (pre-registered, `C_DLMM_STAGE3.md`; design `C_DLMM_STAGE3_DESIGN.md`).** Train a network that selects the
memory set **directly** - no beam search, no imagined rollouts at decision time - by distilling the confirmed Stage-2
teacher T-L-fact, and test whether it keeps the teacher's true return and low failure rate while being >= 50x faster.

Pipeline (`scripts/c_dlmm_stage3.py`, every phase resumable):
1. **teacher** - traced T-L-fact on 3,000 training boards (seeds 5,000,000+): features + ~1,400 imagined set values each;
2. **train0** - transformer and GNN encoders x tau in {0.5, 1, 2} x 3 seeds, plus 6 ablations x 3 seeds;
3. **val_r0 / select0** - 100 validation boards x 15 conditions: teacher, comparators, lite teacher, every student variant;
4. **dagger1, dagger2** - on-policy states labelled by the imagined teacher, retrain, validate;
5. **select** - DAgger rounds; **validation gate** (student > point IMAGINE and retained gain >= 0.5; otherwise STOP);
6. **test** - 100 new boards (5,200,000+) x 15 conditions x B in {8, 16}, DPT seeds 0 (primary), 1, 2;
7. **analyse** - P1-P4 (all must hold), Holm family, transfer to DPT seeds 1-2, descriptive.

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores) - training is small; GPU is not used |
| Full | **~13 h** in total: plan **two sessions** (the first stops cleanly at `TIME_BUDGET_H`; attach its output and run again) |
| Quick | reserved seeds 9,500,000+, 40 training boards, 60 training steps, 2 validation / 2 test boards: ~15 min (checks the pipeline; numbers are NOT results) |
| RAM | ~4-6 GB |
| Output | `results/c_dlmm_stage3/`: report.json, final_selection.json, selection0.json, val_*_rows.csv.gz, test_rows.csv.gz, summaries, models/ |
"""),
    md("## 1. Settings and setup"),
    code(settings("", "Full = committed scripts/c_dlmm_stage3.py --mode full (protocol C_DLMM_STAGE3.md)")),
    code('NOTEBOOK = "08_experiment_c_stage3_dlmm"\n' + SETUP),
    code(INTEGRITY),
    code(HELPERS),
    md("## 2. Pre-registered protocol and approved design"),
    code('display(Markdown((PROJ / "C_DLMM_STAGE3.md").read_text()))'),
    md("## 3. Model architecture and the experiment code"),
    code(r"""
import inspect
from boardmem import dlmm
print(inspect.getsource(dlmm.features)); print(inspect.getsource(dlmm.build_dlmm)); print(inspect.getsource(dlmm.decode))
for enc in ("transformer", "gnn"):
    print(enc, "parameters:", f"{sum(p.numel() for p in dlmm.build_dlmm({'encoder': enc}).parameters()):,}")
"""),
    code('print((PROJ / "scripts" / "c_dlmm_stage3.py").read_text())'),
    md("## 4. Run (resumable: every finished instance, model and phase is saved)"),
    code(r"""
EXP = "c_dlmm_stage3" if MODE == "full" else "c_dlmm_stage3_quick"
restore([EXP])
OK = run([sys.executable, "-u", "scripts/c_dlmm_stage3.py", "--mode", MODE, "--phase", "all", "--workers", WORKERS], TIME_BUDGET_H)
D = RES / EXP; print("finished:", OK, "| report:", (D / "report.json").exists())
"""),
    md("## 5. Validation: selection, DAgger, ablations, gate"),
    code(r"""
if (D / "selection0.json").exists():
    s0 = json.loads((D / "selection0.json").read_text())
    display(Markdown(f"**select0:** {s0['config']} | {s0['mode']} | kappa = {s0['kappa']} (validation mean J {s0['val_mean_J']:.3f})"))
    display(pd.DataFrame(s0["ranking"][:12], columns=["variant", "validation mean J"]).round(3))
if (D / "final_selection.json").exists():
    fs = json.loads((D / "final_selection.json").read_text())
    display(Markdown(f"**Final student:** {fs['config']}, DAgger rounds = {fs['rounds']}, {fs['mode']}, kappa = {fs['kappa']}  \n"
                     f"**Validation gate: {'PASSED' if fs['GATE_PASSED'] else 'FAILED - test boards not evaluated'}**"))
    display(pd.Series(fs["val"]).to_frame("validation"))
V = sorted(D.glob("val_*_rows.csv.gz"))
if V:
    VR = pd.concat([pd.read_csv(f) for f in V]); W = VR.groupby(["board", "method"]).J.mean().unstack()
    keep = [c for c in W.columns if c.startswith("abl_") or c in ("gnn_tau1|truncate|k0", "transformer_tau1|truncate|k0", "teacher T-L-fact", "T-L-fact-lite", "point IMAGINE", "best fixed rule", "Bayesian IMAGINE")]
    display(Markdown("**Ablations and references (validation, mean true return; truncate, kappa 0). Bases: gnn_tau1 (abl_nobelief, nolistwise, norisk, novisit, pointwise) and transformer_tau1 (abl_nograph)**"))
    display(W[keep].mean().sort_values(ascending=False).round(3).to_frame("validation mean J"))
"""),
    md("## 6. Test: pre-registered decision, transfer to DPT seeds 1-2, speed, figures"),
    code(r"""
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text()); display(Markdown(f"**VERDICT: {rep['VERDICT']}**"))
    for d, v in rep.get("per_dpt_seed", {}).items():
        rows = [{"criterion": k, "estimate": (x["d"] if isinstance(x, dict) else x), "95% CI": (f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]" if isinstance(x, dict) else "")}
                for k, x in v.items() if k.startswith("P")]
        display(Markdown(f"**DPT seed {d}** - P1 {v['P1_ok']}, P2 {v['P2_ok']}, P3 {v['P3_ok']}, P4 {v['P4_ok']}; median seconds {v['median seconds']}"))
        display(pd.DataFrame(rows).round(4))
    if "secondary_family_seed0" in rep: display(pd.DataFrame(rep["secondary_family_seed0"]).T.round(4))
    if "descriptive" in rep: print(json.dumps(rep["descriptive"], indent=1, default=float)[:2500])
if (D / "test_rows.csv.gz").exists():
    TR = pd.read_csv(D / "test_rows.csv.gz")
    for ds in sorted(TR.dpt_seed.unique()):
        method_plot(TR[TR.dpt_seed == ds], f"Stage 3 test, DPT seed {ds}: true return by method", highlight="student DLMM")
    W0 = TR[TR.dpt_seed == 0].groupby(["board", "method"]).J.mean().unstack(); d = (W0["student DLMM"] - W0["teacher T-L-fact"]).sort_values().to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3)); ax.bar(np.arange(len(d)), d, color=np.where(d >= 0, BLUE, "#eb6834")); ax.axhline(0, color=MUTED, lw=1)
    ax.axhline(-1.0, color=MUTED, lw=1, ls="--"); ax.set_title(f"Per board (seed 0): student - teacher; mean {d.mean():+.2f}, median {np.median(d):+.2f} (dashed: -1 move margin)", loc="left", fontsize=10)
    ax.set_xlabel("board (sorted)"); fig.tight_layout(); plt.show()
    inst = TR.drop_duplicates(["dpt_seed", "board", "setting", "p"])
    display(Markdown("**Decision time per instance (both budgets), seconds**")); display(inst[["sec_teacher", "sec_lite", "sec_student"]].describe().round(4))
"""),
    md("## 7. Export"),
    code(r'''
# Download ZIP: reports, rows, selections, logs and the final models (the large per-instance shards stay in the working
# folder - they are only needed for resuming and are kept as notebook output)
INFO["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
(RES / f"RUN_INFO_{NOTEBOOK}.json").write_text(json.dumps(INFO, indent=2, default=str))
zp = WORK / f"{NOTEBOOK}_results_{MODE}.zip"
fin = json.loads((D / "final_selection.json").read_text()) if (D / "final_selection.json").exists() else {}
final_models = {Path(p).name for p in fin.get("model_paths", [])}
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(RES / f"RUN_INFO_{NOTEBOOK}.json", f"RUN_INFO_{NOTEBOOK}.json")
    for f in sorted(D.rglob("*")):
        if not f.is_file() or f.suffix == ".pkl" or f.name.endswith(".tmp"): continue
        if f.suffix == ".pt" and f.name not in final_models: continue
        z.write(f, f.relative_to(RES))
print(zp, round(zp.stat().st_size / 1e6, 1), "MB")
'''),
])

nb("09_g1_generalization", "G1 generalization", [
    md(r"""
# 09 — G1 (CONFIRMATORY): generalization to new kinds of hidden change + the DPT-NS baseline

**Purpose (pre-registered, `G1_GENERALIZATION.md`).** Every method is **frozen** (belief network, Stage-2 teacher
T-L-fact, Stage-3 student, comparators, both DPT backbones); nothing is trained or tuned. Two questions:
1. **H1** - does T-L-fact still beat point IMAGINE under three kinds of hidden change the belief network never saw
   (**G-LOCAL**: one jump relocated; **G-ABC**: A -> B -> C; **G-RANDTIME**: change at a random time)?
2. **H2** - is the stationary DPT + T-L-fact better than **DPT-NS** (a DPT trained on changing boards) + best fixed rule?

Holm over H1, H2; supported iff Holm p < 0.05, estimate > 0 and 95 % CI lower bound > 0. 100 new boards
(seeds 5,700,000+) x 8 settings x 3 slips x B in {8, 16}.

| Setting | Value |
|---|---|
| Accelerator | **CPU** (4 cores); GPU is not used |
| Full | about 4.5 h on a 4-core cloud machine; Kaggle CPU was ~2.7x slower in earlier runs, so plan **two sessions** (the first stops cleanly at `TIME_BUDGET_H`; attach its output and run again) |
| Quick | reserved seeds 9,660,000+, 2 boards: ~10 min (checks the pipeline; numbers are NOT results) |
| Output | `results/g1_generalization/`: report.json, rows.csv.gz, summary.csv, summary_by_setting.csv |
"""),
    md("## 1. Settings and setup"),
    code(settings("", "Full = committed scripts/g1_generalization.py --mode full (protocol G1_GENERALIZATION.md)")),
    code('NOTEBOOK = "09_g1_generalization"\n' + SETUP),
    code(INTEGRITY),
    code(HELPERS),
    md("## 2. Pre-registered protocol (`G1_GENERALIZATION.md`)"),
    code('display(Markdown((PROJ / "G1_GENERALIZATION.md").read_text()))'),
    md("## 3. The new change types and the experiment code (shown in full; run unchanged in a subprocess)"),
    code('print((PROJ / "src" / "boardmem" / "generalization.py").read_text()); print((PROJ / "scripts" / "g1_generalization.py").read_text())'),
    md("## 4. Frozen Stage-3 student models (copied from `reference/`, SHA-256 checked) and run (resumable)"),
    code(r"""
EXP = "g1_generalization" if MODE == "full" else "g1_generalization_quick"
src_m = PROJ / "reference" / "c_dlmm_stage3" / "models"; dst_m = PROJ / "results" / "c_dlmm_stage3_kaggle" / "models"; dst_m.mkdir(parents=True, exist_ok=True)
frozen = json.loads((PROJ / "reference" / "FROZEN_SHA256.json").read_text())
for f in sorted(src_m.glob("*.pt")):
    assert hashlib.sha256(f.read_bytes()).hexdigest() == frozen[f"reference/c_dlmm_stage3/models/{f.name}"], f"{f.name} changed"
    shutil.copy2(f, dst_m / f.name)
print("student models:", sorted(p.name for p in dst_m.glob("*.pt")))
restore([EXP])
OK = run([sys.executable, "-u", "scripts/g1_generalization.py", "--mode", MODE, "--workers", WORKERS], TIME_BUDGET_H)
D = RES / EXP; print("finished:", OK, "| report:", (D / "report.json").exists())
"""),
    md("## 5. Pre-registered decision (H1, H2) and descriptive comparisons"),
    code(r"""
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text())
    rows = [{"hypothesis": k, "estimate": v["d"], "95% CI": f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", "p (two-sided)": v["p_two"],
             "p (Holm)": v["p_holm"], "verdict": rep["VERDICT"][k]} for k, v in rep["primary"].items()]
    display(pd.DataFrame(rows).round(4))
    display(pd.DataFrame([{"comparison": k, "estimate": v["d"], "95% CI": f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", "p (two-sided)": v["p_two"]}
                          for k, v in rep["descriptive"].items()]).round(4))
"""),
    md("## 6. Figures: methods on the new change types and per setting"),
    code(r"""
if (D / "rows.csv.gz").exists():
    R = pd.read_csv(D / "rows.csv.gz"); R["method"] = R["label"]
    NEW = ["G-LOCAL", "G-ABC", "G-RANDTIME"]
    method_plot(R[R.setting.isin(NEW)], "New change types (pooled): true return by backbone | method", highlight="DPT | teacher T-L-fact")
    method_plot(R[~R.setting.isin(NEW)], "Original settings (pooled): true return by backbone | method", highlight="DPT | teacher T-L-fact")
    order = NEW + ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
    pairs = [("DPT | teacher T-L-fact", "DPT | point IMAGINE"), ("DPT | teacher T-L-fact", "DPT-NS | best fixed rule")]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for j, (x, y) in enumerate(pairs):
        for i, s in enumerate(order):
            W = R[R.setting == s].groupby(["board", "label"]).J.mean().unstack(); mu, lo, hi = boot(W[x] - W[y])
            ax.plot([i + 0.18 * (2 * j - 1)] * 2, [lo, hi], color=(BLUE, "#eb6834")[j], lw=2)
            ax.plot(i + 0.18 * (2 * j - 1), mu, "o", color=(BLUE, "#eb6834")[j], label=f"{x} - {y}" if i == 0 else None)
    ax.axhline(0, color=MUTED, lw=1); ax.axvline(2.5, color=GRAY, lw=1, ls=":")
    ax.set_xticks(range(len(order)), order, rotation=20); ax.set_ylabel("paired difference in J (95% CI)")
    ax.set_title("Per setting (left of the dotted line: never seen by the belief network)", loc="left", fontsize=10); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); plt.show()
    display(pd.read_csv(D / "summary.csv"))
"""),
    md("## 7. Reference comparison (original cloud run) and export"),
    code('cmp = compare_json(PROJ / "reference" / "g1_generalization" / "report.json", D / "report.json", ["primary", "VERDICT", "descriptive"])\n'
         'if cmp is not None: display(cmp)\n'
         'export([EXP])'),
])

COPY_STUDENT = r"""
src_m = PROJ / "reference" / "c_dlmm_stage3" / "models"; dst_m = PROJ / "results" / "c_dlmm_stage3_kaggle" / "models"; dst_m.mkdir(parents=True, exist_ok=True)
frozen = json.loads((PROJ / "reference" / "FROZEN_SHA256.json").read_text())
for f in sorted(src_m.glob("*.pt")):
    assert hashlib.sha256(f.read_bytes()).hexdigest() == frozen[f"reference/c_dlmm_stage3/models/{f.name}"], f"{f.name} changed"
    shutil.copy2(f, dst_m / f.name)
print("frozen Stage-3 student models:", sorted(p.name for p in dst_m.glob("*.pt")))
"""

REPORT = r"""
if (D / "report.json").exists():
    rep = json.loads((D / "report.json").read_text())
    rows = [{"hypothesis": k, "estimate": v["d"], "95% CI": f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", "p (two-sided)": v["p_two"],
             "p (Holm)": v.get("p_holm", "single test"), "verdict": rep["VERDICT"][k]} for k, v in rep.get("primary", {}).items()]
    if rows: display(Markdown("**Pre-registered decision**")); display(pd.DataFrame(rows).round(4))
    if rep.get("descriptive"):
        display(Markdown("**Descriptive comparisons (paired board bootstrap)**"))
        display(pd.DataFrame([{"comparison": k, "estimate": v.get("d"), "95% CI": (f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" if "ci95" in v else f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"),
                               "p (two-sided)": v.get("p_two")} for k, v in rep["descriptive"].items()]).round(4))
    for k in ("slip_estimates", "times", "median_seconds", "table", "gate_G2_pass_all_slips", "belief_net"):
        if k in rep: display(Markdown(f"**{k}**")); display(pd.DataFrame(rep[k]) if isinstance(rep[k], list) else rep[k])
"""


def study_nb(key, title, header, protocol, shown, exp, script, pre="", figures="", extra_settings=""):
    nb(key, title, [
        md(header),
        md("## 1. Settings and setup"),
        code(settings(extra_settings, f"Full = committed scripts/{script}.py --mode full (protocol {protocol})")),
        code(f'NOTEBOOK = "{key}"\n' + SETUP),
        code(INTEGRITY),
        code(HELPERS),
        md(f"## 2. Pre-registered protocol (`{protocol}`)"),
        code(f'display(Markdown((PROJ / "{protocol}").read_text()))'),
        md("## 3. The experiment code (shown in full; run unchanged in a subprocess)"),
        code("\n".join(f'print((PROJ / "{p}").read_text())' for p in shown)),
        md("## 4. Run (resumable: every finished instance is saved; re-running skips it)"),
        code(pre + f'EXP = "{exp}" if MODE == "full" else "{exp}_quick"\nrestore([EXP])\n'
             f'OK = run([sys.executable, "-u", "scripts/{script}.py", "--mode", MODE, "--workers", WORKERS], TIME_BUDGET_H)\n'
             'D = RES / EXP; print("finished:", OK, "| report:", (D / "report.json").exists())'),
        md("## 5. Results and statistics"),
        code(REPORT),
        md("## 6. Figures"),
        code(figures),
        md("## 7. Reference comparison (original cloud run) and export"),
        code(f'cmp = compare_json(PROJ / "reference" / "{exp}" / "report.json", D / "report.json", ["primary", "VERDICT", "descriptive"])\n'
             'if cmp is not None: display(cmp)\nexport([EXP])'),
    ])


study_nb("10_g_slipshift", "G-SLIPSHIFT", r"""
# 10 — G-SLIPSHIFT (CONFIRMATORY): the dice dynamics change during the history

**Purpose (pre-registered, `G_SLIPSHIFT.md`).** In all earlier studies the slip probability was unknown but stationary.
Here it **changes once at the midpoint** (0.2 → 0, 0 → 0.1, 0 → 0.2), with the same layout (**G-SLIP**) or together with
a layout change (**G-SLIP-LAYOUT**). Every method assumes one stationary slip, so this kind of change is new to all of
them. Nothing is trained or tuned. **H1:** T-L-fact > point IMAGINE; **H2:** DPT + T-L-fact > DPT-NS + best fixed rule
(Holm). Reference: T-L-fact with the **true current slip** (measures the cost of the stationary-slip assumption).

| Setting | Value |
|---|---|
| Accelerator | CPU (4 cores) |
| Full | 100 boards (seeds 5,900,000+) x 2 settings x 3 slip shifts: about 2.5 h in the cloud with 4 workers; Kaggle ~2.7x slower → may need two sessions |
| Quick | reserved seeds 9,670,000+, 2 boards: ~5 min (pipeline check; numbers are NOT results) |
""", "G_SLIPSHIFT.md", ["src/boardmem/slipshift.py", "scripts/g_slipshift.py"], "g_slipshift", "g_slipshift", pre=COPY_STUDENT, figures=r"""
if (D / "rows.csv.gz").exists():
    R = pd.read_csv(D / "rows.csv.gz"); R["method"] = R["label"]
    method_plot(R, "G-SLIPSHIFT (both settings pooled): true return by backbone | method", highlight="DPT | teacher T-L-fact")
    fig, ax = plt.subplots(figsize=(8, 3.2)); T_, P_ = "DPT | teacher T-L-fact", "DPT | point IMAGINE"; i = 0; labels = []
    for s in ["G-SLIP", "G-SLIP-LAYOUT"]:
        for p, po in [(0.0, 0.2), (0.1, 0.0), (0.2, 0.0)]:
            W = R[(R.setting == s) & (R.p == p)].groupby(["board", "label"]).J.mean().unstack(); mu, lo, hi = boot(W[T_] - W[P_])
            ax.plot([i, i], [lo, hi], color=BLUE, lw=2); ax.plot(i, mu, "o", color=BLUE); labels.append(f"{s}\n{po:g}→{p:g}"); i += 1
    ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(i), labels, fontsize=8); ax.set_ylabel("T-L-fact − point IMAGINE (95% CI)")
    ax.set_title("Gain of T-L-fact over point IMAGINE by setting and slip shift (p_old → p)", loc="left", fontsize=10); fig.tight_layout(); plt.show()
    display(pd.read_csv(D / "slip_estimates.csv")); display(pd.read_csv(D / "summary.csv"))
""")

study_nb("11_g2_scale_h", "G2-H longer histories", r"""
# 11 — G2-H (CONFIRMATORY): longer histories (H = 64) vs H = 32 on the same boards

**Purpose (pre-registered, `G2_SCALE.md`).** Twice as many past transitions to choose from (more stale memories).
Everything frozen. **H1-H:** at H = 64, T-L-fact > point IMAGINE. Descriptive: the same at H = 32 on the same boards,
how the gain and the **decision time** change with H. The Stage-3 student is evaluated at H = 32 only (its input layer
holds at most 32 memories).

| Setting | Value |
|---|---|
| Accelerator | CPU (4 cores) |
| Full | 60 boards (seeds 6,100,000+) x 5 settings x 3 slips x {H = 64, H = 32}: about 4-5 h in the cloud; plan two Kaggle sessions |
| Quick | reserved seeds 9,690,000+, 1 board: ~10 min (pipeline check; NOT results) |
""", "G2_SCALE.md", ["src/boardmem/scale.py", "scripts/g2_scale_h.py"], "g2_scale_h", "g2_scale_h", pre=COPY_STUDENT, figures=r"""
if (D / "rows.csv.gz").exists():
    R = pd.read_csv(D / "rows.csv.gz")
    for h in (64, 32):
        method_plot(R[R.H == h], f"H = {h}: true return by method (60 boards)", highlight="teacher T-L-fact")
    t = pd.read_csv(D / "times.csv"); display(t)
    fig, ax = plt.subplots(figsize=(7, 3)); tt = t.dropna()
    x = np.arange(len(tt)); ax.bar(x - 0.2, tt.median_sec_H32, 0.4, color=GRAY, label="H = 32"); ax.bar(x + 0.2, tt.median_sec_H64, 0.4, color=BLUE, label="H = 64")
    ax.set_xticks(x, tt.method); ax.set_ylabel("median seconds / instance"); ax.legend(frameon=False); ax.set_title("Decision time vs history length", loc="left", fontsize=10)
    fig.tight_layout(); plt.show()
""")

study_nb("12_g2_scale_n", "G2-N larger board", r"""
# 12 — G2-N (CONFIRMATORY): a larger board, N = 50

**Purpose (pre-registered, `G2_SCALE.md`).** N = 50 with 5 snakes + 5 ladders. The DPT (stationary, seed 0) and the
belief network are **retrained at N = 50 with the unchanged N = 30 recipes** (no tuning); the G2 gate checks that the
new DPT uses its context. **H1-N:** T-L-fact > point IMAGINE (NOT EVALUABLE if the gate fails). Failure = J ≤ −2N.

| Setting | Value |
|---|---|
| Accelerator | CPU (4 cores). DPT training on CPU (~3 h); a GPU would speed up only the DPT phase |
| Full | DPT training + gate + belief network (~1 h) + 50 test boards (seeds 6,700,000+) x 15 conditions (~2 h); plan two Kaggle sessions |
| Quick | tiny DPT/belief training, 1 test board: ~15 min (pipeline check; NOT results — the quick DPT fails the gate by design) |
""", "G2_SCALE.md", ["scripts/g2_scale_n.py"], "g2_scale_n", "g2_scale_n", figures=r"""
if (D / "g2_gate.csv").exists(): display(Markdown("**Gate G2 for the N = 50 DPT**")); display(pd.read_csv(D / "g2_gate.csv").T)
if (D / "belief_training_curve.csv").exists():
    c_ = pd.read_csv(D / "belief_training_curve.csv"); fig, ax = plt.subplots(figsize=(6, 2.6)); ax.plot(c_.step, c_.val_nll, "o-", color=BLUE)
    ax.set_xlabel("step"); ax.set_ylabel("validation NLL"); ax.set_title("Belief network N = 50: validation per-square NLL", loc="left", fontsize=10); fig.tight_layout(); plt.show()
if (D / "rows.csv.gz").exists():
    R = pd.read_csv(D / "rows.csv.gz"); method_plot(R, "N = 50: true return by method (50 boards)", highlight="teacher T-L-fact")
    display(pd.read_csv(D / "summary.csv"))
""")

study_nb("13_cost_study", "Cost study", r"""
# 13 — Cost study (DESCRIPTIVE): decision time vs true return

**Purpose (`COST_STUDY.md`).** Every method on the same machine, in the same run, on 50 new boards (seeds 6,000,000+):
best fixed rule, point IMAGINE, Bayesian IMAGINE, T-L-fact, T-L-fact-lite, Stage-3 student, Stage-3b hybrids.
Descriptive only. Absolute seconds depend on the hardware; **ratios** are the comparable quantity.

| Setting | Value |
|---|---|
| Accelerator | CPU (4 cores) — run it alone (other jobs on the machine distort the timings) |
| Full | 50 boards x 15 conditions: about 1.5 h in the cloud |
| Quick | reserved seeds 9,680,000+, 1 board: ~5 min |
""", "COST_STUDY.md", ["scripts/cost_study.py"], "cost_study", "cost_study", pre=COPY_STUDENT, figures=r"""
if (D / "cost_table.csv").exists():
    T = pd.read_csv(D / "cost_table.csv"); display(T)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for _, r in T.iterrows():
        x = max(r.sec_median, 1e-4); c = BLUE if r.method == "teacher T-L-fact" else GRAY
        ax.plot(x, r.J_mean, "o", ms=9, color=c); ax.text(x * 1.15, r.J_mean, r.method, fontsize=8, va="center")
    ax.set_xscale("log"); ax.set_xlabel("median decision seconds per instance (log scale; both budgets)"); ax.set_ylabel("mean true return J")
    ax.set_title("Cost vs performance (higher and further left is better)", loc="left", fontsize=10); fig.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------------------- build
def write_nb(key, spec):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in spec["cells"]]
    for i, c in enumerate(n.cells):
        c["id"] = f"cell-{i:02d}"
    gpu = key.startswith(("01", "02"))
    n.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                  "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": False}}
    nbf.validate(n); path = NBDIR / f"{key}.ipynb"; nbf.write(n, path); return path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bundle():
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("commit all changes first:\n" + dirty)
    files = [f for f in subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
             if f and not f.startswith(EXCLUDE_TOP)]
    zp = OUT / "boardmem_repro.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, Path("boardmem") / f)
        z.writestr("boardmem/COMMIT", commit + "\n")
        z.writestr("boardmem/BOARDMEM_REPRO_BUNDLE", "BoardMem Kaggle reproduction bundle\n")
    print(zp, round(zp.stat().st_size / 1e6, 1), "MB, commit", commit, f"({len(files)} files)")


study_nb("14_g3_darkroom_prepare", "G3 Dark Room - preparation", r"""
# 14 — G3 Dark Room, session 1 (CONFIRMATORY setup): agents, ICL gate, learned beliefs, validation-select

**Purpose (pre-registered, `G3_DARKROOM.md`).** A second environment: **Dark Room** exactly as specified by the DPT paper
(10 x 10 grid, 5 actions, start (0, 0), reward 1 per step on the goal, horizon 100, uniform roll-in histories), with
the goal changing **unannounced** inside the history (BoardMem's settings S1, NS, REC, NS-short, REC-short). Everything
uses the **unchanged BoardMem recipes**. This session trains the six agents (history 32: stationary seeds 0/1/2 + DPT-NS;
history 100: stationary + DPT-NS), runs the ICL gate, trains the learned goal beliefs and freezes the validation-selected
parameters. **No test instance is evaluated here.** Afterwards, `gate.csv`, `frozen_params.json`, the agents and the
beliefs are committed to `reference/g3_darkroom/` **before** notebook 15 (the test) is run.

| Setting | Value |
|---|---|
| Accelerator | **GPU (T4)** for agent and belief training; CPU workers for gate / tuning |
| Full | 6 agents x 20,000 steps + gate (100 instances each) + 2 belief nets x 2 variants x 8,000 steps + validation-select (40 boards x 5 settings per history length); resumable across sessions |
| Quick | tiny agents (100 steps) and beliefs, reserved seeds: pipeline check only, NOT results (quick agents fail the gate by design) |
""", "G3_DARKROOM.md", ["src/boardmem/darkroom.py", "src/boardmem/darkroom_dpt.py", "src/boardmem/darkroom_belief.py",
                       "src/boardmem/darkroom_select.py", "scripts/g3_darkroom.py", "scripts/g3_kaggle_prepare.py"],
         "g3_darkroom", "g3_kaggle_prepare", figures=r"""
if (D / "gate.csv").exists(): display(Markdown("**ICL gate per agent**")); display(pd.read_csv(D / "gate.csv"))
for H in (32, 100):
    f_ = D / f"belief_H{H}_training.csv"
    if f_.exists():
        c_ = pd.read_csv(f_); fig, ax = plt.subplots(figsize=(6, 2.6))
        for res_, g_ in c_.groupby("residual"): ax.plot(g_.step, g_.val_nll, "o-", label=f"residual={res_}")
        ax.legend(); ax.set_xlabel("step"); ax.set_ylabel("validation NLL"); ax.set_title(f"Goal belief, history {H}", loc="left", fontsize=10); fig.tight_layout(); plt.show()
if (D / "frozen_params.json").exists(): print((D / "frozen_params.json").read_text())
""")

study_nb("15_g3_darkroom_test", "G3 Dark Room - test", r"""
# 15 — G3 Dark Room, session 2 (CONFIRMATORY): the pre-registered test

**Purpose (`G3_DARKROOM.md`, Part 2).** Uses only the agents, beliefs and frozen parameters committed in
`reference/g3_darkroom/` (from notebook 14). **Primary (history 32, identical to BoardMem):** H1 T-L-fact > point
IMAGINE; H2 DPT + T-L-fact > DPT-NS + best fixed rule (Holm). Secondary, replication (agent seeds 1, 2), and the
**extra study at history 100** (DPT's setting). Unit: board; paired bootstrap (10,000); Holm.

| Setting | Value |
|---|---|
| Accelerator | GPU (T4) recommended (batched policy evaluation); CPU works but is much slower |
| Full | history 32: 300 boards x 5 settings x 4 agents; history 100: 100 boards x 5 settings x 2 agents; resumable across sessions. Measured on a 4-core cloud CPU in the quick check: ~7.5 s per history-32 instance and ~50 s per history-100 instance, i.e. ~3 h + ~3.5 h with 4 workers; Kaggle CPU was ~2.7x slower in earlier runs, so on CPU plan **two sessions** (the first stops cleanly at `TIME_BUDGET_H`; attach its output and run again) |
| Quick | reserved seeds, 2 + 1 boards: pipeline check only, NOT results |
""", "G3_DARKROOM.md", ["src/boardmem/darkroom_select.py", "scripts/g3_darkroom.py", "scripts/g3_analyse.py", "scripts/g3_kaggle_test.py"],
         "g3_darkroom", "g3_kaggle_test", figures=r"""
for H in (32, 100):
    f_ = D / f"rows_H{H}.csv.gz"
    if f_.exists():
        R = pd.read_csv(f_); R0 = R[R.agent == ("k32_s0" if H == 32 else "k100_s0")]
        method_plot(R0, f"Dark Room, history {H}: true return by method (agent seed 0)", highlight="T-L-fact")
        display(pd.read_csv(D / f"summary_H{H}.csv"))
if (D / "report.json").exists():
    rep_ = json.loads((D / "report.json").read_text())
    for part in ("H32 (primary)", "H100 (extra)"):
        if part in rep_:
            display(Markdown(f"**{part}: primary contrasts, secondary, replication**"))
            for fam in ("primary", "secondary", "replication"):
                if rep_[part].get(fam):
                    display(pd.DataFrame(rep_[part][fam]).T)
            display(Markdown(f"Verdict: {rep_[part]['VERDICT']}; median seconds per instance: {rep_[part]['median_seconds_per_instance_both_B']}"))
""")


study_nb("18_g3_bandit_prepare", "G3 bandit - preparation", r"""
# 18 — G3-BANDIT, session 1 (CONFIRMATORY setup): agents, ICL gate, learned beliefs, validation-select

**Purpose (pre-registered, `G3_BANDIT.md`).** A second environment chosen because its evidence is **noisy**, like
BoardMem's slips:
- the DPT paper's multi-armed bandit (5 arms, means ~ U[0, 1], reward noise 0.3, Dirichlet roll-in);
- the arm means change **unannounced** inside the history (BoardMem's settings S1, NS, REC, NS-short, REC-short).

All recipes are the **unchanged BoardMem recipes**. This session:
1. trains the 8 agents (history 100: stationary seeds 0/1/2 + DPT-NS; history 500 and 32: stationary + DPT-NS);
2. runs the ICL gate;
3. trains the learned beliefs;
4. freezes the validation-selected parameters.

**No test instance is evaluated here.** Afterwards, `gate.csv`, `frozen_params.json`, the agents and the beliefs are
committed to `reference/g3_bandit/` **before** notebook 19 (the test) is run.

| Setting | Value |
|---|---|
| Accelerator | **GPU (T4)** (agent training dominates; on CPU a history-100 agent takes ~4 h, a history-500 agent much longer) |
| Full | 8 agents x 20,000 steps + gate (100 instances each) + 3 belief nets x 2 variants x 8,000 steps + validation-select (40 x 5 settings per history length); resumable across sessions |
| Quick | tiny agents (100 steps) and beliefs, reserved seeds: pipeline check only, NOT results |
""", "G3_BANDIT.md", ["src/boardmem/bandit_env.py", "src/boardmem/bandit_dpt.py", "src/boardmem/bandit_belief.py",
                     "src/boardmem/bandit_select.py", "scripts/g3_bandit.py", "scripts/g3b_kaggle_prepare.py"],
         "g3_bandit", "g3b_kaggle_prepare", figures=r"""
if (D / "gate.csv").exists(): display(Markdown("**ICL gate per agent**")); display(pd.read_csv(D / "gate.csv"))
for H in (100, 500, 32):
    f_ = D / f"belief_H{H}_training.csv"
    if f_.exists():
        c_ = pd.read_csv(f_); fig, ax = plt.subplots(figsize=(6, 2.6))
        for res_, g_ in c_.groupby("residual"): ax.plot(g_.step, g_.val_mse, "o-", label=f"residual={res_}")
        ax.legend(); ax.set_xlabel("step"); ax.set_ylabel("validation MSE"); ax.set_title(f"Arm-mean belief, history {H}", loc="left", fontsize=10); fig.tight_layout(); plt.show()
if (D / "frozen_params.json").exists(): print((D / "frozen_params.json").read_text())
""")

study_nb("19_g3_bandit_test", "G3 bandit - test", r"""
# 19 — G3-BANDIT, session 2 (CONFIRMATORY): the pre-registered test (with Amendment 1)

**Purpose (`G3_BANDIT.md`, Part 2 + Amendment 1).** Uses only the agents, beliefs and frozen parameters committed in
`reference/g3_bandit/` (notebook 18 + `frozen_params_a1.json`).

**Amendment 1:** memory budgets = a quarter and a half of the history.
- history 100: B ∈ {25, 50};
- history 32: B ∈ {8, 16};
- history 500 dropped (search infeasible).

**Primary (history 100), Holm over the two:**
- **H1:** T-L-fact > point IMAGINE;
- **H2:** DPT + T-L-fact > DPT-NS + best fixed rule.

**Also reported:**
- secondary contrasts;
- replication (agent seeds 1, 2);
- the reference study at history 32 (BoardMem's length).

**Statistics:** the unit is the instance; paired bootstrap (10,000 resamples); Holm.

| Setting | Value |
|---|---|
| Accelerator | GPU (T4) recommended; CPU works |
| Full | history 100: 300 x 5 settings x 4 agents; history 32: 300 x 5 x 2. Measured on a 4-core cloud CPU: ~15 s per history-100 instance, i.e. ~6-7 h with 4 workers (may need 2 sessions) |
| Resume | every instance is saved when it finishes; the run stops cleanly after TIME_BUDGET_H; re-run with this notebook's previous output attached (Add Input -> Notebook Output) |
| Quick | reserved seeds, 1-2 instances: pipeline check only, NOT results |
""", "G3_BANDIT.md", ["src/boardmem/bandit_select.py", "scripts/g3_bandit.py", "scripts/g3_bandit_analyse.py", "scripts/g3b_kaggle_test.py"],
         "g3_bandit", "g3b_kaggle_test", figures=r"""
for H, a0 in ((100, "k100_s0"), (32, "k32_s0")):
    f_ = D / f"rows_H{H}.csv.gz"
    if f_.exists():
        R = pd.read_csv(f_); R0 = R[R.agent == a0]
        method_plot(R0, f"Bandit, history {H}: true value (current mean of the chosen arm) by method, agent {a0}", highlight="T-L-fact")
        display(pd.read_csv(D / f"summary_H{H}.csv"))
if (D / "report.json").exists():
    rep_ = json.loads((D / "report.json").read_text())
    for part in ("H100 (primary)", "H32 (reference)"):
        if part in rep_:
            display(Markdown(f"**{part}: primary contrasts, secondary, replication**"))
            for fam in ("primary", "secondary", "replication"):
                if rep_[part].get(fam):
                    display(pd.DataFrame(rep_[part][fam]).T)
            display(Markdown(f"Verdict: {rep_[part]['VERDICT']}; median seconds per instance: {rep_[part]['median_seconds_per_instance_both_B']}"))
""")


def reference():
    """Copy the small reference outputs of the original runs into reference/ (git-tracked, part of the bundle)."""
    R = ROOT / "reference"; KZ = ROOT / "results" / "kaggle_full" / "zip" / "results_boardmem_full"
    plan = {"g2": [(p, p.name) for p in sorted((KZ / "dpt").glob("g2_*.csv"))],
            "c1_bayes": [(ROOT / "results" / "pilot_E0" / f, f) for f in ("oracle_gap.csv", "c2_decomposition.csv", "h2c_validity_vs_harm.csv", "greedy_validation.csv")],
            "c1_dpt": [(KZ / "pilot_dpt" / f, f) for f in ("oracle_gap.csv", "c2_decomposition.csv", "h2c_validity_vs_harm.csv", "greedy_validation.csv")],
            "experiment_A": [(ROOT / "results" / "experiment_A_full" / f, f) for f in ("report.json", "RUN_INFO.json", "summary_by_group_B.csv", "failure_analysis.csv")],
            "c_teacher_test": [(ROOT / "results" / "c_teacher_test" / f, f) for f in ("report.json", "summary.csv", "summary_by_group_B.csv")],
            "c_belief_stage0": [(ROOT / "results" / "c_belief_stage0" / f, f) for f in ("report.json", "tuning.json", "test_summary.csv", "validation_summary.csv", "training_curves.csv", "test_regret_by_group_B.csv", "test_nll_by_group.csv")],
            "c_belief_stage1": [(ROOT / "results" / "c_belief_stage1" / f, f) for f in ("report.json", "summary.csv", "summary_by_group_B.csv")],
            "c_belief_stage2": [(ROOT / "results" / "c_belief_stage2" / f, f) for f in ("report.json", "summary.csv", "summary_by_group_B.csv", "summary_by_p.csv")],
            "c_dlmm_stage3/models": [(ROOT / "results" / "c_dlmm_stage3_kaggle" / "models" / f"transformer_tau1_r2_s{s}.pt", f"transformer_tau1_r2_s{s}.pt") for s in range(3)],
            "g1_generalization": [(ROOT / "results" / "g1_generalization" / f, f) for f in ("report.json", "summary.csv", "summary_by_setting.csv")]}
    for d, fs in {"g_slipshift": ("report.json", "summary.csv", "summary_by_setting_p.csv", "slip_estimates.csv"),
                  "g2_scale_h": ("report.json", "summary.csv", "times.csv"),
                  "g2_scale_n": ("report.json", "summary.csv", "g2_gate.csv", "belief_training.csv"),
                  "cost_study": ("report.json", "cost_table.csv")}.items():
        if (ROOT / "results" / d / "report.json").exists():
            plan[d] = [(ROOT / "results" / d / f, f) for f in fs if (ROOT / "results" / d / f).exists()]
    g3 = ROOT / "results" / "g3_darkroom"                      # G3 session-1 outputs, committed BEFORE the test session
    if (g3 / "frozen_params.json").exists():
        plan["g3_darkroom"] = [(g3 / f, f) for f in ("gate.csv", "frozen_params.json", "belief_H32.pt", "belief_H100.pt",
                                                      "belief_H32_training.csv", "belief_H100_training.csv") if (g3 / f).exists()]
        plan["g3_darkroom/agents"] = [(f, f.name) for f in sorted((g3 / "agents").glob("drdpt_*.pt")) if not f.name.endswith("_resume.pt")]
        if (g3 / "report.json").exists():
            plan["g3_darkroom"] += [(g3 / f, f) for f in ("report.json", "summary_H32.csv", "summary_H100.csv") if (g3 / f).exists()]
    g3b = ROOT / "results" / "g3_bandit"                       # G3-BANDIT session-1 outputs, committed BEFORE the test session
    if (g3b / "frozen_params.json").exists():
        plan["g3_bandit"] = [(g3b / f, f) for f in ("gate.csv", "frozen_params.json", "frozen_params_a1.json", "belief_H100.pt", "belief_H500.pt", "belief_H32.pt",
                                                     "belief_H100_training.csv", "belief_H500_training.csv", "belief_H32_training.csv") if (g3b / f).exists()]
        plan["g3_bandit/agents"] = [(f, f.name) for f in sorted((g3b / "agents").glob("bdpt_*.pt")) if not f.name.endswith("_resume.pt")]
        if (g3b / "report.json").exists():
            plan["g3_bandit"] += [(g3b / f, f) for f in ("report.json", "summary_H100.csv", "summary_H500.csv", "summary_H32.csv") if (g3b / f).exists()]
    for d, items in plan.items():
        (R / d).mkdir(parents=True, exist_ok=True)
        for src, name in items:
            shutil.copy2(src, R / d / name)
    frozen = {p: sha(ROOT / p) for p in ("checkpoints/c_belief_net_pure.pt", "checkpoints/c_belief_net_residual_stage0.pt", "PREREGISTRATION.md",
                                         "C_TEACHER_TEST.md", "C_BELIEF_STAGE0.md", "C_BELIEF_STAGE1.md", "C_BELIEF_STAGE2.md", "C_DLMM_STAGE3.md", "G1_GENERALIZATION.md", "G_SLIPSHIFT.md", "G2_SCALE.md", "COST_STUDY.md", "configs/pilot.yaml", "configs/c5_confirm.yaml")}
    frozen.update({f"reference/c_dlmm_stage3/models/transformer_tau1_r2_s{s}.pt": sha(ROOT / "results" / "c_dlmm_stage3_kaggle" / "models" / f"transformer_tau1_r2_s{s}.pt") for s in range(3)})
    (R / "FROZEN_SHA256.json").write_text(json.dumps(frozen, indent=1))
    print("reference/ written")


if __name__ == "__main__":
    import sys
    NBDIR.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    if "--reference" in sys.argv:
        reference(); raise SystemExit
    for k, s in NOTEBOOKS.items():
        print(write_nb(k, s))
    shutil.copy2(ROOT / "notebooks" / "boardmem_c5_confirmatory.ipynb", NBDIR / "03_experiment_A_bayesian_imagine.ipynb")
    if "--notebooks-only" not in sys.argv:
        bundle()
