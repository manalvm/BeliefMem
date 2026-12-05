"""Build notebooks/boardmem_c5_confirmatory.ipynb (Experiment A) and dist/boardmem_c5_confirm.zip (Kaggle dataset /
GitHub release snapshot of every git-tracked file + COMMIT). Usage: python scripts/build_c5_confirm.py"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "boardmem_c5_confirmatory.ipynb"
ZIP = ROOT / "dist" / "boardmem_c5_confirm.zip"
C: list = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Experiment A — Change-aware Bayesian IMAGINE: pre-registered confirmatory study 2

**What this is.** A confirmatory test of a *model-based context selector* for a frozen Decision-Pretrained Transformer
(DPT) on BoardMem (controlled-dice Snakes & Ladders with slips and layout changes). It is **not a learned memory
manager**: nothing is trained here. The method chooses which candidate memory set the frozen DPT keeps by evaluating
the DPT's induced policy on boards sampled from a posterior reconstructed from the **observable** history.

**Pre-registration.** `PREREGISTRATION.md` (SHA-256 verified below) fixes the hypotheses, the frozen
hyper-parameters, the 1,200 new boards (seeds 2,000,000+), the statistics and the decision rules *before* any study
board is evaluated. The earlier failed confirmatory test (Study 1) is reported with every result.

| Section | Content |
|---|---|
| 1 | Setup, reproducible dependencies, integrity checks, unit tests |
| 2 | Frozen DPTs, boards and histories, the four methods, a worked Bayesian IMAGINE example |
| 3 | Main run (resumable; DPT seed 0 first) |
| 4 | **Primary confirmatory analysis (H1)** with the automatic decision |
| 5 | Secondary analyses (Holm) and the pre-specified meta-analysis with Study 1 |
| 6 | Exploratory analyses and the failure / catastrophic-loop analysis (no significance claims) |
| 7 | Figures, export, automatically generated results statement |

`MODE = "quick"` (2 boards from a separate seed range) only checks the pipeline - **its numbers are not results**.
`MODE = "full"` runs the pre-registered study: 1,200 boards x 30 conditions x 3 DPT seeds = 108,000 instances,
~4-5 h on Kaggle's 4 CPUs (no GPU needed). Use **Save Version -> Save & Run All (Commit)**.
""")
md("## 1. Setup")
code(r"""
# ======================= USER SETTINGS =======================
MODE = "quick"           # "quick" (pipeline check, ~5 min) or "full" (the pre-registered study)
RUN_TESTS = True         # unit tests of both packages; the run stops if any test fails
N_WORKERS = None         # None = all CPU cores
GITHUB_URL = ""          # optional: "https://github.com/<you>/boardmem.git" (needs Internet ON); "" = use the Kaggle dataset
GITHUB_REF = ""          # tag or commit to check out when cloning
# =============================================================
assert MODE in ("quick", "full")
""")
code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, importlib.util, platform, hashlib
from pathlib import Path
INPUT = Path(os.environ.get("BOARDMEM_INPUT_DIR", "/kaggle/input"))
WORK = Path(os.environ.get("BOARDMEM_WORK_DIR", "/kaggle/working")); WORK.mkdir(parents=True, exist_ok=True)
PROJ = WORK / "boardmem"
is_proj = lambda p: (p / "src" / "boardmem" / "c5confirm.py").is_file() and (p / "third_party" / "smart-dice-rl" / "src").is_dir()

def locate():
    if GITHUB_URL:
        shutil.rmtree(PROJ, ignore_errors=True)
        subprocess.run(["git", "clone", "--quiet", GITHUB_URL, str(PROJ)], check=True)
        if GITHUB_REF: subprocess.run(["git", "-C", str(PROJ), "checkout", "--quiet", GITHUB_REF], check=True)
        return "git", GITHUB_URL
    found = []
    for base in (INPUT, WORK):
        if not base.exists(): continue
        for dp, dn, fn in os.walk(base):
            p = Path(dp)
            if p == PROJ or p.name.startswith("results"): dn[:] = []; continue
            if is_proj(p): found.append(("dir", p)); dn[:] = []; continue
            if "boardmem_c5_confirm.zip" in fn: found.append(("zip", p / "boardmem_c5_confirm.zip"))
            if len(p.relative_to(base).parts) >= 6: dn[:] = []
    if not found: raise FileNotFoundError("Add the Kaggle Dataset containing boardmem_c5_confirm.zip (Add Input), or set GITHUB_URL.")
    kind, src = sorted(found, key=lambda x: x[0] != "dir")[0]
    shutil.rmtree(PROJ, ignore_errors=True)
    if kind == "dir":
        shutil.copytree(src, PROJ, ignore=shutil.ignore_patterns("__pycache__", "results*"))
    else:
        tmp = WORK / "_x"; shutil.rmtree(tmp, ignore_errors=True); zipfile.ZipFile(src).extractall(tmp)
        inner = next(p for p in [tmp, *tmp.iterdir()] if is_proj(p)); shutil.move(str(inner), str(PROJ)); shutil.rmtree(tmp, ignore_errors=True)
    return kind, src

kind, src = locate(); print("project:", kind, src, "->", PROJ)
need = [m for m in ("numpy", "pandas", "scipy", "matplotlib", "yaml", "torch", "gymnasium", "pytest") if importlib.util.find_spec(m) is None]
if need:
    pkg = {"yaml": "PyYAML"}
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(PROJ / "wheels"), *[pkg.get(m, m) for m in need]], capture_output=True, text=True)
    if r.returncode: r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *[pkg.get(m, m) for m in need]], capture_output=True, text=True)
    print("installed", need, "rc", r.returncode, r.stderr[-300:])
SRC = [str(PROJ / "src"), str(PROJ / "third_party" / "smart-dice-rl" / "src")]
for s in SRC:
    if s not in sys.path: sys.path.insert(0, s)
os.environ["PYTHONPATH"] = os.pathsep.join(SRC + [os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd, yaml, torch, scipy, matplotlib
import boardmem, smart_dice
from boardmem import c5confirm as A
from IPython.display import display, Markdown, Image
assert Path(boardmem.__file__).resolve().is_relative_to(PROJ.resolve())
CFG = yaml.safe_load(open(PROJ / "configs" / "c5_confirm.yaml"))
RESULTS = WORK / f"results_c5confirm_{MODE}"; RESULTS.mkdir(parents=True, exist_ok=True)
N_WORKERS = N_WORKERS or os.cpu_count() or 2
INFO = {"mode": MODE, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "torch": torch.__version__, "matplotlib": matplotlib.__version__, "cpu_count": os.cpu_count(), "workers": N_WORKERS,
        "smart_dice": smart_dice.__version__, "boardmem": boardmem.__version__, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
print(json.dumps(INFO, indent=1))
if MODE == "quick": display(Markdown("> **QUICK MODE** - pipeline verification on 2 non-study boards; numbers are NOT results."))
""")
code(r"""
# Integrity checks: pre-registration, frozen inputs, checkpoints, code version, seed ranges
checks = {}
checks["preregistration sha256"] = A.sha256(PROJ / CFG["preregistration"]) == CFG["preregistration_sha256"]
checks["frozen tuning sha256"] = A.sha256(PROJ / CFG["frozen_tuning"]) == CFG["frozen_tuning_sha256"]
checks["Study-1 board diffs sha256"] = A.sha256(PROJ / CFG["study1_board_diffs"]) == CFG["study1_board_diffs_sha256"]
sums = dict(l.split()[::-1] for l in open(PROJ / "checkpoints" / "SHA256SUMS"))
for d, ck in CFG["checkpoints"].items():
    checks[f"DPT seed {d} checkpoint sha256"] = A.sha256(PROJ / ck) == sums[Path(ck).name]
A.check_seed_ranges(CFG); checks["seed ranges disjoint from all earlier studies"] = True
FP = A.frozen_params(CFG, PROJ); checks["frozen hyper-parameters = pre-registered values"] = True
INFO["commit"] = (PROJ / "COMMIT").read_text().strip() if (PROJ / "COMMIT").exists() else subprocess.run(
    ["git", "-C", str(PROJ), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
INFO["preregistration_sha256"] = CFG["preregistration_sha256"]
display(pd.Series(checks, name="ok").to_frame()); print("code commit:", INFO["commit"]); print("pre-registration sha256:", CFG["preregistration_sha256"])
assert all(checks.values()), "integrity check failed - do not run the study"
print("frozen parameters:", json.dumps({k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in FP.items()}))
""")
code(r"""
if RUN_TESTS:
    for name, d in (("smart_dice", PROJ / "third_party" / "smart-dice-rl"), ("boardmem", PROJ)):
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests"], cwd=d,
                           capture_output=True, text=True, env={**os.environ})
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
        print(name, "->", last); INFO[f"tests_{name}"] = last
        assert r.returncode == 0, f"{name} tests failed"
""")
md("## 2. Frozen DPTs, boards, histories and methods")
code(r"""
from boardmem.dpt import DPTAgent
dpt_seeds = CFG["dpt_seeds_full"] if MODE == "full" else CFG["dpt_seeds_quick"]
for d in dpt_seeds:
    ag = DPTAgent(str(PROJ / CFG["checkpoints"][d]), device="cpu")
    c = ag.cfg
    print(f"DPT seed {d}: variant={c.variant} arch={c.arch} steps={c.steps} d_model={c.d_model} layers={c.n_layers} "
          f"params={sum(p.numel() for p in ag.model.parameters()):,}")
""")
code(r"""
# Example (a quick-range board, never a study board): layouts, history and staleness for every setting
seed = CFG["quick_seed_offset"]
rows = []
for st in A.SETTINGS:
    bank, cur, nj = A.build_instance(seed, st, 0.1)
    rows.append({"setting": st, "history": len(bank), "stale_fraction": float(np.mean(bank.regime != bank.regime.max())),
                 "current_ladders": dict(cur.board.ladders), "current_snakes": dict(cur.board.snakes)})
display(pd.DataFrame(rows))
""")
md(r"""
**Methods (all frozen; see `PREREGISTRATION.md`).** Candidates: fifo / dedup_latest / jump_priority / removal_effect at
k = B and at the frozen tuned k.
1. *Best fixed rule*: jump_priority, k = 8.
2. *Point IMAGINE*: board reconstructed by "newest observation wins", slip assumed 0.1; pick the candidate with the best
   imagined return unless the gain over the rule is <= delta = 2.
3. *Bayesian IMAGINE*: slip-aware posterior over the current board (C1 BayesPlanner likelihood), slip estimated from the
   history, older observations down-weighted by exp(-age/16); 32 sampled boards; pick by posterior-mean imagined return
   (beta = 0, delta = 0).
4. *Privileged best candidate*: the truly best candidate (upper bound only).
""")
code(r"""
# Worked example on a quick-range board: imagined vs true return for every candidate
spec = {"seed": CFG["quick_seed_offset"] + 1, "board": 1, "setting": "S1-NS-short", "p": 0.1, "dpt_seed": 0,
        "klist": {B: {r: sorted({B, FP["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)},
        "ckpt": str(PROJ / CFG["checkpoints"][0]), "bayes_tau": FP["bayes_tau"], "n_samples": CFG["n_posterior_samples"]}
_, ex = A.job(spec)
ex = pd.DataFrame(ex)
display(ex[ex.B == 8][["rule", "k", "J", "imag_point", "bayes_mean", "bayes_std", "p_hat", "recon_err_point", "recon_err_bayes"]].round(2))
display(A.select(ex, FP)[["B", "method", "J", "chosen", "fallback"]].round(2))
""")
md("## 3. Main run (resumable: every finished job is saved; seed 0 runs first)")
code(r"""
# Resume support: if the output of a stopped version of this notebook is attached as input, reuse its finished jobs
restored = 0
for prev in INPUT.rglob(f"results_c5confirm_{MODE}"):
    if prev.resolve() == RESULTS.resolve(): continue
    for f in (prev / "shards").glob("*.pkl"):
        dst = RESULTS / "shards" / f.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); restored += 1
print("restored finished jobs from previous runs:", restored)
t0 = time.time()
ROWS = A.run_study(CFG, PROJ, RESULTS, MODE, dpt_seeds, N_WORKERS)
INFO["run_minutes"] = round((time.time() - t0) / 60, 1)
print(f"{len(ROWS):,} candidate rows; {ROWS.groupby(['dpt_seed','board','setting','p','B']).ngroups:,} evaluation instances; {INFO['run_minutes']} min")
""")
md("## 4. Primary confirmatory analysis (H1, DPT seed 0)")
code(r"""
RES = A.analyse(CFG, PROJ, ROWS, RESULTS)
REP = RES["report"]
h1 = REP["H1_primary"]
display(Markdown(f"**H1: Bayesian IMAGINE - point IMAGINE (seed 0, {REP['n_boards']} boards)**: "
                 f"{h1['estimate']:+.3f} moves, 95% CI [{h1['ci95'][0]:+.3f}, {h1['ci95'][1]:+.3f}], "
                 f"90% CI [{h1['ci90'][0]:+.3f}, {h1['ci90'][1]:+.3f}], paired t p = {h1['paired_t_p']:.4f}  \n"
                 f"**Pre-registered decision: {h1['decision'].upper()}** (SESOI = {CFG['sesoi']} moves)"))
""")
md("## 5. Secondary analyses (Holm-corrected) and the pre-specified meta-analysis with Study 1")
code(r"""
sec = pd.DataFrame(REP["secondary"]).T
display(sec.assign(ci95=sec.ci95.map(lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]")).round(4))
meta = REP["meta_study1_test_plus_study2"]
display(Markdown(f"**Meta-analysis (Study-1 test n={meta['study1']['n']}: {meta['study1']['estimate']:+.3f}; "
                 f"Study-2 n={meta['study2']['n']}: {meta['study2']['estimate']:+.3f})** -> {meta['estimate']:+.3f} "
                 f"[{meta['ci95'][0]:+.3f}, {meta['ci95'][1]:+.3f}] (fixed effect; validation gate excluded)"))
display(RES["tables"]["summary_by_seed"].round(3))
""")
md("## 6. Exploratory analyses (no significance claims) and failure / catastrophic-loop analysis")
code(r"""
ex = pd.DataFrame(REP["exploratory"]).T
display(ex.assign(ci95=ex.ci95.map(lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]")).round(3))
display(RES["tables"]["summary_by_group_B"][lambda d: d.dpt_seed == 0].round(3))
display(RES["tables"]["summary_by_p"][lambda d: d.dpt_seed == 0].round(3))
display(Markdown("**Failures (J <= -60), seed 0.** `catastrophic_loop_share` = share whose true success probability is < 0.5; "
                 "`imag_minus_true` = how optimistic the method's imagination was on those games; reconstruction errors use the true board "
                 "only after selection (analysis only)."))
display(RES["tables"]["failure_analysis"].round(3))
""")
md("## 7. Figures, export and results statement")
code(r"""
for f in ("fig_forest_bayes_vs_point.png", "fig_board_diff_hist.png", "fig_returns_failures.png"):
    display(Image(filename=str(RESULTS / f)))
""")
code(r"""
INFO["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
(RESULTS / "RUN_INFO.json").write_text(json.dumps(INFO, indent=2, default=str))
for f in ("PREREGISTRATION.md", "configs/c5_confirm.yaml", "frozen/tuning_val_select.json", "frozen/study1_test_board_diffs.csv"):
    (RESULTS / "inputs").mkdir(exist_ok=True); shutil.copy2(PROJ / f, RESULTS / "inputs" / Path(f).name)
zp = WORK / f"boardmem_c5confirm_results_{MODE}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RESULTS.rglob("*")):
        if f.is_file(): z.write(f, f.relative_to(WORK))
print(zp, round(zp.stat().st_size / 1e6, 1), "MB")
""")
code(r"""
# Results statement generated only from the pre-registered decision rules
h1, sec, meta = REP["H1_primary"], REP["secondary"], REP["meta_study1_test_plus_study2"]
fmt = lambda r: f"{r['estimate']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
txt = [f"## Results statement ({'QUICK MODE - NOT RESULTS' if MODE == 'quick' else 'pre-registered confirmatory study 2'})",
       f"- Method type: model-based context selection with a frozen DPT (**not** a learned memory manager).",
       f"- Study 1 (earlier final test, reported in full): Bayes - point +0.074 [-0.668, +0.863]; primary not confirmed.",
       f"- **H1 (primary, seed 0, {REP['n_boards']} boards): Bayes - point {fmt(h1)} -> {h1['decision']}.**",
       f"- Pre-specified meta-analysis (Study-1 test + Study 2): {fmt(meta)}."]
for k, v in sec.items():
    txt.append(f"- {k}: {fmt(v)}, Holm p = {v['p_holm']:.4f} (secondary)")
txt.append("- Exploratory analyses are descriptive only; the privileged best candidate is an upper bound, never a comparison claim.")
display(Markdown("\n".join(txt))); (RESULTS / "RESULTS_STATEMENT.md").write_text("\n".join(txt))
""")


def build():
    nb = nbf.v4.new_notebook(); nb.cells = C
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i:02d}"  # deterministic ids -> rebuilding gives a byte-identical notebook
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": False}}
    nbf.validate(nb); NB.parent.mkdir(parents=True, exist_ok=True); nbf.write(nb, NB); print(NB)


def bundle():
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("commit all changes before building the bundle (the ZIP must match a commit):\n" + dirty)
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, Path("boardmem") / f)
        z.writestr("boardmem/COMMIT", commit + "\n")
    print(ZIP, round(ZIP.stat().st_size / 1e6, 2), "MB, commit", commit)


if __name__ == "__main__":
    import sys
    build()
    if "--notebook-only" not in sys.argv:
        bundle()
