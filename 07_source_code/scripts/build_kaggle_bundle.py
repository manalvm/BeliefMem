"""Build dist/boardmem_project.zip (boardmem + pinned smart_dice source + offline wheels) and
boardmem_kaggle.ipynb.  Usage: python scripts/build_kaggle_bundle.py"""

from __future__ import annotations

import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SMART = Path("/home/user/smart-dice-rl")
NB = ROOT / "boardmem_kaggle.ipynb"
ZIP = ROOT / "dist" / "boardmem_project.zip"
CELLS: list[tuple[str, str]] = []
md = lambda s: CELLS.append(("md", s.strip("\n")))
code = lambda s: CELLS.append(("code", s.strip("\n")))

md(r"""
# BoardMem — Oracle-grounded, validity-aware memory for frozen in-context RL (Kaggle notebook)

Research code for the BoardMem proposal. It imports the `boardmem` package and the pinned, unmodified
`smart_dice` course project (v1.0.0) from the uploaded ZIP.

| Section | What it does | Hardware |
|---|---|---|
| 1 | Setup, imports, tests | CPU |
| 2 | **E0 / C1+C2 pilot** with the BayesPlanner information-reference agent (exact oracles) | CPU (parallel) |
| 3 | **DPT pretraining** (stationary backbone + DPT-NS baseline) | **GPU** |
| 4 | **Gate G2**: does the frozen DPT genuinely learn from context? | GPU/CPU |
| 5 | **C1/C2 with the frozen DPT** (oracle gap, decomposition, stale-vs-harmful) | GPU |
| 6 | **C3: learned Utility + Validity memory manager** on the frozen DPT (bundled checkpoints, no retraining) | CPU (parallel) |
| 7 | Export results ZIP | — |

`MODE = "quick"` verifies the pipeline in minutes (numbers are NOT results). `MODE = "full"` runs the planned experiments.

**Interruptions are safe:** DPT training writes an exact resume checkpoint every 1000 steps and finished models are
skipped; oracle experiments save every board as soon as it finishes. Re-running the notebook continues where it stopped.
For long runs use **Save Version → Save & Run All (Commit)** (runs in the background; outputs are kept).
""")
md("## 1. Setup")
code(r"""
# ======================= USER SETTINGS =======================
MODE = "quick"                       # "quick" (pipeline check) or "full"
RUN_PILOT = (MODE == "quick")        # Section 2 is CPU-only and independent of the GPU work; set True to run it here
RUN_DPT = False                      # Sections 3-5: retrain the DPT (GPU, ~6.6 h). False = use the bundled frozen checkpoints
RUN_C3 = True                        # Section 7: C3 memory manager (CPU is enough; no GPU quota needed)
DPT_VARIANTS = ["stationary", "nonstationary"]
DPT_SEEDS = [0, 1, 2]                # full mode; quick mode uses [0]
DPT_STEPS_FULL = 20_000
DPT_ORACLE_VARIANT_SEED = ("stationary", 0)   # backbone used for the C1/C2 DPT experiment
CLEAN_RESULTS = False                # True DELETES all results AND checkpoints of this MODE - normally keep False
# =============================================================
assert MODE in ("quick", "full")
import os; C3_WORKERS = os.cpu_count() or 2
""")
code(r"""
import os, sys, json, time, shutil, zipfile, subprocess, importlib.util, platform
from pathlib import Path
INPUT_DIR = Path(os.environ.get("BOARDMEM_INPUT_DIR", "/kaggle/input"))
WORK = Path(os.environ.get("BOARDMEM_WORK_DIR", "/kaggle/working")); WORK.mkdir(parents=True, exist_ok=True)
PROJ = WORK / "boardmem_project"
ZIP_NAME = "boardmem_project.zip"

def _is_proj(p): return (p / "boardmem" / "src" / "boardmem" / "__init__.py").is_file() and (p / "smart-dice-rl" / "src" / "smart_dice").is_dir()
def locate():
    found = []
    for base in (INPUT_DIR, WORK):
        if not base.exists(): continue
        for dp, dn, fn in os.walk(base):
            p = Path(dp)
            if p == PROJ or p.name.startswith("results"): dn[:] = []; continue
            if _is_proj(p): found.append(("dir", p)); dn[:] = []; continue
            if ZIP_NAME in fn: found.append(("zip", p / ZIP_NAME))
            if len(p.relative_to(base).parts) >= 6: dn[:] = []
    if not found: raise FileNotFoundError(f"Add the Kaggle Dataset containing {ZIP_NAME} (Add Input) and re-run.")
    return sorted(found, key=lambda x: x[0] != "dir")[0]

kind, src = locate()
shutil.rmtree(PROJ, ignore_errors=True)
if kind == "dir":
    shutil.copytree(src, PROJ, ignore=shutil.ignore_patterns("__pycache__", "results*"))
else:
    tmp = WORK / "_x"; shutil.rmtree(tmp, ignore_errors=True)
    zipfile.ZipFile(src).extractall(tmp)
    inner = next(p for p in [tmp, *tmp.iterdir()] if _is_proj(p)); shutil.move(str(inner), str(PROJ)); shutil.rmtree(tmp, ignore_errors=True)
print("project:", kind, src, "->", PROJ)

need = [m for m, pkg in {"gymnasium": "gymnasium", "pytest": "pytest", "scipy": "scipy", "yaml": "PyYAML", "torch": "torch"}.items()
        if importlib.util.find_spec(m) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(PROJ / "wheels"), *need], capture_output=True, text=True)
    if r.returncode: r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    print("installed:", need, "rc", r.returncode, r.stderr[-300:])
else:
    print("all dependencies present")
SRC = [str(PROJ / "smart-dice-rl" / "src"), str(PROJ / "boardmem" / "src")]
for s in SRC:
    if s not in sys.path: sys.path.insert(0, s)
os.environ["PYTHONPATH"] = os.pathsep.join(SRC + [os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd, yaml, torch
import smart_dice, boardmem
from IPython.display import display, Image, Markdown
assert Path(boardmem.__file__).resolve().is_relative_to(PROJ.resolve())
RESULTS = WORK / f"results_boardmem_{MODE}"      # quick and full never share checkpoints
if CLEAN_RESULTS: shutil.rmtree(RESULTS, ignore_errors=True)
RESULTS.mkdir(parents=True, exist_ok=True)
# Resume support: if the output of a previous run/version of this notebook is attached as input,
# copy its checkpoints and finished shards here (existing files are never overwritten).
restored = 0
for prev in INPUT_DIR.rglob(f"results_boardmem_{MODE}"):
    if not prev.is_dir() or prev.resolve() == RESULTS.resolve(): continue
    for f in prev.rglob("*"):
        if f.is_file() and (f.suffix in (".pt", ".pkl") ) and not f.name.endswith(".tmp"):
            dst = RESULTS / f.relative_to(prev)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); restored += 1
print("restored checkpoint/shard files from previous runs:", restored)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INFO = {"mode": MODE, "python": platform.python_version(), "torch": torch.__version__, "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, "cpu_count": os.cpu_count(),
        "smart_dice": smart_dice.__version__, "boardmem": boardmem.__version__, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "stages": {}}
print(json.dumps(INFO, indent=1))
if MODE == "quick": display(Markdown("> **QUICK MODE** - pipeline verification only; numbers are not results."))
""")
code(r"""
# Unit tests of both packages (smart_dice course project must be unchanged; boardmem extensions)
for name, d in (("smart_dice", PROJ / "smart-dice-rl"), ("boardmem", PROJ / "boardmem")):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests"], cwd=d,
                       capture_output=True, text=True, env={**os.environ})
    print(name, "->", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:])
    INFO[f"tests_{name}"] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "error"
    assert r.returncode == 0, f"{name} tests failed"
""")
md("## 2. E0 pilot — oracle gap (C1), stale-memory decomposition (C2), stale vs harmful (H2c) — BayesPlanner agent")
code(r"""
from boardmem.pilot import run_pilot
from boardmem.summarize import write_all
from boardmem.figures import all_figures
CFG_ALL = yaml.safe_load(open(PROJ / "boardmem" / "configs" / "pilot.yaml"))
def stage(name, fn):
    t = time.time(); out = fn(); INFO["stages"][name] = round(time.time() - t, 1); print(f"[{name}] {INFO['stages'][name]} s"); return out
if RUN_PILOT:
    pcfg = dict(CFG_ALL["full" if MODE == "full" else "quick"]); pcfg["agent"] = "bayes"
    stage("pilot_bayes", lambda: run_pilot(pcfg, RESULTS / "pilot_bayes", workers=os.cpu_count() or 2))
    tabs = write_all(RESULTS / "pilot_bayes", CFG_ALL["gate"]["rho_threshold"])
    cols = ["setting", "p", "H", "B", "n_test", "oracle", "J_opt", "J_random", "J_fifo", "J_dedup_latest", "J_jump_priority",
            "J_removal_effect", "J_star", "h_star(val)", "gap_mean", "gap_ci_lo", "gap_ci_hi", "rho", "rho_ci_lo", "rho_ci_hi", "gate_pass"]
    display(tabs["oracle_gap"][cols].round(3)); display(tabs["greedy_validation"].round(3))
    display(tabs["c2_decomposition"].round(3)); display(tabs["h2c_validity_vs_harm"].round(3))
    print("GATE G1 (pilot) passed in", int(tabs["oracle_gap"].gate_pass.sum()), "of", len(tabs["oracle_gap"]), "conditions")
    for pth in all_figures(RESULTS / "pilot_bayes", "bayes"): display(Image(filename=str(pth)))
""")
md("## 3. DPT pretraining (GPU) — stationary backbone and DPT-NS baseline")
code(r"""
from boardmem.dpt import DPTConfig, train_dpt
CKPTS = {}
if RUN_DPT:
    seeds = DPT_SEEDS if MODE == "full" else [0]
    for variant in DPT_VARIANTS:
        for seed in seeds:
            cfg = DPTConfig(variant=variant, seed=seed, steps=DPT_STEPS_FULL if MODE == "full" else 300,
                            n_train_boards=4000 if MODE == "full" else 100, batch_size=256 if MODE == "full" else 64)
            # saves a resume checkpoint every 1000 steps (100 in quick mode); re-running continues, finished models are skipped
            CKPTS[(variant, seed)] = stage(f"train_{variant}_{seed}", lambda: train_dpt(
                cfg, RESULTS / "dpt", device=DEVICE, log_every=2000 if MODE == "full" else 100,
                ckpt_every=1000 if MODE == "full" else 100))
    print(CKPTS)
""")
md("## 4. Gate G2 — does the frozen DPT genuinely learn from context?")
code(r"""
from boardmem.dpt import DPTAgent
from boardmem.dpt_eval import icl_checks, g2_summary
G2 = {}
if RUN_DPT:
    nb = 100 if MODE == "full" else 4
    for key, ck in CKPTS.items():
        df = stage(f"g2_{key[0]}_{key[1]}", lambda: icl_checks(DPTAgent(ck, device=DEVICE), 30, n_boards=nb))
        df.to_csv(RESULTS / "dpt" / f"icl_{key[0]}_seed{key[1]}.csv", index=False)
        G2[key] = g2_summary(df); G2[key].to_csv(RESULTS / "dpt" / f"g2_{key[0]}_seed{key[1]}.csv", index=False)
        display(Markdown(f"**{key}**")); display(G2[key])
""")
md("## 5. C1/C2 with the frozen DPT (oracle gap, decomposition, stale vs harmful)")
code(r"""
if RUN_DPT and DPT_ORACLE_VARIANT_SEED in CKPTS:
    dcfg = dict(CFG_ALL["dpt" if MODE == "full" else "quick"])
    dcfg.update({"agent": "dpt", "dpt_ckpt": str(CKPTS[DPT_ORACLE_VARIANT_SEED]), "device": DEVICE})
    stage("pilot_dpt", lambda: run_pilot(dcfg, RESULTS / "pilot_dpt", workers=1))
    dt = write_all(RESULTS / "pilot_dpt", CFG_ALL["gate"]["rho_threshold"])
    display(dt["oracle_gap"].round(3)); display(dt["c2_decomposition"].round(3)); display(dt["h2c_validity_vs_harm"].round(3))
    for pth in all_figures(RESULTS / "pilot_dpt", "dpt"): display(Image(filename=str(pth)))
""")
md("## 6. C3 — learned Utility + Validity memory manager on the frozen DPT")
md(r"""
Uses the **bundled frozen DPT checkpoints** (`boardmem/checkpoints`, SHA-256 verified) — the backbone is not retrained.
Pipeline (resumable; every finished instance/model is saved and skipped on re-run):
1. labels: oracle Banzhaf signed utility + greedy marginal gains (training boards), validity labels;
2. tuning of lambda_v and lambda_p on **validation boards only**; 3. managers U, UV, UVpen (label budgets x seeds) and V;
4. exact evaluation on test boards; 5. kappa = gap to the oracle closed relative to the best heuristic h* (chosen on validation).
""")
code(r"""
from boardmem.c3 import run_c3, crosscheck_c1, sha256
if RUN_C3:
    C3_ALL = yaml.safe_load(open(PROJ / "boardmem" / "configs" / "c3.yaml"))
    ccfg = dict(C3_ALL[MODE])
    ccfg["backbone_path"] = str(PROJ / "boardmem" / ccfg["backbone"]); ccfg["backbone_ns_path"] = str(PROJ / "boardmem" / ccfg["backbone_ns"])
    sums = dict(l.split()[::-1] for l in open(PROJ / "boardmem" / "checkpoints" / "SHA256SUMS"))
    for pth in (ccfg["backbone_path"], ccfg["backbone_ns_path"]):
        assert sha256(Path(pth)) == sums[Path(pth).name], f"checkpoint changed: {pth}"
    ccfg["backbone_sha256"] = sums[Path(ccfg["backbone_path"]).name]; ccfg["device"] = "cpu"
    C3 = stage("c3", lambda: run_c3(ccfg, RESULTS / "c3", workers=C3_WORKERS))
    print(json.load(open(RESULTS / "c3" / "tuning.json")))
    show = ["B", "family", "n_boards", "J_mean", "J_hstar", "J_oracle", "kappa", "kappa_lo", "kappa_hi", "dJ_vs_hstar", "dJ_lo", "dJ_hi"]
    display(Markdown("**kappa (all settings and slip levels pooled)**")); display(C3["c3_kappa"][show].round(3))
    display(Markdown("**PE3: UV minus U (validity auxiliary loss effect), per label budget**")); display(C3["c3_PE3_UV_minus_U"].round(3))
    display(C3["c3_other_contrasts"].round(3)); display(C3["c3_kappa_by_setting"][["B", "setting"] + show[1:]].round(3))
    display(C3["c3_backbone_NS"].round(3))
    for f in ("fig_c3_label_efficiency.png", "fig_c3_by_setting.png"):
        if (RESULTS / "c3" / f).exists(): display(Image(filename=str(RESULTS / "c3" / f)))
""")
md("## 7. Export")
code(r"""
INFO["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
(RESULTS / "RUN_INFO.json").write_text(json.dumps(INFO, indent=2, default=str))
shutil.copytree(PROJ / "boardmem" / "configs", RESULTS / "configs_used", dirs_exist_ok=True)
zp = WORK / f"boardmem_results_{MODE}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RESULTS.rglob("*")):
        if f.is_file(): z.write(f, f.relative_to(WORK))
print(zp, round(zp.stat().st_size / 1e6, 1), "MB"); print(INFO["stages"])
""")


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": False}}
    nbf.validate(nb); nbf.write(nb, NB)
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    skip = lambda f: any(x in f.parts for x in ("__pycache__", ".pytest_cache", "results", "dist", ".git")) or f.suffix == ".pyc" \
        or any(x.endswith(".egg-info") for x in f.parts)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.rglob("*")):
            if f.is_file() and not skip(f.relative_to(ROOT)):
                z.write(f, Path("boardmem_project/boardmem") / f.relative_to(ROOT))
        for sub in ("src", "tests", "configs", "pyproject.toml", "README.md"):
            p = SMART / sub
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_file() and not skip(f.relative_to(SMART)):
                    z.write(f, Path("boardmem_project/smart-dice-rl") / f.relative_to(SMART))
        for f in sorted((SMART / "wheels").glob("*.whl")):
            z.write(f, Path("boardmem_project/wheels") / f.name)
    print(NB); print(ZIP, round(ZIP.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    build()
