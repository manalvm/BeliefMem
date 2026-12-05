"""Build boardmem_c4_kaggle.ipynb (C4, exploratory) and rebuild dist/boardmem_project.zip (which contains it).
Usage: python scripts/build_c4_notebook.py"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bkb", ROOT / "scripts" / "build_kaggle_bundle.py")
bkb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bkb)
setup_code = [s for t, s in bkb.CELLS if t == "code"][1]   # project location, deps, restore of previous outputs
tests_code = [s for t, s in bkb.CELLS if t == "code"][2]   # unit tests of both packages
C = []
md = lambda s: C.append(("md", s.strip("\n")))
code = lambda s: C.append(("code", s.strip("\n")))

md(r"""
# BoardMem C4 (exploratory) — structure-aware memory selection on the frozen DPT

Separate from the C1–C3 notebook; C1–C3 results are not touched. The DPT is **not retrained** (bundled checkpoint, SHA-256 checked).

**What runs**
1. **Pilot** (validation boards only, no test boards): training labels (the C3 labels are imported and checked if the
   C3 output is attached, otherwise recomputed identically), 20 validation boards x 15 (setting, slip) combos,
   seed-0 managers U, UV (C3 design) and S, S-noset, SV (structure-aware), diversity weight mu tuned on validation.
2. **Gate** (pre-stated): the best C4 method on validation must beat the retrained U by >= 0.10 in kappa, with the
   board-bootstrap CI of its return difference above 0, and match the validation-chosen best heuristic (kappa >= 0).
3. **Full run — only if the gate passes** (or `FORCE_FULL = True`): remaining validation boards, 100 test boards x 15
   combos, manager seeds 0-2, tables and figure.

Settings: original S1 / S1-NS / S1-REC and **short current-regime** S1-NS-short / S1-REC-short (current board = last 4 of
32 memories, stale memories common). Everything is resumable (finished boards / models are saved and skipped).
""")
md("## 1. Setup")
code(r"""
# ======================= USER SETTINGS =======================
MODE = "quick"            # "quick" (pipeline check, minutes; numbers are NOT results) or "full"
RUN_FULL_IF_GATE_PASSES = True
FORCE_FULL = False        # True runs the full stage even if the pilot gate fails (report it as such)
CLEAN_RESULTS = False     # True DELETES all results of this MODE (including C1-C3 files restored from attached outputs)
# =============================================================
assert MODE in ("quick", "full")
import os
C4_WORKERS = os.cpu_count() or 2
""")
code(setup_code)
code(tests_code)
md("## 2. C4 pilot and gate (validation boards only)")
code(r"""
from boardmem.c3 import sha256
from boardmem.c4 import run_pilot, run_full
def stage(name, fn):
    t = time.time(); out = fn(); INFO["stages"][name] = round(time.time() - t, 1); print(f"[{name}] {INFO['stages'][name]} s"); return out
C4_ALL = yaml.safe_load(open(PROJ / "boardmem" / "configs" / "c4.yaml"))
ccfg = dict(C4_ALL[MODE])
ccfg["backbone_path"] = str(PROJ / "boardmem" / ccfg["backbone"]); ccfg["device"] = "cpu"
sums = dict(l.split()[::-1] for l in open(PROJ / "boardmem" / "checkpoints" / "SHA256SUMS"))
assert sha256(Path(ccfg["backbone_path"])) == sums[Path(ccfg["backbone_path"]).name], "checkpoint changed"
ccfg["backbone_sha256"] = sums[Path(ccfg["backbone_path"]).name]
c3_data = RESULTS / "c3" / "data"          # present if the C3 output was attached (restored above)
ccfg["c3_data_dir"] = str(c3_data) if c3_data.exists() else None
print("C3 training labels imported from previous output:", bool(ccfg["c3_data_dir"]))
C4OUT = RESULTS / "c4"
P = stage("c4_pilot", lambda: run_pilot(ccfg, C4OUT, workers=C4_WORKERS))
print(json.dumps(P["gate"], indent=1, default=float))
display(Markdown("**Validation kappa (pilot, seed 0; h* chosen on the same validation boards)**")); display(P["kappa"].round(3))
display(P["kappa_by_group"].round(3))
""")
md("## 3. Full C4 run (only if the gate passed)")
code(r"""
FULL = None
if (P["gate"]["PASS"] and RUN_FULL_IF_GATE_PASSES) or FORCE_FULL:
    FULL = stage("c4_full", lambda: run_full(ccfg, C4OUT, workers=C4_WORKERS, force=FORCE_FULL))
    show = ["family", "n_boards", "J_mean", "J_median", "J_hstar", "J_oracle", "kappa", "kappa_lo", "kappa_hi", "dJ_vs_hstar", "dJ_lo", "dJ_hi"]
    display(Markdown("**Test kappa by setting group and budget**")); display(FULL["c4_kappa_test_by_group"][["group", "B"] + show].round(3))
    display(Markdown("**Paired contrasts (test)**")); display(FULL["c4_contrasts_test"].round(3))
    display(FULL["c4_stale_frac_test"].round(3))
    if (C4OUT / "fig_c4_kappa.png").exists(): display(Image(filename=str(C4OUT / "fig_c4_kappa.png")))
else:
    display(Markdown("> **Gate not passed - full C4 run NOT launched** (pre-stated rule). The pilot tables above are the result."))
""")
md("## 4. Export")
code(r"""
INFO["finished_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
(C4OUT / "RUN_INFO_C4.json").write_text(json.dumps(INFO, indent=2, default=str))
zp = WORK / f"boardmem_c4_results_{MODE}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(C4OUT.rglob("*")):
        if f.is_file(): z.write(f, f.relative_to(WORK))
print(zp, round(zp.stat().st_size / 1e6, 1), "MB"); print(INFO["stages"])
""")


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in C]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": False}}
    nbf.validate(nb); nbf.write(nb, ROOT / "boardmem_c4_kaggle.ipynb")
    print(ROOT / "boardmem_c4_kaggle.ipynb")
    bkb.build()  # rebuild the project ZIP so it contains the C4 code + this notebook


if __name__ == "__main__":
    build()
