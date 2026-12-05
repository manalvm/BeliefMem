# Experiment A — running the pre-registered confirmatory study on Kaggle

**What it is:** a confirmatory test of *Change-aware Bayesian IMAGINE*, a **model-based context selector** for a frozen
DPT (not a learned memory manager). Hypotheses, frozen parameters, boards and decision rules: `PREREGISTRATION.md`
(SHA-256 `8e65e29b...00f1`, verified by the notebook). Everything is frozen; nothing is tuned on the study boards.

## Files
| File | Purpose |
|---|---|
| `dist/boardmem_c5_confirm.zip` | Kaggle dataset: every git-tracked file of this repo + `COMMIT` (code, 6 frozen DPT checkpoints, vendored `smart_dice` v1.0.0, offline wheels, frozen inputs, tests) |
| `notebooks/boardmem_c5_confirmatory.ipynb` | the notebook (also inside the ZIP) |
| `PREREGISTRATION.md`, `configs/c5_confirm.yaml`, `frozen/` | the pre-registered protocol and frozen inputs (hash-checked) |
| `src/boardmem/c5confirm.py` | the study code (imports the tested BoardMem components unchanged) |

## Run on Kaggle (CPU only)
1. **Create -> New Dataset** -> upload `boardmem_c5_confirm.zip` -> Create.
2. **Create -> New Notebook -> File -> Import Notebook** -> `boardmem_c5_confirmatory.ipynb`.
3. Right panel: **Add Input -> Your Datasets ->** the dataset from step 1. **Accelerator: None** (CPU). Internet can stay off.
4. Optional pipeline check: leave `MODE = "quick"` and **Run All** (~3 min, 2 non-study boards; numbers are not results).
5. The study: set `MODE = "full"` -> **Save Version -> Save & Run All (Commit)**.
   Runtime: 54,000 jobs (1,200 boards x 15 setting/slip combinations x 3 DPT seeds, each job covering B = 8 and 16),
   ~0.8 CPU-s per job measured here -> **~3 h on 4 CPUs; allow 4-6 h on Kaggle**. RAM < 3 GB. DPT seed 0 (primary) runs first.
6. Download `boardmem_c5confirm_results_full.zip` from the **Output** tab.

**If the session stops:** every finished job is saved in `results_c5confirm_full/shards/`. Open the notebook editor ->
**Add Input -> Notebook Output Files ->** the stopped version -> Commit again with the same settings. The notebook
prints `restored finished jobs from previous runs: <count>` and only runs the rest (results are identical).

## Integrity (all automatic; the run stops if any check fails)
SHA-256 of the pre-registration, frozen tuning, Study-1 differences and all checkpoints; code commit; seed ranges
2,000,000+ disjoint from every earlier study; frozen hyper-parameters equal to the pre-registered values; unit tests of
both packages. The primary decision is applied automatically from the pre-registered table, and the earlier failed
Study-1 test is printed with every result.

## GitHub
The ZIP is a snapshot of the repository at the commit in `COMMIT`. To publish: create an empty GitHub repository, unzip,
then `git init && git add . && git commit -m "BoardMem" && git remote add origin <url> && git push -u origin main`.
With the repository public, the notebook can also clone it directly (`GITHUB_URL`, `GITHUB_REF`, Internet ON).
