# Running BoardMem on Kaggle (GPU)

Files you need (in `dist/`):
* `boardmem_project.zip` — the `boardmem` research code, the unmodified `smart_dice` course project (pinned 1.0.0), tests, configs, offline wheels, and the **six frozen DPT checkpoints** from the full GPU run (`boardmem/checkpoints`, SHA-256 listed in `SHA256SUMS`).
* `boardmem_kaggle.ipynb` — the notebook (also inside the ZIP).

## 1. Upload the project as a Dataset
1. kaggle.com → **Create → New Dataset**.
2. Drag in `boardmem_project.zip`, give it a title (e.g. `boardmem-project`), **Create**. Kaggle unzips it; the notebook finds it automatically either way.

## 2. Import the notebook and turn on the GPU
1. **Create → New Notebook → File → Import Notebook** → `boardmem_kaggle.ipynb`.
2. Right panel → **Input → + Add Input → Datasets → Your Datasets → boardmem-project → Add**.
3. Right panel → **Settings → Accelerator → GPU T4 ×2** (or **GPU P100**). Kaggle requires a phone-verified account to enable GPUs.
4. **Settings → Internet**: can stay **Off** (PyTorch, SciPy etc. are pre-installed on Kaggle; missing small packages install from the bundled wheels).

## 3. First run: Quick mode (≈ 5–15 min) — checks that everything works
* Leave the first code cell as is (`MODE = "quick"`) and click **Run All**.
* Cell order: Section 1 (setup + **unit tests of both packages — the run stops if any test fails**) → 2 (small CPU pilot) → 3 (tiny DPT training) → 4 (G2 checks) → 5 (DPT oracle experiment) → 6 (export).
* Expect the last cell to print the path of `boardmem_results_quick.zip` and the stage timings. Quick numbers are **not** results.
* Check the device line printed by Section 1: `"device": "cuda"` means the GPU is on.

## 4. Real run: Full mode
1. In the first code cell set `MODE = "full"`.
   * Recommended for the deadline: first run with `DPT_SEEDS = [0]` (one backbone per variant), add seeds `[0, 1, 2]` later.
   * `RUN_PILOT` is `False` in full mode (the CPU pilot runs separately; set `True` only if you want to reproduce it here).
2. **Save Version → Save & Run All (Commit)**. This runs in the background — you can close the browser. Outputs are kept with the version.
3. When it finishes: open the version → **Output** tab → download `boardmem_results_full.zip`.

## 4b. C3 run (learned memory manager) — no GPU needed
The DPT is **not retrained**: Section 6 loads the bundled checkpoints and checks their SHA-256.
1. Upload the new `boardmem_project.zip` as a **new version of your dataset** (Dataset page → **New Version**), or as a new dataset.
2. First cell: `MODE = "full"`, keep `RUN_DPT = False`, `RUN_C3 = True` (`RUN_PILOT` is off in full mode).
3. **Settings → Accelerator → None** is fine (C3 runs on the 4 CPU cores; it does not use GPU quota). A GPU session also works.
4. **Save Version → Save & Run All (Commit)**. Expected time ≈ 3–4 h (labels ≈ 2.5 h, manager training ≈ 20 min, evaluation ≈ 30 min).
5. Download `boardmem_results_full.zip`; the C3 results are in `results_boardmem_full/c3/`.

Resumable like the rest: every labelled board (`c3/data/*.pkl`), every trained manager (`c3/models/*.pt`) and every
evaluated board (`c3/eval/*.pkl`) is saved immediately and skipped on re-run (attach the stopped version's output as input).

## 5. If the session stops (timeout, disconnect, quota)
Everything is checkpointed:
* DPT training writes `results_boardmem_full/dpt/dpt_<variant>_N30_seed<k>_resume.pt` **every 1000 steps** (model, optimizer, LR schedule, step and RNG states, written atomically). Resuming reproduces an uninterrupted run exactly (unit-tested). Finished models (`dpt_<variant>_N30_seed<k>.pt`) are skipped.
* Oracle experiments save every finished board to `results_boardmem_full/pilot_dpt/shards/*.pkl`; finished boards are skipped.

To continue after a stopped **committed** run:
1. Open the notebook editor → **+ Add Input → Notebook Output Files** → select this notebook (the stopped version) → **Add**.
2. **Save & Run All (Commit)** again with the same `MODE`. Section 1 prints `restored checkpoint/shard files from previous runs: <count>` and training continues from the last checkpoint.

In an **interactive** session that is still alive, simply re-run the cells: files in `/kaggle/working` are still there.

## 6. Settings reference (first code cell)
| Setting | Default | Meaning |
|---|---|---|
| `MODE` | `"quick"` | `"quick"` pipeline check, `"full"` real experiments |
| `RUN_PILOT` | quick only | CPU oracle-gap pilot with the BayesPlanner agent |
| `RUN_DPT` | `False` | retrain the DPT + G2 checks + DPT oracle experiment (≈ 7 h GPU); `False` uses the bundled checkpoints |
| `RUN_C3` | `True` | C3 learned memory manager (CPU) |
| `DPT_VARIANTS` | stationary, nonstationary | backbone and the DPT-NS baseline |
| `DPT_SEEDS` | `[0, 1, 2]` | training seeds in full mode (quick uses `[0]`) |
| `DPT_STEPS_FULL` | 20000 | training steps per model |
| `CLEAN_RESULTS` | `False` | `True` deletes results **and checkpoints** of this mode |

## 7. Time and quota (estimates — measure with the Quick run)
* DPT training: ≈ 20–40 min per model on a T4 (data generation is CPU-bound, ≈ 0.06 s per batch). 2 variants × 1 seed ≈ 1–1.5 h; × 3 seeds ≈ 3–4 h.
* G2 checks: minutes per model.
* DPT oracle experiment (Section 5, 675 board-jobs, batched GPU evaluation): not yet measured on a GPU; the Quick run prints its time per job.
* Kaggle's free GPU quota and maximum session length change over time — check your quota on the Kaggle settings page. Checkpointing makes long runs safe to split across sessions.
