# BeliefMem

**Learned belief-guided context selection for frozen in-context RL agents under unannounced change.**

Manal M. Ghaith, Mohamed S. Amer, Ahmed B. Zaky, Egypt-Japan University of Science and Technology (E-JUST).
Manuscript in preparation.

---

## The problem

A frozen in-context RL agent, such as a Decision-Pretrained Transformer (DPT), adapts by reading past transitions from its context.

- At deployment it can keep only **B** of its **H** past transitions.
- When the environment changes **without announcement**, older transitions become stale and misleading.
- Yet discarding them can also remove evidence that is needed again if an earlier regime returns.

**Question:** which memories should the frozen agent keep?

## The method (T-L-fact)

1. A small transformer **belief network** infers the *current* environment from the noisy, partly stale history.
2. Candidate memory sets are scored by the **imagined return of the frozen agent** under that belief.
3. A **width-4 beam search** finds the best set within the budget.

The agent's weights are never changed.

## Main results

All results come from pre-registered tests on new, disjoint seeds. The statistics are a paired bootstrap (10,000 resamples) with Holm correction.

| Study | Environment | Contrast | Result |
|---|---|---|---|
| Stage 2 (main) | BoardMem (Snakes & Ladders, N = 30, H = 32, B ∈ {8, 16}) | T-L-fact − point IMAGINE | **+4.03 moves [2.78, 5.34]**; failures 4.3 % → 1.3 %; replicated on 3 DPT seeds |
| Stage 2 | BoardMem | Same search, learned vs. non-learned belief | **+2.09 [1.22, 3.00]** |
| G1 | BoardMem, unseen change types | T-L-fact − point IMAGINE | **+2.26 [0.71, 3.93]** |
| G1 | BoardMem | DPT + T-L-fact − non-stationary DPT + best rule | **+2.18 [1.27, 3.16]** |
| G3-BANDIT | DPT 5-arm bandit (H = 100, B ∈ {25, 50}) | T-L-fact − point IMAGINE | **+0.037 [0.027, 0.046]**; failures 22.3 % → 16.4 %; replicated on 3 agent seeds |
| G3-BANDIT | DPT 5-arm bandit | DPT + T-L-fact − non-stationary DPT + best rule | **+0.035 [0.026, 0.045]** |

**Negative and boundary results (also reported):**
- A fast distilled student was 310× faster but **not non-inferior** to the teacher: −2.31 moves.
- When only the dice noise changes, there is **no gain**: +0.34, n.s.
- Feasibility checks show almost no room for a better belief when evidence is deterministic (Dark Room ≤ 3.6 %, MetaOthello 0 %).
- G3-BANDIT budgets were redefined (Amendment 1) after the preparation session and before any test instance. H = 500 was dropped because the search was too costly. Details are in `01_protocols/G3_BANDIT.md`.

## Repository layout

| Folder | Content |
|---|---|
| `00_READ_ME_FIRST.md` | Detailed guide: every study, its verdict, and where each number comes from |
| `01_protocols/` | Pre-registration files, committed before each run |
| `02_results/` | Result files (`report.json`, summaries, raw per-instance rows) for every study |
| `03_notebooks/` | Executed result notebooks; `kaggle/` holds notebooks that re-run each study |
| `04_literature/` | Literature review |
| `05_proposal/` | Research proposal and project guide |
| `06_figures/` | Figures |
| `07_source_code/` | Full source code, unit tests, configs, and frozen BoardMem checkpoints |

## Quick start

Requires Python ≥ 3.11 and PyTorch.

```bash
cd 07_source_code
pip install -e third_party/smart-dice-rl
pip install -e .
pytest
```

All 112 unit tests should pass.

To reproduce a study, upload the Kaggle package as a dataset and run the matching notebook in `03_notebooks/kaggle/`:
- `MODE = "quick"` runs a pipeline check in minutes.
- `MODE = "full"` runs the original experiment.

## Reproducibility

- Every confirmatory test was pre-registered (`01_protocols/`) before it was run.
- No tuning was done on test data, and all seed ranges are disjoint (checked in code).
- Frozen checkpoints carry SHA-256 hashes (`02_results/FROZEN_SHA256.json`, `07_source_code/checkpoints/SHA256SUMS`).
