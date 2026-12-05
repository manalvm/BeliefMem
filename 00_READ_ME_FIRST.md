# BeliefMem paper — handoff for the writer (scope: all studies, including the second environment G3-BANDIT)

Prepared 2026-11-30 from the project repository; **updated 2026-12-05** with the second environment (G3: notebooks 16–19,
protocols, results) and the full source code (`07_source_code/`, repository commit 78b0a90a). **Every number below is copied from a report file in `02_results/`;
the path is given next to it. If a number in the paper does not match its source file, the source file wins.**
Do not round differently from the source in tables; text may round to 2 decimals.

---------------------------------------------------------------------------------------------------------------------
## 0. Rules the paper must follow (agreed with the project owner — non-negotiable)
1. **No invented content.** No result, reference, number or novelty claim that is not in this package.
2. **Every pre-registered test is reported with its verdict, including the negative ones** (Teacher test NO-GO,
   Stage-0 NO-GO, Stage-3 NOT CONFIRMED, G-SLIPSHIFT NOT SUPPORTED, Experiment-A Study 1 not confirmed), and every study that
   was pre-registered but stopped (G2 scale, cost study, G3 Dark Room).
   Nothing is hidden, overwritten or reinterpreted.
3. **Label exploratory work as exploratory** (Stage 1, the hybrid student, all "descriptive" rows).
4. **Bayesian IMAGINE (Experiment A) is a model-based context selector, not a learned memory manager.** Nothing is
   learned in it. The learned component of the paper is the **belief network** used by T-L-fact (Stage 2), and the
   Stage-3 student (negative result).
5. No tuning was done on test boards; every test board range is new and disjoint (checked in code). Say so.
6. References: only those in `04_literature/LITERATURE_REVIEW.md`, and only at the verification level stated there
   (metadata verified; **none read in full yet** — see §6).

---------------------------------------------------------------------------------------------------------------------
## 1. One-paragraph story
A frozen in-context RL agent (a Decision-Pretrained Transformer, DPT, pretrained on stationary boards) plays a
controlled-dice Snakes-and-Ladders game (N = 30 squares, 3 snakes + 3 ladders, dice slips with probability p) whose
layout can change **without announcement** in the middle of its history. It may keep only B = 8 or 16 of its 32 past
transitions as context. Old transitions from the previous layout are now misleading (stale). We ask how to choose the
memories. BoardMem makes the true return of every memory set exactly computable (exact policy evaluation), so oracle
gaps and stale-memory losses can be measured. Model-based selection by imagined rollouts of the same frozen agent
helps (Experiment A); scoring candidates under a **learned belief** over the current board (T-L-fact) helps much more
(Stage 2, confirmed and replicated on 3 DPT seeds), and the gain carries over to change types never seen in training
and beats an agent trained on changing boards (G1). Distilling the slow teacher into a fast direct student did **not**
meet its pre-registered criteria (Stage 3). When only the dice dynamics change but the layout does not, T-L-fact gives
no measurable advantage (G-SLIPSHIFT, limitation). In a **second environment** — the DPT multi-armed bandit (5 arms,
Gaussian reward noise) with unannounced changes of the arm means — the same recipe (new DPT agents, a new learned
belief over the current arm means, the same search) again beats point IMAGINE and the non-stationary agent
(G3-BANDIT, pre-registered, replicated). Feasibility checks show why: a better belief can only help when the
evidence about the change is noisy; in deterministic environments (Dark Room, MetaOthello) there is almost no room.

---------------------------------------------------------------------------------------------------------------------
## 2. Studies in chronological order (what to report and where it lives)

| # | Study | Status | Protocol (01_protocols/) | Results (02_results/) | Notebook (03_notebooks/) |
|---|---|---|---|---|---|
| 1 | DPT training + ICL gate (G2 check) | done | README / proposal | `g2/` | `kaggle/01_*` |
| 2 | C1/C2 oracle gap + stale-memory decomposition | done | `PREREGISTRATION.md` (prior evidence), proposal | `c1_bayes/`, `c1_dpt/` | `kaggle/02_*` |
| 3 | Experiment A — Bayesian IMAGINE (Study 1 + confirmatory Study 2) | **Study 1 NOT confirmed; Study 2 CONFIRMED** | `PREREGISTRATION.md`, `EXPERIMENT_A.md` | `experiment_A/` | `kaggle/03_*` |
| 4 | Teacher feasibility test (T-mean, T-CVaR) | **NO-GO** | `C_TEACHER_TEST.md` | `c_teacher_test/` | `kaggle/04_*` |
| 5 | Stage 0 — learned belief quality | **NO-GO** on primary | `C_BELIEF_DESIGN.md`, `C_BELIEF_STAGE0.md` | `c_belief_stage0/` | `kaggle/05_*` |
| 6 | Stage 1 — T-L-fact (exploratory, run despite Stage-0 NO-GO) | "promising" (exploratory) | `C_BELIEF_STAGE1.md` | `c_belief_stage1/` | `kaggle/06_*` |
| 7 | **Stage 2 — T-L-fact confirmatory** | **CONFIRMED** (+ replication) | `C_BELIEF_STAGE2.md` | `c_belief_stage2/` | `kaggle/07_*`, `c_belief_stage2_results.ipynb` |
| 8 | Stage 3 — direct learned memory manager (student, DAgger) | **NOT CONFIRMED** | `C_DLMM_STAGE3_DESIGN.md`, `C_DLMM_STAGE3.md` | `c_dlmm_stage3/` | `kaggle/08_*` |
| 8b | Hybrid student + verify (exploratory) | "not promising" | `C_DLMM_HYBRID_EXPLORE.md` | `c_dlmm_hybrid_explore/` | — |
| 9 | **G1 — generalization + DPT-NS baseline** | **H1 and H2 SUPPORTED** | `G1_GENERALIZATION.md` | `g1_generalization/` | `G1_Generalization_Results_executed.*` |
| 10 | G-SLIPSHIFT — dice dynamics change | **NOT SUPPORTED** (must be reported as limitation, §5) | `G_SLIPSHIFT.md` | `g_slipshift/` | `G_SLIPSHIFT_Results_executed.*` |
| 11 | G3 feasibility checks ("room" for a better belief; generator statistics only) | bandit **GO** (15.0 % at H = 100); Dark Room ≤ 3.6 %, MetaOthello 0 % | `G3_BANDIT.md` (table), `G3_METAOTHELLO_PLAN.md` | `g3_bandit_room/` | `kaggle/16_*`, `kaggle/17_*` |
| 12 | G3 Dark Room (second environment, first choice) | **pre-registered, halted before any test** (no room); no results exist; files not included | — | — | — |
| 13 | **G3-BANDIT — second environment** (session 1: agents, gate, belief, validation-select; session 2: test) | **H1 and H2 SUPPORTED** at H = 100 and H = 32; replication supported | `G3_BANDIT.md` (Parts 1–2 + **Amendment 1**), `G3_BANDIT_PLAN.md` | `g3_bandit/` | `kaggle/18_*`, `kaggle/19_*` |

### Where every number in the paper lives (`02_results/`)
| Results in the paper | Folder |
|---|---|
| G2 ICL checks | `g2/` |
| C1/C2 oracle gap, stale-memory decomposition | `c1_dpt/`, `c1_bayes/` |
| C3 direct managers (κ, Δκ, label-noise Spearman) | `c3_direct_manager/` (Kaggle full run, `RUN_INFO.json`) |
| C4 structural pilot, C5 imitation / STOP / DAgger rounds / linear selector | `c4_c5_direct_manager_pilots/` |
| Experiment A Study 1 (100 boards, +0.07) | `experiment_A_study1/` (`test_report.json`; validation-select in `gate_*`) |
| Experiment A Study 2 (1,200 boards) | `experiment_A/` |
| Teacher test, Stage 0, Stage 1 | `c_teacher_test/`, `c_belief_stage0/`, `c_belief_stage1/` |
| Stage 2 (main) incl. per-board / instance medians | `c_belief_stage2/` (`rows.csv.gz` = every instance) |
| Stage 3 student + exploratory failure diagnostic (82 %, AUC 0.83) | `c_dlmm_stage3/` (`test_rows.csv.gz`), `c_dlmm_stage3_diagnostic/` |
| Stage 3b hybrid | `c_dlmm_hybrid_explore/` |
| G1, G-SLIPSHIFT | `g1_generalization/`, `g_slipshift/` (both with `rows.csv.gz`) |
| G3 feasibility: bandit (Kaggle full, 4,000 per setting and H) | `g3_bandit_room/` |
| G3 feasibility: Dark Room (local, 2,000 per setting and H; script included) | `g3_darkroom_room/` |
| G3 feasibility: MetaOthello (quick check, 100 per setting; official-engine cross-check not run) | `g3_metaothello_room/` |
| G3-BANDIT session 1 + test | `g3_bandit/` (`rows_H100.csv.gz`, `rows_H32.csv.gz` = every instance) |

Note on the feasibility metric: for the bandit, "room" = % where the ideal belief picks the true best arm and the point
belief does not, **minus the reverse** (net). For Dark Room it is % of instances where the current goal was seen in the
history but the point belief does not identify it (an upper bound on what any belief can add). For MetaOthello it is the
% of instances where the current rule is identifiable but the point belief is wrong. State the definitions in the paper.

Out of scope (not finished, **do not report numbers**): G2 scale (H = 64, N = 50), the cost study and the G3 Dark Room
test. They were pre-registered and stopped before completion; their protocol and code files are **not included** in
this package. The paper must still state that they were pre-registered and stopped (no results are reported).

---------------------------------------------------------------------------------------------------------------------
## 3. Key numbers (difference in mean return J per board; higher is better; J ≈ −(moves to goal); 95 % paired
board-bootstrap CI, 10,000 resamples; failure = J ≤ −60)

### Experiment A (`02_results/experiment_A/report.json`) — 1,200 boards, DPT seed 0
* Study 1 (100 boards, earlier): Bayes − point +0.07 [−0.67, 0.86] → **not confirmed** (from `PREREGISTRATION.md`).
* Study 2 H1 Bayesian IMAGINE − point IMAGINE: **+0.43 [0.20, 0.67]**, p = 0.0002 → confirmed.
* H2 Bayes − best fixed rule +0.69 [0.44, 0.93]; H3 point − rule +0.25 [0.18, 0.34]; H4 failure-rate diff −0.0038
  [−0.0058, −0.0018]; **H5 median difference −0.54 [−0.56, −0.44]** (Bayes is *worse* at the median: report this);
  H6a/H6b replication seeds 1, 2: +0.68 [0.44, 0.92], +0.53 [0.30, 0.76]; H7 short histories +0.43 [0.02, 0.83]
  (Holm p = 0.044). All Holm-corrected.

### Teacher test (`c_teacher_test/report.json`) — **NO-GO**
* T-mean − point +0.25 [−1.38, 1.82]; T-CVaR − point −0.05 [−1.70, 1.62].

### Stage 0 (`c_belief_stage0/report.json`) — **NO-GO**
* L-fact vs B-valid regret reduction +0.48 [−0.07, 1.07], Holm p = 0.095 (primary not met);
  L-fact vs B-fact +0.80 [0.08, 1.52], Holm p = 0.056. NLL: L* 0.861 vs B-valid 1.035, B-fact 1.046.

### Stage 1 (`c_belief_stage1/report.json`) — exploratory, run despite NO-GO
* T-L-fact − point +2.79 [1.63, 4.04]; failures 0.8 % vs 3.1 %. **Exploratory: no significance claim.**

### Stage 2 — main confirmatory result (`c_belief_stage2/report.json`) — 100 new boards
* **H1 T-L-fact − point IMAGINE: +4.03 [2.78, 5.34], p = 0.0002**; failures 1.27 % vs 4.33 %
  (difference −0.031 [−0.042, −0.020]).
* Secondary (gatekeeping, Holm): **H2 T-L-fact − T-legacy +2.09 [1.22, 3.00]** (same search, only the belief differs
  → the gain is attributable to the learned belief); H3 − best fixed rule +4.24 [2.92, 5.65];
  H4 − Bayesian IMAGINE +3.05 [2.07, 4.11]. All Holm p ≤ 0.0006.
* Replication: DPT seed 1 +3.90 [2.57, 5.32]; seed 2 +4.04 [2.67, 5.51].

### Stage 3 — direct student (`c_dlmm_stage3/report.json`) — **NOT CONFIRMED**
* Selected config: transformer, τ = 1, DAgger 2 rounds, stop mode, κ = 20 (selected on validation only).
* Seed 0: P1 student − point +1.60 [0.21, 3.02] (met); **P2 student − teacher −2.31 [−3.43, −1.32] (non-inferiority
  margin −1.0 not met)**; **P3 failure student − teacher +0.016 [0.007, 0.025] (> +0.01, not met)**;
  P4 speed-up 310× (met; median teacher 32.2 s vs student 0.10 s per decision, lite 6.1 s).
* Seeds 1–2 in `per_dpt_seed` (descriptive).
* Hybrid student + verify (exploratory, `c_dlmm_hybrid_explore/report.json`): hybrid-8 − point +2.89 [0.86, 5.01];
  hybrid-8 − teacher −0.16 [−1.32, 0.98]; 68× faster than the teacher; pre-set "promising" criterion **not met**.

### G1 — generalization (`g1_generalization/report.json`) — 100 new boards, 8 settings × 3 slips × 2 budgets
* **H1 (3 new change types pooled) T-L-fact − point IMAGINE: +2.26 [0.71, 3.93], Holm p = 0.004 → SUPPORTED.**
* **H2 (all 8 settings) DPT + T-L-fact − DPT-NS + best fixed rule: +2.18 [1.27, 3.16], Holm p = 0.0004 → SUPPORTED.**
* Descriptive per new type: G-LOCAL +0.53 [−1.31, 2.51] (no gain for a single relocated jump); G-ABC +3.25
  [−0.08, 6.52]; G-RANDTIME +2.99 [0.74, 5.71].
* Per original setting: S1 (no change) −0.91 [−2.33, 0.19]; S1-NS +3.36; S1-REC +1.13 [−0.07, 2.59];
  S1-NS-short +6.05; S1-REC-short +2.89. Replication on original settings +2.51 [1.38, 3.71].
* Student on new types − point +0.30 [−1.23, 1.90] (no gain). DPT-NS + T-L-fact − DPT-NS + rule +2.12 [1.09, 3.25]
  (the method also helps an agent trained on change). DPT + T-L-fact − DPT-NS + T-L-fact +0.06 [−0.49, 0.60].
  DPT + T-L-fact − DPT-NS full history (over budget) +1.97 [1.12, 2.87].
* Distribution note (must be stated): on the new change types the **median** return is slightly worse with T-L-fact (−4.00 vs −3.56 for point IMAGINE; on the original settings −3.35 vs −3.32);
  the mean gain comes from **fewer catastrophic failures** (new types 2.3 % vs 3.9 %; original 0.8 % vs 2.8 %). See `g1_generalization/summary.csv`.

### G-SLIPSHIFT (`g_slipshift/report.json`) — 100 new boards — **NOT SUPPORTED**
* H1 T-L-fact − point +0.34 [−0.84, 1.55], Holm p = 0.58. H2 vs DPT-NS + rule +0.84 [−0.18, 1.92], Holm p = 0.22.
* Slip change only (same layout) −0.12 [−0.81, 0.70]; slip + layout change +0.80 [−1.50, 3.12].
* Slip estimate lags after the change (`slip_estimates.csv`): true 0 after 0.2 → estimate ≈ 0.10.

### G3 feasibility checks (`g3_bandit_room/report.json`; bandit: 4,000 instances per setting and H, Kaggle full run)
* Net room of the ideal belief vs the point belief (bandit): H = 32 **7.9 % [7.3, 8.6]**, H = 100 **15.0 % [14.2, 15.7]**,
  H = 500 **22.0 % [21.2, 22.7]**; vs Bayes τ = 16: 5.2 / 11.2 / 18.9 %; regret point → ideal 0.174 → 0.126,
  0.171 → 0.097, 0.162 → 0.077.
* Dark Room 0.5 % (H = 32), 3.6 % (H = 100); MetaOthello 0.0 % (local / quick checks, smaller samples — say so).

### G3-BANDIT (`g3_bandit/report.json`, `summary_H100.csv`, `summary_H32.csv`) — 300 new instances per H
* Setting: 5 arms, means U[0, 1], reward noise N(0, 0.3²), DPT roll-in; unannounced re-draw of the arm means (the five
  BoardMem settings, BoardMem's phase definitions); J = true current mean of the chosen arm; failure = regret ≥ 0.25.
* Session 1 (notebook 18): all **8/8 agents pass the ICL gate**; learned belief chosen by validation MSE
  (H = 100 residual 0.0439, H = 32 pure 0.0524, H = 500 pure 0.0360). Outputs committed before the test.
* **Amendment 1 (must be disclosed):** after session 1 and **before any test instance**, budgets were redefined as a
  quarter and a half of the history (H = 100: B ∈ {25, 50}; H = 32: B ∈ {8, 16}); validation-select was re-run at
  H = 100 on the same validation seeds (`frozen_params_a1.json`); H = 500 was dropped (search infeasible at B = 125/250).
* **H = 100 (primary): H1 T-L-fact − point IMAGINE +0.0367 [0.0272, 0.0463]; H2 DPT + T-L-fact − DPT-NS + best fixed
  rule +0.0353 [0.0259, 0.0451]; both Holm p = 0.0004 → SUPPORTED.**
* Secondary: − best fixed rule +0.0426; − Bayesian IMAGINE +0.0392; failures 22.3 % → 16.4 % (−0.059 [−0.078, −0.041]).
* Replication: agent seed 1 +0.0312 [0.0217, 0.0408]; seed 2 +0.0384 [0.0294, 0.0476].
* **H = 32 (reference): H1 +0.0218 [0.0125, 0.0311]; H2 +0.0182 [0.0086, 0.0275]; Holm p = 0.0004 → SUPPORTED.**
* Descriptive (H = 100): T-L-fact − T-legacy (same search, belief swapped) +0.0335; gain only with a change
  (S1 +0.008 n.s., S1-NS +0.002 n.s., S1-REC +0.030, S1-NS-short +0.046, S1-REC-short +0.097) and only when the current
  best arm was sampled in the current phase (+0.048 vs +0.008 n.s.). Mean J: point 0.686, T-L-fact 0.723, privileged
  greedy reference 0.824 (≈ 27 % of the gap closed). Belief mean absolute error: learned 0.156, Bayes 0.193, point 0.273.
  T-legacy is **not** optimistic here (imagined − true −0.017), unlike BoardMem: the bandit gain reflects belief accuracy.

---------------------------------------------------------------------------------------------------------------------
## 4. Claims we CAN make (word them as written; "to our knowledge" where novelty is involved)
1. An exact-evaluation benchmark (BoardMem) for context selection of frozen ICRL agents under hidden change.
2. Choosing memories with imagined rollouts of the frozen agent under a **learned** belief over the current
   environment (T-L-fact) beats point-estimate, Bayesian and fixed-rule selection (Stage 2, pre-registered,
   replicated on 3 DPT seeds), and the gain is due to the learned belief (H2 vs T-legacy).
3. It generalizes to unseen change types (pooled) and beats an agent trained on changing boards that uses a fixed
   rule (G1).
4. A pre-registered **negative** result: direct distillation to a fast student keeps part of the gain but is not
   non-inferior to the teacher (Stage 3).
5. The recipe (new agents and a new learned belief, the same search) transfers to a second, independently specified
   environment with noisy evidence (G3-BANDIT, pre-registered, replicated); feasibility checks are **consistent with**
   the view that a learned belief helps when evidence about the change is noisy. Call this a replication in a second
   environment, not generalization of the trained models.

## 5. Limitations that MUST be in the paper
* The teacher is slow (≈ 30 s per decision on one CPU core in Stage 3); the fast student failed non-inferiority.
* Gains come from avoiding catastrophic failures; median return is not better (G1) and Bayesian IMAGINE's median is
  worse (Experiment A H5).
* No gain when nothing changes (S1), for a single relocated jump (G-LOCAL), or when only the dice dynamics change
  (G-SLIPSHIFT, pre-registered, NOT SUPPORTED — the belief assumes a stationary slip).
* Two small synthetic domains (BoardMem N = 30; a 5-arm bandit). Scale studies (G2) were stopped. In the bandit the
  gain is modest (≈ 27 % of the gap to the privileged reference), H = 500 was dropped, and budgets were changed by
  Amendment 1 before the test (disclose). The pre-registered Dark Room study was halted after its feasibility check;
  deterministic environments leave almost no room for a better belief.
* Stage 0 primary was NO-GO; Stage 1 was run anyway and is exploratory; Stage 2 was then pre-registered and confirmed
  on new boards. This sequence must be described honestly.

## 6. Claims to AVOID
"first to select context for ICRL", "first learned memory manager", "first to study stale context", "the student
matches the teacher", "Bayesian IMAGINE is learned", any claim about scale, or about environments other than BoardMem and the DPT bandit.
The closest prior work is **Li, Zhang, Chandra 2026 (arXiv:2609.33166)** — learned downstream-aware context selection
for LLM agents; it must be cited and contrasted. The ICRL non-stationarity survey (arXiv:2607.11906) motivates the
problem. **Before submission, read the four ★ papers in `LITERATURE_REVIEW.md` in full** (only metadata was verified),
and verify the authors of entries #8 and #18 or drop them.

---------------------------------------------------------------------------------------------------------------------
## 7. Suggested paper outline → source
1. Introduction — §1 story; motivation #4 survey.
2. Related work — `04_literature/LITERATURE_REVIEW.md` §1–5.
3. Problem + BoardMem benchmark — `05_proposal/`, `01_protocols/PREREGISTRATION.md` (design), C1/C2 results.
4. Methods — rules, point / Bayesian IMAGINE (`PREREGISTRATION.md` Design), belief network + T-L-fact
   (`C_BELIEF_DESIGN.md`, `C_BELIEF_STAGE2.md`), student (`C_DLMM_STAGE3.md`).
5. Experimental protocol — pre-registration, disjoint seeds, board-level bootstrap, Holm, failure threshold.
6. Results — A → Stage 2 (main) → G1 → Stage 3 (negative) → G-SLIPSHIFT (limitation) → G3 (feasibility checks,
   G3-BANDIT second environment).
7. Limitations (§5) and future work (scale, cost, second environment, faster students).
8. Appendix — Teacher test, Stage 0, Stage 1, hybrid, all per-setting tables, reproducibility.

## 8. Reproducibility statement (facts)
Code, frozen checkpoints with SHA-256 hashes (`02_results/FROZEN_SHA256.json`), pre-registration files committed before
each run, and Kaggle notebooks 01–10 and 16–19 that re-run each study (quick mode) or the full experiment (full mode).
The source code is in `07_source_code/` (package `src/boardmem`, `scripts/`, `tests/`, `configs/`, and the unmodified
dependency `third_party/smart-dice-rl`, the BoardMem frozen checkpoints (6 DPTs + belief networks, `checkpoints/`, SHA-256 in
`checkpoints/SHA256SUMS`), `frozen/`, and every protocol file; install with
`pip install -e 07_source_code/third_party/smart-dice-rl -e 07_source_code`, then `pytest` (112 tests pass).
The G3-BANDIT agents are not included here (size); the full Kaggle package with all frozen models
(`boardmem_repro.zip`, 60.5 MB, commit 5b5558ff) can be shared separately; SHA-256 of the G3-BANDIT agents, beliefs and
frozen parameters: `02_results/g3_bandit/SHA256_models_and_params.txt`.

## 9. Open items the writer must get from the project owner (not decided here)
Author list and affiliations; target venue and page limit; whether/where code is released (the git history is local
and its authorship metadata must be checked before any public push); acknowledgements/funding.
