# Pre-registration — Experiment A: C5-B1 confirmatory study 2

Written and committed **before** any Study-2 board was evaluated. Its SHA-256 is stored in
`configs/c5_confirm.yaml` and verified by the notebook before the run starts.

## Status of the method
*Change-aware Bayesian IMAGINE* is a **model-based context selector**, **not a learned memory manager**.
It chooses which candidate memory set a frozen DPT keeps by evaluating the DPT's induced policy on boards sampled
from a posterior reconstructed from the observable history. Nothing is learned.

## Prior evidence (reported in full, never overwritten)
* Validation-select (40 boards, seeds 900000+): hyper-parameters tuned (file `frozen/tuning_val_select.json`).
* Validation-gate (80 boards, seeds 1000000+): passed (Bayes − point +0.96 [0.32, 1.62]).
* **Study 1 final test (100 boards, seeds 1100000+): primary NOT confirmed.**
  Bayes − best fixed rule +0.47 [−0.34, 1.32]; Bayes − point +0.07 [−0.67, 0.86]; point − rule +0.40 [0.11, 0.74].
  Per-board differences: `frozen/study1_test_board_diffs.csv`.
* Power analysis: board-level SD of (Bayes − point) ≈ 3.6 moves; Study 1 had 80 % power only for ≥ 1.1 moves.

## Design (fixed)
* Boards: 1,200 new boards, seeds **2,000,000 – 2,001,199** (second layouts seed + 50,000); disjoint from every
  earlier range (checked automatically). Quick pipeline checks use seeds 2,900,000+ (never analysed).
* Settings S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short; slip p ∈ {0, 0.1, 0.2}; budgets B ∈ {8, 16}; |H| = 32;
  board N = 30 with 3 snakes / 3 ladders; goal-reaching reward; horizon 4N.
* Frozen DPTs: stationary seeds 0 (primary), 1, 2 (secondary); checkpoints verified by SHA-256.
* Candidates per (board, setting, p, B): fifo / dedup_latest / jump_priority / removal_effect at k = B and at the
  frozen tuned k (B = 8: 8, 8, 8, 8; B = 16: 14, 12, 8, 10).
* Methods (all frozen; **no tuning on Study-2 boards**):
  1. best fixed rule = jump_priority, k = 8 (both B);
  2. point IMAGINE: newest-observation reconstruction, assumed slip 0.1, fallback δ = 2.0;
  3. Bayesian IMAGINE: slip-aware posterior (C1 BayesPlanner likelihood), slip estimated from the history,
     change-aware weights exp(−age/16), 32 posterior samples, score = posterior-mean imagined return
     (β = 0), fallback δ = 0;
  4. privileged best candidate (upper bound only; never a comparison claim).
* Unit of analysis: the board (mean of J over its 30 = 5 × 3 × 2 conditions). Failure: J ≤ −60.

## Hypotheses
**Primary (confirmatory) H1:** on DPT seed 0, mean over boards of J(Bayesian IMAGINE) − J(point IMAGINE) > 0.

Secondary (one family, Holm correction, two-sided bootstrap p-values, 10,000 resamples, seed 0 unless stated):
H2 Bayes − best fixed rule; H3 point − best fixed rule; H4 failure-rate difference (Bayes − point);
H5 difference of medians of instance-level J (Bayes − point); H6a, H6b H1 on DPT seeds 1 and 2;
H7 H1 restricted to the two short-history settings.

Exploratory (no significance claims): τ = ∞ (time-agnostic posterior); Bayesian IMAGINE with the true slip level
(privileged ablation); point IMAGINE without fallback; results per slip level / setting / B; reconstruction error and
imagination error on failed games; headroom to the privileged best candidate.

## Statistics and decision rules (H1, seed 0)
* Estimate: mean board-level difference d̄; 95 % percentile bootstrap CI (10,000 resamples, numpy seed 2026);
  paired t-test reported as a check. Smallest effect size of interest (SESOI) = **0.3 moves**.
  Power: n = 1,200, SD ≈ 3.6 → 80 % power for 0.29 moves (two-sided α = 0.05).
* Equivalence: two one-sided tests via the 90 % bootstrap CI against ±0.3.
* Decision table (applied automatically by the notebook):
  | Result | Conclusion |
  |---|---|
  | CI95 lower > 0 and d̄ ≥ 0.3 | meaningful improvement (supports a modest methodological claim if H6a/H6b and τ = ∞ ablation agree) |
  | CI95 lower > 0 and d̄ < 0.3 | statistically real but practically negligible |
  | CI90 ⊂ (−0.3, 0.3) | evidence against a meaningful improvement |
  | CI95 upper < 0 | evidence of harm |
  | otherwise | inconclusive; no claim |
* Meta-analysis (pre-specified, reported whatever it shows): fixed-effect inverse-variance combination of the
  Study-1 test and Study-2 (seed 0) board-level differences for H1. The validation gate is excluded.

## Integrity rules
Single analysis, no interim looks, no board exclusions, no hyper-parameter changes, no change of primary metric.
All raw per-instance results are exported. This is the last confirmatory run of this method. The Study-1 failure is
reported alongside every Study-2 result.
