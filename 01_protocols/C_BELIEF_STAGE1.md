# Experiment C — Stage 1 (EXPLORATORY; run despite the Stage-0 NO-GO) — committed before running

**Status.** Stage 0 did not meet its pre-registered GO rule (L-fact vs B-valid regret reduction +0.48 [−0.07, 1.07],
Holm p = 0.095; vs B-fact +0.80 [0.08, 1.52], Holm p = 0.056), although the learned belief was clearly more accurate.
At the student's request Stage 1 is run as an **exploratory** follow-up and must be reported as such: it cannot turn
Stage 0 into a pass. Experiment A is untouched.

**Question.** With the learned belief, does imagined search over the whole history beat point IMAGINE on the TRUE
return, where the same search with the legacy belief did not (`C_TEACHER_TEST.md`: +0.25 [−1.38, 1.82])?

## Frozen inputs
* Belief network: `checkpoints/c_belief_net_pure.pt` (Stage-0 pure variant, step 6000, val NLL 0.8216;
  SHA-256 07ec22a48822e73a7b935b205de96b31328d989ce9a3f204ab82ad3495487058). Primary learned belief = L-fact
  (Stage-0 L*); secondary = L-valid. No retraining, no tuning.
* Comparators from `frozen/tuning_val_select.json` (read only): best fixed rule, point IMAGINE (δ = 2), Bayesian
  IMAGINE (τ = 16, β = 0, δ = 0).

## Design
* 60 new boards, seeds **4,300,000 – 4,300,059** (layouts + 50,000), disjoint from all earlier ranges (incl. Stage-0
  train / val / test 4,0xx,xxx – 4,2xx,xxx). 5 settings × p ∈ {0, 0.1, 0.2} × B ∈ {8, 16} = 1,800 instances. DPT seed 0.
* Teachers (observable information only; 32 belief samples; imagined kernels use the history-estimated slip; beam
  width 4; sets of size 1..B, best of size ≤ B): **T-L-fact** (primary), T-L-valid (secondary), T-legacy (the
  legacy τ = 16 factorized posterior, i.e. the earlier teacher; reference for gap closure).
* Also reported: privileged greedy oracle (true returns; upper bound only).
* Unit: board (mean over 30 conditions). Failure: J ≤ −60.

## Exploratory decision rule (fixed now)
**Promising (worth a properly pre-registered Stage 2)** iff J(T-L-fact) − J(point IMAGINE) > 0 with board-bootstrap
95 % CI lower bound > 0 **and** a failure rate ≤ point IMAGINE's. Otherwise **not promising**.
Reported regardless: T-L-fact − T-legacy, gap closure = [J(T-L-fact) − J(T-legacy)] / [J(oracle) − J(T-legacy)],
T-L-valid results, original vs short histories, medians, failure rates, imagined − true error, set sizes.
