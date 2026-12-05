# Experiment C — Stage 2 (CONFIRMATORY) — pre-registered, committed before running

**History, stated plainly.** Stage 0 did not meet its pre-registered GO rule. Stage 1 was run as an exploratory
follow-up at the student's request (60 boards, seeds 4,300,000–4,300,059, DPT seed 0) and met its exploratory rule:
T-L-fact − point IMAGINE = +2.79 [1.63, 4.04], failures 0.8 % vs 3.1 %; T-L-fact − T-legacy = +2.29 [0.97, 3.75].
Because that rule was chosen after a NO-GO and evaluated once, Stage 1 is hypothesis-generating only. Stage 2 tests
the same method, unchanged, on new boards. Experiment A is untouched. Nothing below was tuned on Stage-2 boards.

**What is tested — and what is not claimed.** The method is *learned-belief imagined search* (T-L-fact): a frozen
learned belief network gives per-square destination marginals; 32 boards are sampled independently from them;
a width-4 beam search over the whole history picks the memory set (size ≤ B) with the highest mean imagined return of
the frozen DPT under those boards (history-estimated slip). The belief is learned; the selection is search, not a
learned policy. Stage 2 does **not** test a fast learned/distilled manager; that would be a later stage with its own
approved design. Bayesian IMAGINE is a comparator and is not described as a learned manager.

## Frozen inputs (no retraining, no tuning)
* Belief network `checkpoints/c_belief_net_pure.pt`, SHA-256 07ec22a48822e73a7b935b205de96b31328d989ce9a3f204ab82ad3495487058
  (Stage-0 pure variant, chosen on validation). Primary belief L-fact. T-L-valid is dropped (Stage 1 answered it).
* Comparators from `frozen/tuning_val_select.json` via `c5confirm.job` / `select` (read only): point IMAGINE (δ = 2),
  best fixed rule (jump_priority k = 8), Bayesian IMAGINE (τ = 16, β = 0, δ = 0).
* T-legacy: the same search with the legacy τ = 16 factorized posterior (mechanism control).
* Belief-sample random streams identical in form to Stage 1. Code: `scripts/c_belief_stage2.py` (this commit);
  a smoke run on Stage-1 board 0 reproduced the Stage-1 values exactly.

## Design
* 100 new boards, seeds **4,400,000 – 4,400,099** (layouts + 50,000), disjoint from every earlier range (checked in code).
* 5 settings (S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short) × p ∈ {0, 0.1, 0.2} × B ∈ {8, 16} = 30 conditions/board.
* DPT seeds 0, 1, 2 (histories and beliefs do not depend on the DPT seed; the policies do). DPT seed 0 runs first.
* Unit of analysis: board (mean over its 30 conditions). Failure: J ≤ −60. True returns are computed only after every
  choice is fixed. Privileged greedy oracle reported as an upper bound only.
* Bootstrap: `c5confirm.boot` (10,000 board resamples, seed 2026, two-sided p with +1 correction).

**Sample size.** Stage-1 SD of the per-board difference was 4.85. Allowing for winner's-curse shrinkage to d = 1.5,
100 boards give ≈ 0.87 power at two-sided α = 0.05 (≈ 0.98 at d = 2.0). Expected compute ≈ 3 h for DPT seed 0,
≈ 9–10 h for all three seeds on 4 CPUs.

## Hypotheses and decision rule (DPT seed 0, fixed now)
* **H1 (primary).** J(T-L-fact) − J(point IMAGINE) > 0: board-bootstrap 95 % CI lower bound > 0 and p < 0.05,
  **and** failure non-inferiority: the 95 % CI upper bound of the board-level failure-rate difference
  (T-L-fact − point) ≤ +0.01. Both hold → **CONFIRMED**; otherwise **NOT CONFIRMED**.
* **Secondary family (fixed-sequence gatekeeping: tested only if H1 is confirmed; Holm over the three):**
  H2 T-L-fact − T-legacy > 0 (the gain is attributable to the learned belief, since the search is identical);
  H3 T-L-fact − best fixed rule > 0; H4 T-L-fact − Bayesian IMAGINE > 0. Supported iff Holm-adjusted p < 0.05 and d > 0.
* **Replication (secondary):** H1's contrast on DPT seeds 1 and 2, Holm over the two.
* **Descriptive, reported regardless:** pooled over seeds; original vs short histories; B = 8 vs 16; per-p;
  medians and share of boards improved (Stage 1 suggested the mean gain is mostly from avoiding bad boards);
  failure rates; imagined − true error; set sizes; gap closure toward the oracle; wall-clock seconds per instance
  for T-L-fact, T-legacy and the comparators.
* A negative or incomplete result is reported as such. If DPT seed 0 does not finish, the verdict is INCOMPLETE.
