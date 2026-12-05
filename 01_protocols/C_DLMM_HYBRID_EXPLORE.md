# Experiment C Stage 3b — Student + Verify (EXPLORATORY) — committed before running

**Status.** Exploratory follow-up to the pre-registered Stage 3 test (verdict NOT CONFIRMED: student − teacher −2.31
[−3.43, −1.32]; 310× faster). It cannot change the Stage-3 verdict. Experiments A and C Stages 0–3 are untouched.

**Question.** The student ranks memories reasonably but its final choice is weak (Jaccard 0.19 with the teacher). Does a
small imagined *verification* of the student's own candidates recover most of the teacher's return at a large speed-up?

**Frozen inputs.** The Stage-3 final student exactly as selected on Kaggle (transformer, τ = 1, DAgger round 2, ensemble of
3 seeds; SHA-256 7e226ec3…, df06ae6f…, 320a4ab9…), the frozen belief network and DPT seed 0. No training, no tuning.

**Methods (per instance, both budgets):**
* student (as in Stage 3: stop decoding, κ = 20);
* **hybrid-8** (primary): the student's greedy sequence (κ = 20) is decoded to 16 memories; every prefix of size ≤ B plus
  the student's own set are scored by the mean imagined return of the frozen DPT on the **first 8** belief samples of the
  teacher (history-estimated slip); keep the best;
* hybrid-32 (secondary): same with all 32 samples;
* references: teacher T-L-fact, T-L-fact-lite (8 samples, beam width 1), point IMAGINE, Bayesian IMAGINE, best fixed
  rule — computed with the same code as Stage 3.

**Boards.** 50 new boards, seeds 5,400,000 – 5,400,049 (layouts + 50,000), disjoint from every earlier range (checked in
code); 5 settings × 3 slips × B ∈ {8, 16}; DPT seed 0. Unit: board.

**Exploratory rule (fixed now).** hybrid-8 is **promising** (worth a pre-registered confirmatory run) iff
(a) J(hybrid-8) − J(point IMAGINE) has 95 % CI lower bound > 0, (b) J(hybrid-8) − J(teacher) has 95 % CI lower
bound > −1.0 move, and (c) median decision time is ≥ 20× faster than the teacher. Otherwise not promising.
Reported regardless: hybrid vs student, hybrid vs lite, failure rates, medians, times.
