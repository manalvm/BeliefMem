# Experiment C, step 0 — imagined-teacher feasibility test (pre-registered, committed before running)

**Question.** The proposed Imagination-Trained Memory Manager (ITMM) would learn from an *imagined* teacher: beam
search over the whole history scored by imagined returns under the change-aware posterior (observable information
only). A student cannot be expected to beat its teacher, so **if the teacher does not beat point IMAGINE on the true
return, ITMM is NO-GO** (the limit is the imagination / reconstruction, not learning). No manager is trained here.

## Design (fixed)
* Boards: 60 new boards, seeds **3,000,000 – 3,000,059** (layouts + 50,000); disjoint from all earlier studies and
  from Experiment A (2,000,000+). Settings S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short; p ∈ {0, 0.1, 0.2};
  B ∈ {8, 16}; |H| = 32; frozen DPT stationary seed 0. 60 × 15 × 2 = 1,800 evaluation instances.
* Comparators (frozen, from `frozen/tuning_val_select.json`): best fixed rule (jump_priority k = 8); point IMAGINE
  (δ = 2); Bayesian IMAGINE (τ = 16, β = 0, δ = 0); privileged best of the 8 rule candidates; privileged greedy
  oracle over the whole history (true returns; upper bound only).
* Teachers (observable information only; same 32 posterior samples as Bayesian IMAGINE, τ = 16, estimated slip):
  beam search (width 4) over all 32 memories, set sizes 1..B, keeping the best set of size ≤ B found;
  * **T-mean**: objective = posterior-mean imagined return;
  * **T-CVaR**: objective = mean of the worst 20 % of posterior samples (tail-aware);
  * exploratory **T-point**: imagined return under the point reconstruction (newest observation wins, slip 0.1).
  No parameter is tuned on these boards (width 4 and CVaR level 0.2 are fixed here).
* Unit: board (mean over its 30 conditions). Failure: J ≤ −60.

## Pre-registered decision
For T ∈ {T-mean, T-CVaR}: d_T = board-level mean of J(T) − J(point IMAGINE); two-sided paired bootstrap
(10,000 resamples, seed 2026) p-values, Holm-corrected over the two teachers.
* **GO** if at least one teacher has d_T > 0 with Holm p < 0.05 **and** a failure rate no higher than point IMAGINE.
* **NO-GO** otherwise (ITMM is not pursued as designed; report the reconstruction limit).
Reported regardless: means, medians, failure rates, set sizes, imagined − true error of each teacher's choice, results
for original vs short histories, and the headroom to the privileged upper bounds (descriptive only).
