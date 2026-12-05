# Experiment C — Stage 0 pre-registration: belief quality (committed before running)

Scope: Stage 0 only (no memory manager, no Stage 1/2). Experiment A is not touched (its frozen candidate definition is
only *read* from `frozen/tuning_val_select.json`).

## Boards (disjoint from every earlier range, incl. Experiment A 2,000,000+ and the teacher test 3,000,000+)
* train: layout seeds 4,000,000 – 4,019,999 (second layouts + 50,000); 60,000 training histories.
* validation: 4,100,000 – 4,100,099 (100 boards). Tuning subset = boards 4,100,000 – 4,100,039 (40 boards × 15 combos).
* test (untouched until the single final evaluation): 4,200,000 – 4,200,099 (100 boards × 15 combos = 1,500 instances).
Settings S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short; slip p ∈ {0, 0.1, 0.2}; |H| = 32; N = 30; 3 snakes + 3 ladders.

## Belief methods
* **P** point reconstruction (newest observation wins) — what point IMAGINE uses.
* **R** legacy factorized BayesPlanner posterior, τ = 16, estimated slip — what Bayesian IMAGINE uses.
* **B-fact / B-valid**: Bayes with one shared change-robust likelihood
  L_i = (1 − ρ_i) Σ_δ w_δ 1[s′_i = succ_b(s_i, a_i + δ)] + ρ_i / N, ρ_i = 1 − exp(−age_i / τ),
  slip weights from the history-estimated slip; prior = independent per-square (q = 6/28 jump, uniform destination)
  for B-fact, uniform over valid layouts (exactly 3 ladders up, 3 snakes down, 12 distinct endpoints in 2..29) for
  B-valid. Sampled by Metropolis–Hastings (evidence-mixture proposals; 600 burn-in + 200 samples, thinning 5).
  τ ∈ {8, 16, 32, ∞} chosen **per prior** on the validation tuning subset by per-square NLL.
* **L-fact / L-valid**: neural marginals q_φ; L-fact samples squares independently; L-valid runs the same MH sampler
  with target ∏ₓ q_φ(bₓ) restricted to valid layouts. Network variants *pure* and *residual* (adds R's log-marginals);
  fixed hyper-parameters: d = 64, heads 4, 2 encoder + 2 decoder layers, AdamW lr 1e-3, weight decay 1e-4, batch 256,
  8,000 steps, checkpoints every 1,000 steps. Variant + checkpoint chosen by validation per-square NLL (analytic).
  Which learned cell (fact / valid) is the primary learned method **L\*** is chosen on the validation tuning subset by
  sample-based NLL.
* **O** true board (upper bound).
Imagination uses the **same history-estimated slip** for every method (isolates the board belief).

## Metrics (all methods identical)
* Belief accuracy: per-square NLL of the true current destination from 200 samples, additive smoothing α = 0.5 over the
  28 classes; MAP error count on all squares and on observed squares (intended squares present in the history).
* Calibration: expected calibration error of the per-square top-1 probability (10 equal-width bins); Brier score of
  "x is a jump source".
* **Candidate-ranking regret (primary)**: candidates = 4 rules at k = B and at the frozen tuned k (Experiment A
  definition); B ∈ {8, 16}; each belief ranks candidates by imagined mean return over 32 of its samples (exact DPT
  policy evaluation per sample); regret = max true J − true J of the belief's top candidate. Also top-1 accuracy and
  Spearman correlation of imagined vs true candidate returns.
* Compute cost: wall-clock seconds per instance for inference + sampling.

## Pre-registered decision (single evaluation on the untouched test boards)
Board-level mean regret (mean over the board's 30 conditions); paired bootstrap (10,000, seed 2026), Holm over the two
primary contrasts **L\* vs B-valid** and **L\* vs B-fact**.
* **GO (to propose Stage 1)** iff L\* has lower regret than both (positive improvement, Holm p < 0.05 for both)
  **and** lower per-square NLL than both (point estimates).
* Otherwise **NO-GO** for the learned belief (report whether B-valid, i.e. layout constraints without learning, explains
  any improvement over R / P).
Secondary (descriptive): 2 × 2 factorial effects (layout constraint, learning, interaction) on regret / NLL / ECE;
results by original vs short histories and by slip; validation results; costs.
