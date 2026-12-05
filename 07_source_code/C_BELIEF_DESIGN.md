# Experiment C — Learned Belief Model (candidate direction; NOT the final architecture)

Status: approved as a *candidate direction*. Only **Stage 0** (belief quality) is pre-registered and implemented
(`C_BELIEF_STAGE0.md`). Stages 1–2 require a separate review after Stage 0. Experiment A is untouched and independent.

## 1. Motivation (established by the pre-registered teacher test, `C_TEACHER_TEST.md`)
The same beam search over the same memories reaches J = −6.83 when scored on the board *imagined* from the history and
−2.72 when scored on the *true* board: ≈ 4.1 moves are lost to a wrong **belief about the current board**. Failures are
≈ 90 % at slip 0 and ≈ 70 % in short histories; on failed games the imagined return was ≈ 112 moves too optimistic.
Neither selection nor learning on top of the current reconstruction can close that gap.

## 2. The learned component
A belief model q_φ(board | H) that infers the **current** layout from a stale, possibly misleading history.
* Inputs (observable only): the 32 transitions (s, a, s′, age) of the history; the public structure (N = 30, 3 snakes,
  3 ladders). Never: true board, regime ids, change time, slip level, validity labels.
* Outputs: per interior square x ∈ {2..29} a distribution over its destination y ∈ {2..29} (y = x ⇔ plain);
  a slip-level head (reported only); board samples for imagination.
* Architecture: memory tokens (one-hot s, a, s′, intended square x = s + a, age, off-target / overshoot flags,
  newer / older contradiction flags) → 2 set-encoder layers; 28 square-query tokens → 2 decoder layers (self-attention
  among squares + cross-attention to memories) → per-square logits. d = 64, ≈ 0.2 M parameters (CPU).
  Variant *residual*: the legacy factorized Bayesian log-marginals are added to the logits (learned correction).
* Training: supervised on simulated histories (same generator, settings, slips); label = true current board
  (exact, available only at training time on training boards). Loss: per-square cross-entropy (+ slip cross-entropy).

## 3. Separating "layout constraints" from "neural learning" (2 × 2 factorial)
| | factorized (independent squares) | layout-valid (exactly 3+3 jumps, distinct endpoints) |
|---|---|---|
| **Bayes** (same change-robust likelihood, τ tuned on validation) | B-fact | **B-valid** (the strong non-learned baseline) |
| **Learned** (neural marginals) | L-fact | L-valid (MCMC with target ∏ₓ q_φ(bₓ) over valid layouts) |
Layout-constraint effect = valid − factorized (within each row); learning effect = learned − Bayes (within each column);
interaction reported. References: point reconstruction (newest observation wins; what point IMAGINE uses), the legacy
BayesPlanner τ = 16 posterior (what Bayesian IMAGINE uses), and the true board (upper bound).

## 4. Honest labelling
Stage 0–1: a *model-based memory manager with a learned belief module* (the belief is learned; selection is not).
Stage 2 (only if Stages 0–1 pass): distil the imagined teacher into a learned selection policy (ITMM, DAgger).

## 5. Novelty (critical)
Established: amortised / neural posterior estimation from simulators, neural processes, Bayesian change-point
detection, DPT ≈ posterior sampling, in-context world models (DICP). Possibly new (unverified): learning what is
*still true* from a frozen ICRL agent's own stale history to choose that agent's memory context. A methodological claim
needs: better belief than **both** non-learned posteriors (incl. B-valid), better *selection* from it, on fresh test
boards, concentrated where predicted (short histories, fewer catastrophic loops).

## 6. Stages and gates
Stage 0 (this file's companion protocol): belief accuracy, calibration, candidate-ranking regret, compute cost.
Stage 1: imagined-teacher test with the learned belief (same protocol as `C_TEACHER_TEST.md`, new boards).
Stage 2: distilled learned selection policy + its own confirmatory test. Each stage: protocol committed before running;
selection on validation only; untouched test boards evaluated once.

## 7. Risks
Unobserved squares are irrecoverable (information limit); B-valid may match the learned model (then learning is not
needed); better belief accuracy may not translate into better selection.
