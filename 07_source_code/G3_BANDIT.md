# G3-BANDIT — BeliefMem on the DPT bandit with hidden changes — PRE-REGISTRATION (Parts 1 and 2)

Both parts are committed **before any agent is trained and before any validation or test instance is evaluated**.
Plan and decisions: `G3_BANDIT_PLAN.md`; the project owner approved the proposals (a)–(c) on 2026-12-03.
Nothing in BoardMem, Experiment A, Stages 0–3, G1, G-SLIPSHIFT, G2 or G3 Dark Room is changed.
Quick pipeline checks use only reserved seeds 9,985,000+ and tiny models. They are never analysed.

## Why this environment (stated before any run)
A generator-only feasibility check measured the "net room" for a better belief: % of instances where the ideal belief picks the true best arm and the point belief does not, minus the reverse. Code: `src/boardmem/bandit_room.py`, Kaggle notebook 17.

| environment | room H = 32 | room H = 100 | room H = 500 |
|---|---|---|---|
| Dark Room | 0.5 % | 3.6 % | — |
| MetaOthello | 0.0 % | 0.0 % | — |
| DPT bandit | 6.4 % | 16.2 % | 24.0 % |

- **Full check recorded on Kaggle** (notebook 17, `MODE = "full"`, 4,000 instances per setting and H, seeds 7,800,000; code byte-identical to `src/boardmem/bandit_room.py`; files in `reference/g3_bandit_room/`). Added after parts 1–2 were committed; it changes nothing below.

  | H | net room vs point [95 % CI] | vs Bayes τ = 16 | regret: point → ideal | decision |
  |---|---|---|---|---|
  | 32 | 7.9 % [7.3, 8.6] | 5.2 % | 0.174 → 0.126 | GREY |
  | 100 | **15.0 % [14.2, 15.7]** | 11.2 % | 0.171 → 0.097 | **GO** |
  | 500 | 22.0 % [21.2, 22.7] | 18.9 % | 0.162 → 0.077 | GO |
- Interpretation stated in advance: a belief can only help when the evidence about the hidden change is noisy. Dark Room and MetaOthello are reported as the boundary of the method.

# PART 1 — environment, agents, gate

## Environment (`src/boardmem/bandit_env.py`)
- **Re-implemented from the DPT specification:**
  - 5 arms, means ~ U[0, 1], reward = mean + N(0, 0.3²);
  - roll-in p = (1 − w)·Dir(1) + w·one-hot(random arm), w uniform on {0, 0.1, …, 1}, one p per history.
  - No code was copied: the reference repository has no license file.
- **Hidden change:** the arm means are re-drawn, unannounced, inside the history. Settings and phase lengths are BoardMem's own (`c4.phases`):
  - S1;
  - S1-NS (A→B);
  - S1-REC (A→B→A);
  - S1-NS-short;
  - S1-REC-short.
- **Value:**
  - The agent picks one arm (greedy, ties → lowest arm).
  - **J = true current mean of the chosen arm** (exact). Regret = best mean − J.
  - **Failure = regret ≥ 0.25.**

## History lengths and budgets
| study | H | agents | role |
|---|---|---|---|
| **primary** | **100** | stationary seeds 0, 1, 2 + DPT-NS seed 0 | hypotheses H1, H2 |
| extra | 500 (DPT's context length) | stationary seed 0 + DPT-NS seed 0 | same contrasts, own Holm |
| reference | 32 (BoardMem's length) | stationary seed 0 + DPT-NS seed 0 | same contrasts, own Holm |

- Memory budgets: **B ∈ {8, 16} for every H**, as in BoardMem.

## Agents (`src/boardmem/bandit_dpt.py`): the BoardMem DPT recipe, unchanged
- **Architecture:** set-structured transformer, d_model 128, 4 layers, 4 heads, d_ff 256.
- **Optimiser:** AdamW lr 3e-4, weight decay 1e-4, batch 256, 20,000 steps, warm-up 500 + cosine, gradient clipping 1.0.
- **Context:** visible context size uniform in 0..K, the newest k memories.
- **Tokens:** memory = (one-hot arm, reward, age = (t_max − t)/K); query = one flag token.
- **Label:** the arm with the highest current mean.
- **DPT-NS:** with probability 0.5 the means change A → B at a uniform split; the label comes from B.
- **Checkpoint:** the final one (step 20,000); there is no checkpoint selection.
- **Device:** training runs on a Kaggle GPU. The recipe is device-independent.

## ICL gate (as G2 / Dark Room)
- **Data:** 100 S1 instances per agent, seeds 9,810,000+. The swapped history comes from seed + 500.
- **Compared:** J(full history) vs J(empty memory) vs J(history of another instance).
- **Pass** iff the paired-bootstrap 95 % CI lower bounds of both differences are > 0.
- If an agent fails, every hypothesis that uses it is **NOT EVALUABLE**.

# PART 2 — methods, seeds, hypotheses, analysis

Code: `src/boardmem/bandit_select.py`, `src/boardmem/bandit_belief.py`, `scripts/g3_bandit.py`, `scripts/g3_bandit_analyse.py`.

## Beliefs over the current arm means
- **Point** (BoardMem's point belief): the newest reward of each arm. An unseen arm gets 0.5.
- **Change-robust Bayes:**
  - Gaussian posterior per arm, prior N(0.5, 1/12);
  - observation precision exp(−age/τ)/0.3²;
  - τ ∈ {8, 16, 32, ∞} chosen on validation.
- **Learned** (Stage-0 recipe, output adapted):
  - **Network:** encoder over memory tokens (d 64, 4 heads, 2 layers) + one learned query per arm (2 decoder layers) → predicted current mean per arm.
  - **Memory token:** one-hot arm, reward, age/H, recency rank within the arm/H.
  - **Loss:** MSE to the true current means (minimiser = posterior mean).
  - **Variants:** pure / residual (adds the Bayes τ = 16 mean).
  - **Training:** AdamW lr 1e-3, batch 256, 8,000 steps; 60,000 training histories per H; validation 100 × 5 settings. The checkpoint (every 1,000 steps) and the variant are chosen by validation MSE.
  - **Seeds:** training 8,000,000 + {0, 100,000, 200,000} for H = {100, 500, 32}; validation 8,300,000 + {0, 10,000, 20,000}.

## Imagined value
- J is linear in the means, so the imagined value of a memory set = the belief mean of the arm the agent chooses with that set. This is the exact expectation; no samples of means are needed.
- Ties (at most 5 value levels) are broken by the agent's probability of its chosen arm.
- The same rule is used for the privileged reference with the true means.

## Methods (BoardMem's, adapted only where the environment requires)
**Fixed rules**, each at k = B and at a tuned k:
- FIFO;
- per-arm round-robin (newest of each arm, then the second newest, …; the de-duplication analogue);
- reward-first (highest reward first, newest on ties);
- removal effect: |change of the agent's probability of its full-history arm| when a memory alone is removed.

**Imagination over the 8 rule candidates, with fallback δ to the default rule:**
- point IMAGINE;
- Bayesian IMAGINE.

**Imagined beam search over all memories** (width 4; best prefix of size ≤ B; one search serves both budgets):
- T-legacy (Bayes belief, frozen τ);
- **T-L-fact** (learned belief);
- T-L-fact-lite (width 1).

**References:**
- full history (over budget);
- empty memory;
- privileged greedy forward selection on the true means.

## Validation-select (the Experiment-A procedure)
- **Data:** 40 instances × 5 settings per H, stationary agent seed 0. Seeds 8,400,000 + {0, 10,000, 20,000} for H = {100, 500, 32}.
- **Tuned k:** for each rule and B, the k ∈ 1..B with the best mean J.
- **Default rule:** the best rule at its tuned k.
- **δ ∈ {0, 0.02, 0.05, 0.1, 0.2}** (reward units) for point IMAGINE; (τ, δ) for Bayesian IMAGINE. Each picked by the validation mean J of the chosen sets.
- **Freezing:** frozen in `frozen_params.json` and committed to `reference/g3_bandit/` with the agents, beliefs and `gate.csv` **before the test is run**.

## Test
- **Instances:** new seeds, × 5 settings × B ∈ {8, 16}:
  - H = 100: 300 instances, seeds 8,500,000 – 8,500,299;
  - H = 500: 100 instances, seeds 8,600,000+;
  - H = 32: 300 instances, seeds 8,700,000+.
  - All ranges are disjoint, checked in code.
- **Unit:** the instance (its mean J over 5 settings × 2 budgets).
- **Statistics:** paired bootstrap (`c5confirm.boot`, 10,000 resamples, seed 2026). A hypothesis is supported iff Holm p < 0.05, the estimate is > 0 and the 95 % CI lower bound is > 0.

## Hypotheses
**Primary, H = 100 (Holm over the two):**
- **H1:** J(T-L-fact) − J(point IMAGINE) > 0, stationary agent seed 0.
- **H2:** J(DPT + T-L-fact) − J(DPT-NS + best fixed rule) > 0.

**Secondary (Holm over the three):**
- T-L-fact − best fixed rule;
- T-L-fact − Bayesian IMAGINE;
- failure-rate difference T-L-fact − point IMAGINE.

**Replication:** H1 on agent seeds 1 and 2 (Holm over the two).

**Extra (H = 500) and reference (H = 32):** H1 and H2 on their agents, each with its own Holm correction, reported separately.

**Descriptive (reported regardless):**
- per setting and B;
- current best arm sampled vs not;
- T-L-fact − T-legacy (belief swapped, same search);
- T-L-fact − full history;
- DPT-NS + T-L-fact − DPT-NS + best rule;
- regret and failure rates;
- set sizes and stale fractions;
- optimism (imagined − true);
- belief error (learned / Bayes / point vs the true means);
- median decision seconds.

## Pre-stated risks
1. The room was measured for the belief. Whether a frozen agent with only 8 or 16 memories can be steered to the arm the belief prefers is unknown.
2. In a bandit, memory selection mostly steers the agent to the arm the belief thinks is best. H1 therefore mainly tests belief quality and steerability.
3. The learned belief may not reach the ideal belief. The room vs Bayes is smaller than vs point.
4. At H = 32 the room is grey (6.4 %); a null there is expected.
5. Every outcome is reported as it is.

# AMENDMENT 1 — memory budgets = a quarter and a half of the history (2026-12-04)

**Committed before any test instance is evaluated** and before the amended validation-select is run.

**When.** After notebook 18 (agents, ICL gate, beliefs and the original validation-select with B ∈ {8, 16}). Its outputs were seen: the gate, belief validation MSE and accuracy, and the frozen parameters. No test instance has been evaluated.

**What changes.**
- **Budgets:** a quarter and a half of the history length, for every H, as in BoardMem (H = 32, B ∈ {8, 16}).
  - H = 100 (primary): **B ∈ {25, 50}**, replacing {8, 16}.
  - H = 32 (reference): B ∈ {8, 16}, unchanged; its frozen parameters from notebook 18 are kept as they are.
- **H = 500 is dropped.**
  - The quarter and half (125 / 250) make the imagined beam search infeasible. Measured on one 1-thread CPU: one width-4 search took 6.6 s at depth 16 and 92 s at depth 60. Extrapolated to depth 250, that is about 1 h per instance, or about 275 h for the planned test.
  - Keeping 8 / 16 only at H = 500 would break the "same ratio" design.
  - The H = 500 agents and belief stay committed; they are not used in the test.
- **Validation-select for H = 100 is re-run for B ∈ {25, 50}.**
  - Same procedure, seeds and instances as Part 2 (40 × 5 settings, seeds 8,400,000+, stationary agent seed 0).
  - Tuned k ∈ 1..B per rule; the default rule; δ for point IMAGINE; (τ, δ) for Bayesian IMAGINE.
  - Phase `tune_a1` of `scripts/g3_bandit.py`. Output: `frozen_params_a1.json`, committed to `reference/g3_bandit/` before the test.
- **Measured cost at H = 100** (same CPU): one width-4 search took 1.2 s at B up to 16 and 5.9 s at B up to 50.

**Why.** The project owner's design decision: the budget is defined relative to the history (a quarter and a half), as in BoardMem, rather than as a fixed number of memories.

**What does not change.**
- Agents, ICL gate, beliefs, test seeds and numbers of test instances.
- Methods, hypotheses (H1, H2 at H = 100; the same at H = 32), secondary contrasts, replication, statistics.
- Holm families. The H = 500 family no longer exists.
