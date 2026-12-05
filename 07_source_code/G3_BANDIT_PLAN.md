# G3-BANDIT — BeliefMem on the DPT bandit with hidden changes — PLAN, DRAFT FOR REVIEW (not a pre-registration yet)

Nothing has been trained or evaluated. The only measurement so far is the generator-only feasibility check
(`src/boardmem/bandit_room.py`, Kaggle notebook 17). This draft must be reviewed, then frozen and committed as a
pre-registration (`G3_BANDIT.md`, parts 1 and 2) before any agent is trained (part 1) and before any validation or test
instance is evaluated (part 2). Nothing in BoardMem, Experiment A, Stages 0–3, G1, G-SLIPSHIFT, G2 or G3 Dark Room is changed.

## 0. Why this environment (the feasibility evidence, stated before any run)
BeliefMem can only beat the point belief when the current hidden state is knowable from the history but the newest
evidence misleads. We measured, from the generator only, how often a better belief picks the right answer where the point
belief does not ("net room"). Quick check, 400 instances per setting:

| environment | evidence | room H = 32 | room H = 100 | room H = 500 |
|---|---|---|---|---|
| Dark Room | deterministic (reward = goal) | 0.5 % | 3.6 % | — |
| MetaOthello | deterministic (rule consistency) | 0.0 % | 0.0 % | — |
| **DPT bandit** | **noisy rewards (σ = 0.3)** | 6.4 % | **16.2 %** | **24.0 %** |

- Net room vs the hand-made change-robust Bayes (τ = 16): 3.6 % / 11.9 % / 21.0 %. A learned belief therefore has room against Bayes as well.
- Mean regret: point belief 0.167 vs ideal belief 0.094 at H = 100.
- The full check (notebook 17, 4,000 instances per setting) will be run on Kaggle and its numbers copied here before freezing.

**Interpretation, stated in advance:** a belief helps when the evidence about the hidden change is noisy. This matches BoardMem's slips. Dark Room and MetaOthello are reported as the boundary of the method, not hidden.

## 1. Environment (`src/boardmem/bandit_env.py`, re-implemented from the DPT specification; no code copied — no license)
- **Arms and rewards:** 5 arms, means ~ U[0, 1], reward = mean + N(0, 0.3²).
- **Roll-in:** DPT's Dirichlet roll-in, one action distribution per history: p = (1 − w)·Dir(1) + w·one-hot, w ∈ {0, 0.1, …, 1}.
- **Hidden change:** the arm means are re-drawn, unannounced, inside the history. Settings and phase lengths are BoardMem's own (`c4.phases`):
  - S1;
  - S1-NS (A→B);
  - S1-REC (A→B→A);
  - S1-NS-short;
  - S1-REC-short.
- **Decision and value:**
  - The agent picks one arm (greedy, deterministic).
  - **J = true current mean of the chosen arm**, exact, no sampling. Regret = best mean − J.
  - **Failure** (proposed): regret ≥ 0.25, i.e. a quarter of the range of the means. *Decision (b).*

## 2. History lengths (proposed; decision (c))
| study | H | why | pre-stated room |
|---|---|---|---|
| **Primary** | **100** | room clearly above the 10 % GO line | 16.2 % |
| Extra | 500 | the DPT paper's own context length | 24.0 % |
| Reference | 32 | identical to BoardMem; reported for comparability | 6.4 % (grey) |

## 3. Memory budgets (decision (a))
- **Recommended: B ∈ {8, 16}, identical to BoardMem, for every H.**
  - With 5 arms, 16 kept rewards out of 100 is a real selection problem: which samples, of which arms, from which phase.
  - It also keeps the search cheap.
- **Alternative:** the same fractions as BoardMem, B = H/4 and H/2. This is much more expensive at H = 500 (beam depth 250) and moves away from BoardMem's budgets.

## 4. Agents: the BoardMem DPT recipe, unchanged except the inputs and outputs
- **Architecture:** set-structured transformer, d_model 128, 4 layers, 4 heads, d_ff 256.
- **Optimiser:** AdamW lr 3e-4, weight decay 1e-4, batch 256, 20,000 steps, warm-up 500 + cosine, gradient clipping 1.0.
- **Training sample:**
  - visible context size uniform in 0..K;
  - memory token = (one-hot arm, reward, age);
  - output = 5 arm logits;
  - label = the arm with the highest current mean.
- **DPT-NS** is trained on A→B histories (change with probability 0.5 at a random split), with the label from B.
- **Final checkpoint** (step 20,000); there is no checkpoint selection.

| agents | K | variant | seeds |
|---|---|---|---|
| primary | 100 | stationary | 0, 1, 2 |
| primary DPT-NS | 100 | non-stationary | 0 |
| extra | 500 | stationary / non-stationary | 0 / 0 |
| reference | 32 | stationary / non-stationary | 0 / 0 |

**ICL gate** (as G2 and Dark Room):
- **Data:** 100 S1 instances per agent.
- **Compared:** J(full history) vs J(empty memory) vs J(history of another instance).
- **Pass:** iff both paired-bootstrap 95 % CI lower bounds are > 0.
- **Failed gate:** every hypothesis that uses the agent is NOT EVALUABLE.

## 5. Beliefs over the current arm means
- **What is needed:** J is linear in the means, so the imagined return of a memory set = the belief's posterior mean of the arm the agent chooses with that set. It is exact; no goal / mean sampling is needed (K samples are not used).
- **Point:** the newest reward of each arm (unseen arm → 0.5).
- **Change-robust Bayes** (BoardMem's hand-made belief):
  - Gaussian posterior per arm, prior N(0.5, 1/12);
  - observation precision discounted by exp(−age/τ);
  - τ ∈ {8, 16, 32, ∞} chosen on validation.
- **Learned belief** (Stage-0 recipe, unchanged except the output):
  - **Network:** transformer encoder over memory tokens (d 64, 4 heads, 2 layers) + one learned query per arm (2 decoder layers) → predicted current mean per arm.
  - **Loss:** MSE to the true current means. The minimiser is the posterior mean, i.e. the IDEAL belief of section 0.
  - **Variants:** pure / residual (the latter adds the Bayes τ = 16 estimate).
  - **Training:** 60,000 simulated histories per H; 8,000 steps; checkpoint and variant chosen by validation loss.

## 6. Selectors (BoardMem's, adapted only where the environment requires)
**Fixed rules**, each at k = B and at a tuned k:
- FIFO;
- per-arm round-robin: the newest of each arm, then the second newest, …; this is the de-duplication analogue;
- reward-first: highest rewards first, newest first on ties;
- removal effect: the change of the agent's probability of its chosen arm when a memory alone is removed.

**Imagination over the 8 rule candidates, with fallback δ to the default rule:**
- point IMAGINE;
- Bayesian IMAGINE.

**Imagined beam search over all memories** (width 4; best prefix of size ≤ B; one search serves both budgets):
- T-legacy (Bayes belief);
- **T-L-fact** (learned belief);
- T-L-fact-lite (width 1).

**References (not methods):**
- full history (over budget);
- empty memory;
- privileged greedy search on the true means.

**Validation-select** (the Experiment-A procedure):
- **Data:** 40 instances × 5 settings, stationary seed 0.
- **Selected:** tuned k per rule and B, the default rule, δ, and τ.
- **Freezing:** frozen in `frozen_params.json` and committed before the test.

## 7. Test, hypotheses, statistics
- **Test instances:** new, disjoint seed ranges, checked in code.
  - H = 100: 300 instances × 5 settings × B ∈ {8, 16}.
  - H = 500 and H = 32: 100 and 300 instances.
- **Unit of analysis:** the instance, i.e. its mean J over its 10 conditions.
- **Statistics:** paired bootstrap (`c5confirm.boot`, 10,000 resamples, seed 2026). A hypothesis is supported iff Holm p < 0.05, the estimate is > 0 and the 95 % CI lower bound is > 0.

**Primary (H = 100, Holm over the two):**
- **H1:** J(T-L-fact) − J(point IMAGINE) > 0, stationary agent seed 0.
- **H2:** J(DPT + T-L-fact) − J(DPT-NS + best fixed rule) > 0.

**Secondary (Holm over the three):**
- T-L-fact − best fixed rule;
- T-L-fact − Bayesian IMAGINE;
- failure-rate difference T-L-fact − point IMAGINE.

**Replication:** H1 on seeds 1 and 2.

**Extra / reference:** H1 and H2 at H = 500 and H = 32, each with its own Holm correction, reported separately.

**Descriptive:**
- per setting and B;
- T-L-fact − T-legacy (same search, belief swapped);
- T-L-fact − full history;
- regret;
- set sizes and stale fractions;
- optimism;
- belief error vs the IDEAL belief;
- decision seconds.

## 8. Pre-stated risks
1. The room is measured for the **belief**. Whether a frozen agent with only 8 or 16 memories can be steered to the arm the belief prefers is unknown until the gate and the test.
2. In a bandit, memory selection mostly reduces to **steering the agent to the arm the belief thinks is best**. H1 therefore mainly tests belief quality and steerability. This is stated in the paper.
3. The learned belief may not reach the IDEAL belief. The room vs Bayes is smaller than vs point.
4. At H = 32 the room is grey (6.4 %); a null there is expected and will be reported.
5. All outcomes will be reported as they are.

## 9. Compute (rough, to be measured in the quick check)
- **Agents:** tiny tokens. K = 100: under 1 h each on a Kaggle T4. K = 500: a few hours.
- **Evaluation:** one forward pass per memory set (no rollouts). Beam = 16 depths × 4 × H candidate sets per instance: seconds at H = 100.
- **Kaggle:** two notebooks as for Dark Room.
  - 18 prepare (GPU): agents, gate, belief, validation-select.
  - Its outputs are committed to `reference/g3_bandit/`.
  - 19 test + analysis.

## 10. Decisions needed before freezing
- (a) Budgets: B ∈ {8, 16} for every H (recommended), or B = H/4, H/2.
- (b) Failure definition: regret ≥ 0.25 (proposed), or choosing an arm below the median arm.
- (c) Roles of H: 100 primary / 500 extra / 32 reference (proposed, as discussed).
- (d) Run notebook 17 (full) on Kaggle first. Its numbers replace the quick-check numbers in section 0.
