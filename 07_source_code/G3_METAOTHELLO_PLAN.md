# G3 — BeliefMem on MetaOthello (second environment) — PLAN, DRAFT FOR REVIEW (not a pre-registration yet)

Nothing has been run. This draft must be reviewed, then frozen and committed as a pre-registration before any run.

## 1. What was verified about MetaOthello
Sources:
- the paper (arXiv:2602.23164, ICML 2026, Chawla, Hall, Lovato);
- the official repository `github.com/aviralchawla/metaothello` (MIT license), whose code was read in full.

The Hugging Face dataset page could not be opened from this session (network policy), so the dataset facts that depend on it are taken from the paper and README only.

| item | verified from | content |
|---|---|---|
| variants | code `metaothello/games.py` | **Classic**: classic start, flank validation, flip all flanked pieces. **NoMidFlip**: same start and validation, flips only the first and last piece of each flanked line. **DelFlank**: open-spread start (W c6, f3; B c3, f6), a move is valid if it is adjacent to an own piece, flanked pieces are **deleted**. **Iago**: Classic rules with a permuted move vocabulary. |
| game generation | code `metaothello.py` | uniform random valid move; pass (`None`) when no valid move; game ends after two consecutive passes or 60 steps |
| dataset | README / paper (HF not reachable) | 20 M games per variant, Zarr, sequences of up to 60 moves, vocabulary 66 (64 squares + skip + pad) |
| license | repository | MIT (code); paper CC BY 4.0; dataset license not seen |

**Consequences for our design:**
- **Iago** has the same board dynamics as Classic. Our agent sees boards, not tokens, so Iago is not a dynamics change. It is excluded, and this is stated in the paper.
- The dataset is the output of the published engine with uniform random play. We generate fresh games with the **official engine** (or a re-implementation tested move-by-move against it), using the same generation process.
  - This avoids downloading multi-GB Zarr archives.
  - Optional check, if `huggingface.co` is allowed: stream about 1,000 published games per variant and confirm that summary statistics match our generated games.

## 2. How BeliefMem maps onto MetaOthello
| BoardMem | MetaOthello (G3) |
|---|---|
| hidden layout θ (snakes/ladders) | hidden rule variant ∈ {Classic, NoMidFlip, DelFlank} |
| memory = transition (s, a, s′) | memory = transition (board before, move, board after) from random games |
| history of 32 transitions with unannounced A→B (A→B→A) | the same: 32 transitions; settings S1 (no change), A→B, A→B→A, short versions; all ordered pairs of variants |
| frozen DPT picks a die | frozen in-context transformer picks a **move on a query board** |
| exact return J | **exact one-step value** of the chosen move under the true current rule: disc difference after the move; an **illegal move = catastrophic failure** (fixed penalty) |
| true evaluation over the policy | mean value over **held-out query boards** drawn from the current variant's random games |
| imagined evaluation | the same agent on **query boards the selector can observe** (the "board before" of history transitions), valued under rules sampled from the belief |

- **Exact and cheap evaluation is preserved.** The value of a move under a given rule is computed exactly by applying the rule once.
- **Large saving:** the agent's chosen move does not depend on the sampled rule. Each candidate memory set therefore needs one batched forward pass over the probe boards. The K sampled rules only change how the chosen moves are scored (cheap numpy).
- **Framing:** this is a contextual-bandit (one-decision) form of in-context RL. DPT's original paper also uses bandits. A two-ply objective (move, then the opponent's best reply, still exact) is an optional extension.

## 3. Models (unchanged recipes, adapted inputs)
- **Agent (frozen):** set-structured transformer like our DPT.
  - Memory token = (board before, move, board after) encoded as 64 × 3 + 64 + 64 × 3 features.
  - Query = board + side to move.
  - Target = the optimal move under the history's rule (max disc difference, ties broken by index).
  - Trained on **stationary** histories (one variant per history); 3 seeds.
  - A **non-stationary** agent (A→B histories, labels from the final variant) is the analogue of DPT-NS.
- **ICL gate (as G2):** own memory vs empty vs another variant's memory, per variant. If the gate fails, the study is reported as NOT EVALUABLE.
- **Belief network:** the same encoder/decoder design.
  - Output = distribution over the current variant (3 classes), plus an auxiliary "which transitions are stale" head.
  - Trained on simulated mixed histories.
  - Baselines:
    - **point** (newest informative transition decides);
    - **Bayes with change hazard** (exact posterior over 3 variants with age-weighted likelihood, τ tuned on validation).
- **Selectors:**
  - fixed rules: FIFO; de-duplication; "informative-first" (transitions whose outcome differs between variants, e.g. ≥ 3 flanked in a line or a non-flanking DelFlank move); removal effect;
  - point IMAGINE; Bayesian IMAGINE;
  - **T-L-fact** (K = 32 rules from the learned belief, beam width 4);
  - lite (K = 8, width 1).

## 4. Hypotheses (to be frozen in the pre-registration)
- **H1-G3 (primary):** mean value of T-L-fact − point IMAGINE > 0 (pooled over change settings, B ∈ {8, 16}). Same decision rule as Stage 2.
- **H2-G3 (secondary, Holm):** T-L-fact − best fixed rule; T-L-fact − Bayesian IMAGINE; DPT + T-L-fact − DPT-NS + best rule.
- **Generalization (as G1):** train the agent and belief on two variants, test shifts into the held-out third (e.g. hold out DelFlank). Reported as a separate pre-registered test.
- **Seeds:** new, disjoint ranges (e.g. 7,000,000+), checked in code.
- **Statistics:** board/instance-group bootstrap, Holm correction.

## 5. Known risks (stated in advance)
1. **With only 3 hidden variants, the exact Bayesian posterior may be near-optimal.**
   - The learned belief may then give **no gain over Bayesian IMAGINE**.
   - Pre-registered interpretation: belief-guided selection is tested; the advantage of *learning* the belief is expected mainly when the hidden structure is combinatorial (as in BoardMem).
2. **Classic and NoMidFlip differ only when ≥ 3 pieces are flanked in a line.**
   - Many transitions are uninformative, so change detection is genuinely ambiguous. This is the interesting regime, but it can make all selectors look alike.
3. **The official engine is pure Python.**
   - Data generation must be vectorized, or parallelised and cached.
   - A re-implementation will be tested move-by-move against the official engine before use.
4. **Optional extension (not primary):** a factorized rule family (per-direction update rule ∈ {flip all, flip ends, delete}) that contains the three published variants as special cases.
   - It would give a combinatorial belief like BoardMem.
   - Reviewers may call it designed, so it is kept secondary.

## 6. Compute estimate (rough, not measured)
| step | estimate on this 4-core CPU |
|---|---|
| data generation (≈ 60 k training histories) | hours with the pure-Python engine; minutes if vectorized |
| agent training (20 k steps, 3 seeds) | ≈ 3 h per seed (similar to the N = 50 DPT: 169 min) |
| belief network | < 1 h |
| evaluation (100 boards × settings × B), T-L-fact | expected a few seconds per instance (one batched forward pass per candidate set), to be measured in a quick check |

## 7. Steps
1. Review this draft. Decide the open questions in §8.
2. Implement: engine wrapper and tests against the official engine; data; agent; gate; belief; selectors. Quick checks on reserved seeds only.
3. Commit the pre-registration (`G3_METAOTHELLO.md`) with code and tests.
4. Run, then analyse exactly as pre-registered.

## 8. Decisions needed
- (a) Primary hidden space: the 3 published variants (faithful; recommended) or the factorized family (richer).
- (b) Objective: one-step disc difference (recommended) or two-ply.
- (c) Whether to allow `huggingface.co` to check our generated games against the published dataset.
- (d) Running the official engine code in this session (an automatic safety check blocked running downloaded code; it needs your approval).
