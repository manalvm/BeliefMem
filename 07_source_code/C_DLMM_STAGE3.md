# Experiment C — Stage 3: Direct Learned Memory Manager (BeliefMem-DLMM) — PRE-REGISTRATION

Committed to git **before** any Stage-3 validation or test board is evaluated. Design: `C_DLMM_STAGE3_DESIGN.md`
(approved). Code: `src/boardmem/dlmm.py`, `src/boardmem/teacher_trace.py`, `scripts/c_dlmm_stage3.py` (this commit).
Experiments A and C Stages 0–2 are untouched; the DPT checkpoints and the belief network are frozen (SHA-256 checked).

## 1. Question
Can a trainable network that selects memories **directly** (no beam search, no imagined rollouts at decision time)
retain the true return and the low failure rate of the Stage-2 teacher T-L-fact while being much faster?

## 2. Data (board seeds; layouts use seed and seed + 50,000; disjoint from every earlier range — checked in code)
| Split | Seeds | Use |
|---|---|---|
| training | 5,000,000 – 5,002,999 (3,000 boards, one condition each, 200 per setting × slip cell) | teacher traces, training, DAgger; the last 300 are held out for checkpoint selection |
| validation | 5,100,000 – 5,100,099 (100 boards × 15 conditions) | every choice and the gate |
| test | 5,200,000 – 5,200,099 (100 boards × 15 conditions × B ∈ {8, 16}) | evaluated once, DPT seeds 0 (primary), 1, 2 |
| development pilot | 5,300,000 – 5,301,019 | pipeline development only (run before this commit); never used again |
| quick | 9,500,000+ | pipeline checks only; never analysed |

## 3. Teacher, student, training (as in the design, with these implementation details fixed now)
* **Teacher:** T-L-fact exactly as in Stage 2 (frozen belief network, 32 factorized samples, history-estimated slip, beam
  width 4). The traced search is unit-tested to return the same sets as the Stage-2 code; it records every evaluated set
  (≈ 1,400 per instance) with its imagined mean return and imagined failure fraction.
* **Inputs:** memory tokens; belief-derived memory features (likelihood that the memory is still current, entropy and jump
  probability of its intended square, DPT visitation); square tokens (belief distribution, entropy, jump probability,
  visitation of the frozen DPT with the full history on the belief-MAP board, memory count, MAP offset); memory–square links;
  MAP successor graph. Observable only (unit-tested: non-public history fields are rejected).
* **Encoders (main grid):** graph-biased transformer (2 memory self-attention + 2 bipartite cross-attention layers) or
  message-passing GNN (3 layers over memory–square links and the successor graph); d = 64.
* **Set head (implementation of the pointer and value heads):** DeepSets pooling of the selected memories (mean, max, size,
  visitation-weighted coverage) → value V(S) (imagined mean return) and risk ρ(S) (imagined failure fraction). The pointer
  score of a candidate memory c in state S is V(S ∪ {c}) − κ·ρ(S ∪ {c}), so ranking and value share one head. An auxiliary
  per-memory inclusion head (budget-conditioned) is trained on the teacher's final sets.
* **Losses (weights fixed):** L = L_listwise + 0.5 (L_set + L_value + L_risk). L_listwise: cross-entropy between
  softmax(V/τ) and softmax(J_teacher/τ) over the expansions of each teacher (and DAgger) beam state.
* **Training:** AdamW lr 1e-3, weight decay 1e-4, 6,000 steps, 16 instances per batch (64 random traced sets + 2 expansion
  groups each), gradient clipping 1.0; checkpoint every 1,000 steps; **checkpoint = lowest loss on the 300 held-out training
  instances** (not validation return — bounds compute). Seeds 0, 1, 2; the student is the **ensemble of the 3 seeds**
  (V and ρ averaged).
* **Decoding:** greedy over expansions; `truncate` = decode B steps and keep the prefix with the best score
  (decode-then-truncate); `stop` = stop when no expansion improves the score. Budgets B ∈ {8, 16} from the same network.
* **DAgger (imagined expert):** the selected ensemble's own greedy states on training boards 0–1,499; every expansion is
  labelled with the teacher's imagined mean return / failure fraction (same 32 belief samples); retrain from scratch on the
  aggregated data. Round 2 uses the round-1 ensemble.

## 4. Choices made on validation boards only (pre-listed; nothing else is tuned)
1. **select0:** among encoder ∈ {transformer, GNN} × τ ∈ {0.5, 1, 2} × decoding ∈ {truncate, stop} × κ ∈ {0, 5, 20}
   (round 0), the combination with the highest validation mean true return (ties: lower failure rate, then smaller sets).
2. **select:** DAgger rounds ∈ {0, 1, 2} for that combination, same criterion.
3. **Validation gate:** the final student must have, on validation boards, mean true return above point IMAGINE **and**
   retained gain [J(student) − J(point)] / [J(teacher) − J(point)] ≥ 0.5. If not: **NO-GO**, the test boards are not
   evaluated, and the result is reported as such.
The final models are frozen with their SHA-256 hashes before the test runs (`final_selection.json`).

## 5. Primary decision (test boards, DPT seed 0; intersection–union test: all must hold)
* **P1** J(student) − J(point IMAGINE): 95 % board-bootstrap CI lower bound > 0.
* **P2** J(student) − J(teacher): 95 % CI lower bound > −1.0 move (return non-inferiority).
* **P3** failure rate (J ≤ −60) student − teacher: 95 % CI upper bound ≤ +0.01.
* **P4** median teacher decision time / median student decision time ≥ 50 (same machine, one core; per instance, both
  budgets; teacher = belief + 32 samples + kernels + beam search; student = belief + features + two decodings).
All four → **CONFIRMED**; otherwise **NOT CONFIRMED** (each criterion reported).

## 6. Secondary and descriptive (reported regardless)
* Holm family (seed 0): student − best fixed rule; student − Bayesian IMAGINE; student − T-L-fact-lite (8 samples, beam width 1).
* DPT seeds 1 and 2 (transfer: the student is trained with seed-0 features/labels only): P1–P4 per seed, descriptive.
* Retained gain, share of boards where the student ≥ teacher, Jaccard overlap with the teacher's sets, original vs short
  histories, B = 8 vs 16, medians, set sizes, validation ranking of all variants.
* Ablations (validation, exploratory; truncate, κ = 0, 3 seeds each), compared with their base in the main grid:
  base GNN, τ = 1 → no belief inputs; no listwise loss; no risk head; no visitation; pointwise scorer.
  Base transformer, τ = 1 → no graph bias.
* Privileged greedy oracle: upper bound only.

## 7. Development pilot (run before this commit; boards 5,300,000 – 5,301,019 only; exploratory, not evidence)
480 training boards, one seed, 3,000 steps, 20 evaluation boards × 15 conditions. Mean true return: T-L-fact-lite −5.37,
teacher −6.20, best student (GNN, τ = 1, truncate, κ = 0) −6.86, Bayesian IMAGINE −7.77, best transformer student −7.53,
point IMAGINE −8.75, best fixed rule −9.19; student median −3.93 vs teacher −3.42; one DAgger round made the student
worse (−8.01, larger sets), so the pre-registered rule kept round 0; gate passed (retained gain 0.74). Held-out loss was
lowest after 1,000 steps (432 training boards). Consequences fixed here: ablation base changed to the GNN (above);
nothing else was changed. The pilot does not count as evidence for any hypothesis.

## 8. Integrity
Single test evaluation; no change of models, rules or metrics after this commit; all rows exported; a negative result is
reported in full. Unit: board (mean over its conditions); bootstrap `c5confirm.boot` (10,000 resamples, seed 2026).
