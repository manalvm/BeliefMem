# Experiment C — Stage 3: Direct Learned Memory Manager (DLMM) — DESIGN FOR APPROVAL

**Status:** design only. Nothing has been implemented, trained or run. After approval: (1) implementation + unit tests,
(2) a pre-registration (`C_DLMM_STAGE3.md`) with the frozen decision rule committed **before** any Stage-3 board is
evaluated, (3) runs, (4) a Kaggle-ready notebook `08_experiment_c_stage3_dlmm.ipynb` in the existing reproduction package.
Experiments A and C Stages 0–2, their code, results and frozen files are not modified. The DPT and the belief network stay frozen.

---

## 0. Goal and what "success" means

**Teacher.** T-L-fact (Stage 2, CONFIRMED): 32 boards sampled from the frozen learned belief, history-estimated slip,
width-4 beam search over all 32 memories, keep the set of size ≤ B with the highest mean imagined return of the frozen DPT.
Stage-2 facts used in this design (DPT seed 0–2, 100 boards):

| | B = 8 | B = 16 |
|---|---|---|
| teacher mean J | −5.44 | −5.42 |
| teacher failure rate (J ≤ −60) | 1.4 % | 1.4 % |
| teacher set size (mean / median) | 4.4 / 4 | 6.5 / 5 |
| point IMAGINE mean J | −9.42 | −9.42 |

Teacher cost: **11.7 CPU-s per instance** (one search serves both B). Measured component costs: belief-network forward
≈ 2 ms; one DPT policy for one memory set ≈ 19 ms.

**Objective.** A student network that outputs the memory set directly — **no beam search, no imagined rollouts at decision
time** — that **retains the teacher's true return and low failure rate** while being **≥ 50× faster**.

---

## 1. Inputs and memory representation (observable information only)

Per decision the student receives the history H (32 transitions), the budget B, and nothing else.

**1.1 Memory tokens (32).** Exactly the Stage-0 belief-network features (`belief.memory_tokens`): one-hot s, a, s′,
intended square x = s + a, age, off-target / overshoot flags, newer/older contradiction flags.

**1.2 Belief-derived memory features (new, observable — computed from the frozen belief network).**
* `p_current(m)` = q_φ(b_x = observed destination | H): the belief that this memory's observed outcome is still true
  (the learned replacement for the validity labels that failed in C3 because they were not observable).
* belief entropy at square x; whether the memory reveals a jump (s′ ≠ x up to slip); whether it is the newest evidence
  about x; number of other memories about x.

**1.3 Square tokens (28 interior squares) — structural information.**
* the belief network's per-square output distribution q_φ(b_x | H) (28-way) and its last-layer square embedding (64-d);
* **DPT-visitation feature:** expected visits to each square by the frozen DPT using the full history as context, on
  the belief-mean board (one DPT forward + one exact policy evaluation ≈ 20–25 ms; observable). Rationale (from C4 and
  the teacher test): a memory matters only if it concerns squares the agent will actually reach.

**1.4 Graph structure.** Memories and squares form a bipartite graph: memory m is linked to its squares s, x = s + a
and s′. Linked pairs receive a learned attention bias (graph-structured attention — the GNN idea, inside a transformer).
Square–square edges follow the belief-mean successor map (one message-passing hop along likely transitions).

**1.5 Global tokens.** Budget B (embedding), history-estimated slip p̂, step index during decoding.

## 2. Architecture (≈ 0.3–0.5 M parameters, CPU)

```
memory tokens (32) ──► 2 set-encoder layers ─┐
                                             ├─► 2 bipartite cross-attention layers (graph bias) ─► memory states h_m
square tokens (28) ──► 1 graph layer ────────┘                                                    square states g_x
                                    ┌──────────── autoregressive decoder (≤ B steps) ───────────┐
   selected-set state z_t = attention-pool(h_m : m ∈ S_t) + budget/step embedding               │
   pointer head:  logits over unselected memories  + STOP logit                                  │
   value head:    V̂(S_t)  ≈ imagined mean return of the current set                              │
   risk head:     ρ̂(S_t)  ≈ fraction of belief samples in which the set fails (J ≤ −60)          │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```
The encoder runs once per decision; each decoding step is one small attention over ≤ 32 memories.
Expected decision time: ≈ 2 ms (belief) + ≈ 25 ms (visitation feature) + a few ms (student) — target **≥ 50×** faster
than the teacher's ≈ 6 s per budget (measured, not assumed, in the evaluation).

## 3. Memory selection, STOP and variable budgets

* **Decoding (primary): decode-then-truncate.** The pointer head selects greedily for B steps (STOP ignored), producing
  prefixes S_1 ⊂ … ⊂ S_B; the final set is the prefix with the highest predicted value V̂ − κ·ρ̂ (κ chosen on validation
  from {0, 5, 20}). This removes premature stopping *structurally*: stopping is a choice among complete alternatives,
  not an irreversible step decision.
* **Alternative (compared on validation): STOP head** — stop when the STOP logit wins. Chosen only if it is better on
  validation true return.
* **Variable budgets.** One network for B ∈ {8, 16}: budget embedding + masking beyond B; trained on teacher labels for
  both budgets (the teacher's single search yields both). Unseen budgets (B = 12) are reported as exploratory only.
* **Exploratory variant (not primary): student + verify** — evaluate the top-3 prefixes with 8 imagined boards
  (≈ 3 × 8 policy evaluations) and keep the best; reported to show the speed/return trade-off.

## 4. Teacher-generated training data

* **Boards:** 3,000 new training boards; each gets one condition drawn so that the 15 (setting × slip) cells are
  balanced (200 boards per cell). Same history generator as all earlier studies; DPT seed 0.
* **Teacher run with trace.** A new module records the full beam search: for every beam state S at every depth, the
  imagined mean return and the per-sample returns of every expansion S ∪ {c}. A unit test asserts that the traced search
  returns exactly the same sets as the existing `itmm_teacher.imagined_beam` (the Stage-2 code is not modified).
  Per instance ≈ 16 depths × 4 beam states × ≈ 30 candidates ≈ **2,000 labelled sets at no extra cost** → ≈ 6 M
  set-value labels from 3,000 instances.
* **Stored per instance:** history, budget-specific teacher sets, beam traces (sets, imagined mean, imagined failure
  fraction), p̂, belief outputs. True returns are **not** computed for training data (not needed; avoids any temptation
  to train on privileged signals).
* **Cost:** 3,000 × 11.7 s / 4 workers ≈ **2.4 h** CPU (+ storage ≈ 0.5–1 GB).

## 5. Losses: knowledge distillation + return-aware objectives

For each traced state S (beam prefix) with candidate expansions c and imagined values Q_T(S, c) = Ĵ_T(S ∪ {c}),
Q_T(S, STOP) = Ĵ_T(S):

1. **Listwise return-aware distillation (main loss).** Cross-entropy between the student's pointer distribution over
   {unselected memories, STOP} and the teacher's soft target softmax(Q_T / τ), τ ∈ {0.5, 1, 2} moves (validation).
   Candidates that lead to catastrophic imagined returns get ≈ 0 target mass; near-equivalent candidates share mass
   (no arbitrary hard label).
2. **Set distillation.** Per-memory BCE between the student's inclusion probabilities and the teacher's final set, per B.
3. **Value head.** Huber regression of V̂(S) on Ĵ_T(S) for all traced sets.
4. **Risk head.** BCE of ρ̂(S) on the teacher's imagined failure fraction of S (explicit catastrophe signal).
5. **On-policy refinement (DAgger with an imagined expert).** Roll out the student on training boards; at each of its own
   states S label every expansion with Q_T(S, ·) using the same frozen belief samples (one expansion ≈ 30 sets × 32 boards
   ≈ 0.3 s; ≈ 3–4 s per instance). Add these states to loss 1. Rounds ∈ {0, 1, 2} chosen on validation.

Total L = L₁ + 0.5 L₂ + 0.5 L₃ + 0.5 L₄ (weights fixed now, not tuned).

## 6. How this design addresses each earlier failure

| Earlier failure | Cause found | Stage-3 counter-measure |
|---|---|---|
| C3: utility labels noisy, manager learned almost nothing (Spearman 0.06) | Banzhaf true-return labels dominated by rare catastrophic games; features lacked what is still true | labels are imagined returns averaged over 32 belief samples (smooth, dense); belief features p_current(m) give the network what C3 lacked |
| C3: validity labels did not help | validity is privileged and stale memories are not simply harmful | no validity labels; only the observable learned belief |
| C4: structural relevance misled the DPT in short histories | structure without knowing what is still true | structure is weighted by belief (p_current) and by where the DPT will go (visitation) |
| C5 step 0a: imitation + STOP stopped too early (2.2 memories) | irreversible STOP decision learned offline | decode-then-truncate: stopping = choosing the best complete prefix by value; on-policy states |
| C5 DAgger round 2: better imitation, worse return | one-step myopic expert ignored rare catastrophes | multi-step teacher (beam) + listwise targets over imagined returns that include catastrophic samples + explicit risk head |
| C5: unstable across seeds | small data, hard targets | ≈ 6 M soft targets; 3 training seeds; **primary = fixed ensemble of the 3 seeds (logit average)**, individual seeds reported |
| Teacher test: imagination limited by belief | wrong board belief | teacher uses the learned belief that was confirmed in Stage 2 |
| Model selection by imitation accuracy | accuracy ≠ return | every choice made by **true return on validation boards** |

## 7. Training strategy and compute (4 CPU cores; no GPU needed)

| Step | Work | Estimated CPU time |
|---|---|---|
| T1 | teacher traces on 3,000 training boards | ≈ 2.4 h |
| T2 | offline training, 3 seeds (AdamW, ≈ 10k steps, batch of traced states) | ≈ 1 h |
| T3 | DAgger rounds 1–2 (1,500 instances each) + retraining | ≈ 1.5 h |
| V | validation: 100 boards × 15 conditions — teacher, comparators, all student variants and ablations | ≈ 1.5 h |
| X0 | test, DPT seed 0 (primary): teacher + comparators + student + greedy oracle | ≈ 2.5 h |
| X12 | test, DPT seeds 1–2 (transfer) | ≈ 4 h |
| | **total** | **≈ 13 h** (two Kaggle sessions; every phase resumable) |

**Validation choices (pre-listed, nothing else is tuned):** τ ∈ {0.5, 1, 2}; DAgger rounds ∈ {0, 1, 2}; decoding ∈
{decode-then-truncate, STOP head}; κ ∈ {0, 5, 20}; checkpoint (every 1,000 steps). Criterion: mean true return on
validation boards (ties → lower failure rate → smaller set).

## 8. Data separation and leakage prevention

* **Board seeds** (layouts + 50,000), disjoint from every earlier range (checked in code; highest earlier range ends at
  4,450,099; quick seeds 9,xxx,xxx): training 5,000,000–5,002,999; validation 5,100,000–5,100,099;
  test 5,200,000–5,200,099; quick 9,500,000+.
* **Training and DAgger** use training boards only; **all selection** uses validation boards only; **test boards are
  evaluated once**, after the pre-registration is committed, with every choice frozen (file hashes recorded).
* **Observability:** student inputs are computed from H, B and frozen networks only. A unit test (as for the earlier
  heuristics) changes the true board / regime labels / slip level while keeping H fixed and asserts identical student
  outputs. True boards are used only to compute evaluation returns.
* **Frozen components:** DPT checkpoints and the belief network are SHA-256 checked; the Stage-2 teacher code is reused
  read-only; new code lives in new modules/scripts.
* The belief network was trained on Stage-0 training boards (4,000,000+), disjoint from all Stage-3 boards.

## 9. Evaluation

**Instances.** Test: 100 boards × 5 settings × 3 slips × B ∈ {8, 16}; DPT seed 0 primary; seeds 1–2 secondary
(the student is trained with DPT seed 0 only, so seeds 1–2 test transfer to other DPT instances). Unit: board.

**Methods compared.** Student (ensemble, decode-then-truncate unless validation says otherwise); teacher T-L-fact;
**T-L-fact-lite** (engineering speed-up: 8 belief samples, beam width 1 — the bar a learned student must beat to be worth
it); point IMAGINE; Bayesian IMAGINE; best fixed rule; privileged greedy oracle (upper bound only).

**Metrics.** Mean and median true return, failure rate, set size, wall-clock per decision (single core, median and
95th percentile, measured on the same machine), retained gain = [J(student) − J(point)] / [J(teacher) − J(point)],
agreement with the teacher's set (Jaccard), value-head calibration.

**Primary decision (DPT seed 0; intersection–union test, so all four must hold; no multiplicity correction needed):**
* **P1** student − point IMAGINE > 0 (95 % board-bootstrap CI lower bound > 0);
* **P2** return non-inferiority to the teacher: student − teacher 95 % CI lower bound > **−1.0 move**
  (≈ 25 % of the teacher's gain over point IMAGINE);
* **P3** failure non-inferiority to the teacher: upper 95 % CI of the failure-rate difference ≤ **+1 percentage point**;
* **P4** speed: median decision time ≥ **50×** faster than the teacher.
All four → **CONFIRMED**; otherwise **NOT CONFIRMED** (each criterion reported).

**Secondary (Holm):** student − best fixed rule; student − Bayesian IMAGINE; student − T-L-fact-lite; P1–P3 on DPT
seeds 1 and 2. **Descriptive:** retained gain with CI, original vs short histories, B = 8 vs 16, per slip, medians.

**Validation gate (before test boards are touched):** the ensemble must satisfy, on validation boards, student − point
IMAGINE > 0 and retained gain ≥ 0.5. If not, Stage 3 stops with a documented NO-GO and the test boards stay untouched.

**Ablations (validation boards; exploratory):** (a) no belief inputs (memory tokens only — does the learned belief
enable direct learning?); (b) no listwise return-aware loss (set imitation only); (c) no DAgger; (d) STOP head instead of
decode-then-truncate; (e) no risk head; (f) no visitation feature; (g) pointwise scorer (no autoregression);
(h) no graph bias.

## 10. Reproducibility

* New files only: `src/boardmem/dlmm.py` (features, model, decoding), `src/boardmem/teacher_trace.py`,
  `scripts/c_dlmm_stage3.py` (phases T1 → X12, resumable shards and checkpoints), tests, `C_DLMM_STAGE3.md`.
* Kaggle: `08_experiment_c_stage3_dlmm.ipynb` in the reproduction package — same setup/integrity/resume conventions
  as notebooks 01–07; Quick mode (reserved seeds, ≈ 15 min) and Full mode (CPU, two sessions); reference outputs added
  after the run.

## 11. Risks

* Learned selectors failed five times; the counter-measures above target the identified causes but success is not
  assured. A NO-GO is reported as such, and the ablations still show *where* the difficulty lies.
* The DPT-visitation feature costs ≈ 25 ms; if P4 were at risk, the no-visitation ablation shows its value.
* The student may match the teacher's mean but not its tail (failures); P3 is therefore part of the primary rule.

## 12. Decisions requested
1. Approve the architecture (belief features + graph-biased encoder + pointer decoder with value/risk heads).
2. Approve the primary rule: P1–P4 with margins −1.0 move, +1 pp failures, ≥ 50× speed.
3. Approve training on DPT seed 0 only, with seeds 1–2 as transfer tests.
4. Approve the compute plan (≈ 13 h CPU, two Kaggle sessions) and the validation gate.
