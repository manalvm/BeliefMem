# BeliefMem: Learned Belief-Guided Memory Selection for Non-Stationary In-Context Reinforcement Learning

**Research proposal — version 2.1 (28 November 2026; v2.0 of 24 November extended with Stage 3)**
**Student:** [name] · **Supervisor:** [name] · **Programme / course:** [to fill in]
**Method:** BeliefMem · **Benchmark:** BoardMem · **Code and data:** local git repository `boardmem` (commits cited below)

> **How to read this document.** Every number in §5 comes from a saved result file of this project; nothing is
> estimated or projected. Each result carries its status: **[CONFIRMATORY]** = protocol and decision rule committed
> to git *before* the run, evaluated once on untouched boards; **[VALIDATION]** = gate on validation boards;
> **[EXPLORATORY]** = not pre-registered or run after a failed gate (hypothesis-generating only). Negative results
> are reported in full and were never rerun or redefined. The earlier version (v1.1, `RESEARCH_PROPOSAL.md`) is kept
> unchanged as the record of the original plan.

---

## Abstract

In-context reinforcement learning (ICRL) agents such as the Decision-Pretrained Transformer (DPT) adapt without weight
updates by conditioning on stored interactions. At deployment the context is budgeted, and when the environment changes
without warning some stored interactions become misleading. Which interactions a *frozen* agent should keep is usually
decided by heuristics. We study this problem on BoardMem, a controllable Snakes-and-Ladders benchmark with action
slips and hidden layout changes, where the exact value of any memory set for a frozen DPT can be computed. Our
preliminary work establishes that (i) the frozen DPT genuinely uses its memory, (ii) the best memory sets are far
better than the best heuristic (normalised gap ρ = 0.24–1.55 across 45 configurations), yet (iii) five families of
learned memory managers trained from oracle signals (utility regression, validity supervision, structure features,
decision imitation, DAgger) did not beat the best heuristic. A pre-registered diagnosis showed why: about 4.1 moves of
return are lost not to the selection procedure but to a wrong **belief about the current board**. We therefore propose
**learned belief-guided memory selection**: a small transformer, trained on simulated histories, infers the current
layout from the agent's own stale history; memory sets are then chosen by imagined evaluation of the frozen DPT on
boards sampled from this learned belief. In a pre-registered confirmatory study (100 new boards × 30 conditions,
3 DPT seeds) it improved the true return over the strongest existing method by **+4.03 moves [95% CI 2.78, 5.34]**
and cut catastrophic failures from 4.3% to 1.3%; replacing only the belief (same search) accounts for +2.09 [1.22,
2.99] of that gain. A separate confirmatory study (1,200 boards) found that a non-learned Bayesian belief gives a much
smaller gain (+0.43 [0.20, 0.67]); on further new boards the same method again beat point IMAGINE by +3.9 / +3.4 / +2.7
moves (DPT seeds 0 / 1 / 2). Finally, a pre-registered attempt to distil the method into a fast **direct learned memory
manager** (Stage 3) produced a student **310× faster** than the search that beats point IMAGINE (+1.60 [0.21, 3.02]) but
keeps only about 41 % of its gain (−2.31 [−3.43, −1.32] vs the teacher), so its pre-registered criteria were **not met**.
A diagnostic traced the shortfall to rare catastrophic memory choices caused by the student's value errors on sets the
teacher never evaluated. The proposed next stage targets exactly this failure: catastrophe-aware distillation plus a
calibrated safety net that hands only risky decisions to the slower search.

---

## 1. Introduction and motivation

1. **ICRL with frozen models.** Algorithm Distillation [R1] and the Decision-Pretrained Transformer (DPT) [R2] show that
   a sequence model pretrained on interaction data can improve at test time purely by reading a context of past
   transitions. Whatever the agent "knows" about the current task is therefore *in its memory*.
2. **Budgets.** Contexts are limited; retrieval [R5], compression [R6, R7] and history filtering [R4] are responses.
   For LLM-based ICRL agents, downstream-aware context selection orders deletions by their estimated effect [R3].
3. **Non-stationarity.** After an unannounced change, previously correct evidence becomes wrong. A recent survey frames
   non-stationary ICRL as a context-management problem and names stale-context imitation and over-forgetting as open
   failure modes [R8]; continual-ICRL work reports that non-stationary pretraining matters [R9]. LLM-agent research has
   active work on stale-memory detection and validity-aware retrieval [R12–R15].
4. **The gap this project addresses.** We did not find (search limits in §3) a study that (a) measures how far
   budgeted memory selection for a frozen ICRL model is from the best achievable memory set, (b) shows *why*
   learned managers fail to close that gap, and (c) closes a substantial part of it with a learned component evaluated
   under pre-registered tests.

## 2. Problem setting and notation

* **Environment.** Board with N = 30 squares, 3 snakes and 3 ladders, start 1, goal N. The agent chooses a die value
  a ∈ {1..6}; with probability p the executed value is a ± 1 (p/2 each), p ∈ {0, 0.1, 0.2}. Moves use the unmodified
  `smart_dice` transition rules. Reward −1 per non-terminal move, 0 at the goal, horizon 4N = 120; the return J is
  minus the expected number of moves (closer to 0 is better). A game that reaches J ≤ −60 is counted as a
  **catastrophic failure** (in practice almost always an absorbing snake loop).
* **Histories with hidden change.** The agent has observed |H| = 32 transitions (s, a, s′, age). Five settings:
  S1 (stationary), S1-NS (A→B), S1-REC (A→B→A), and two short-history variants S1-NS-short / S1-REC-short in which the
  current layout supplies only the last 4 of the 32 transitions. Regime boundaries are never observed.
* **Frozen agent.** A DPT π_φ(a | s, M) pretrained on simulated boards (set-structured memory encoder; three
  stationary seeds and three non-stationary seeds trained, 20,000 steps each). φ is never updated after pretraining.
* **Memory selection.** Choose M ⊆ H with |M| ≤ B, B ∈ {8, 16}. Value of a memory set on the current board θ:
  J_θ(M) = E[return of π_φ(·|·, M) under θ], computed **exactly** by propagating the state distribution (the frozen
  agent with fixed memory is a stationary policy; validated against 4,000-episode simulation).
* **Oracle and gap.** M* = best set found by exhaustive search (small cases) or greedy/beam search (otherwise; a lower
  bound on the optimum). h* = best heuristic chosen on validation boards. Normalised gap
  ρ = [J(M*) − J(h*)] / [J(M*) − J̄_random]; gap closed by method m: κ_m = [J(m) − J(h*)] / [J(M*) − J(h*)].
* **Observability rule.** Deployable methods may use only the history and public facts (N, 3 snakes, 3 ladders).
  True boards, regime labels, change times and slip levels are used only for training labels, privileged upper bounds
  and evaluation.

## 3. Related work (status of verification stated)

Searches covered 2023–2026 work on ICRL, context selection and compression, learned memory management, data valuation
and non-stationary ICRL. **Full texts of several arXiv/OpenReview papers could not be opened from the development
environment; statements marked [abs] rest on abstracts and indexed metadata only** and must be checked against the full
papers before submission.

| ID | Work | Status | Relation to this project |
|---|---|---|---|
| R1 | Laskin et al., *In-context RL with Algorithm Distillation*, arXiv:2210.14215 | meta | ICRL backbone family |
| R2 | Lee et al., *Supervised Pretraining Can Learn In-Context RL* (DPT), NeurIPS 2023 | meta, abs | Our frozen backbone; DPT ≈ posterior sampling |
| R3 | Li, Zhang, Chandra, *Downstream-Aware Context Selection for Online ICRL*, arXiv:2609.33166 | abs | Closest selection work (LLM agents, single-removal effects); our "removal_effect" heuristic is inspired by it |
| R4 | *Filtering Learning Histories Enhances ICRL*, arXiv:2505.15143 | abs | Filtering of training histories (reported +4.2% for DPT) |
| R5 | Schmied et al., *Retrieval-Augmented Decision Transformer*, arXiv:2410.07071 | meta, abs | Retrieval as an alternative to selection |
| R6, R7 | Recurrent AD (arXiv:2609.35333); provable context compression for ICRL (arXiv:2610.20004) | abs | Compression alternatives |
| R8 | *In-Context RL under Non-Stationarity: A Survey*, arXiv:2607.11906 | abs | Names stale imitation / over-forgetting; motivates our setting |
| R9 | *Towards Unpredictable Worlds: Continual ICRL in Non-Stationary Environments*, OpenReview h8OJb8YGNa | abs | Non-stationary pretraining; we trained such DPTs as well |
| R11 | *Memory-R1*, arXiv:2508.19828 | meta, abs | RL-trained memory manager for LLM agents |
| R12–R15 | STALE (2605.06527), PACMI (2610.05732), TEPA (2608.07429), validity-aware retrieval (2609.30289) | abs | Stale-memory handling for LLM agents |
| R16–R18 | Data Shapley (ICML 2019), Data Banzhaf (AISTATS 2023), Datamodels (ICML 2022) | meta | Basis of our utility labels (C3) |
| R21 | Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021 | meta | Statistical reporting practice |
| R23 | *Robust ICRL under Reward Poisoning* (AT-DPT), arXiv:2506.06891 | meta, abs | Corrupted context handled by retraining; we keep the model frozen |
| R26 | *SPICE: ICRL through Bayesian fusion of context and value prior*, arXiv:2601.03015 | abs | Bayesian weighting of context transitions |

**Classical ingredients used without novelty claims:** amortised / neural posterior estimation from simulators;
Bayesian inference with change-robust likelihoods; Metropolis–Hastings sampling; model-based policy evaluation on
sampled models ("imagination"); beam search; DAgger-style imitation; paired board-level bootstrap and Holm correction.

## 4. Research questions and hypotheses

* **RQ1 — Is memory selection worth learning?** How large is the gap between the best memory set and the best
  heuristic for a frozen DPT? *(answered, §5.2)*
* **RQ2 — Why do learned managers fail?** Is the bottleneck the training signal, the selection procedure, or the
  agent's knowledge of the current environment? *(answered, §5.4–5.6)*
* **RQ3 — Does a learned belief about the current environment improve memory selection, and why?** *(answered for
  the search-based method, §5.7)*
* **RQ4 — Can the benefit be delivered by a fast learned selection policy, and how far does it generalise?**
  *(proposed work, §7)*

Hypotheses for the proposed work are stated with their decision rules in §7.

## 5. Preliminary results

All results use the frozen stationary DPT (seed 0 unless stated), N = 30, |H| = 32, board-level analysis (each board's
mean over its conditions), paired board bootstrap (10,000 resamples) and, for families of tests, Holm correction.
Every study used board seeds disjoint from all earlier studies (checked in code).

### 5.1 The frozen DPT uses its memory (gate G2) — [VALIDATION, passed]
Six DPTs (3 stationary + 3 non-stationary seeds) passed all 18 checks (6 models × 3 slip levels). Stationary seed 0,
100 test boards:

| slip p | optimal | **DPT with its own memory** | no memory | memory from another board |
|---|---|---|---|---|
| 0.0 | −2.16 | **−3.82** | −23.54 | −36.67 |
| 0.1 | −2.39 | **−3.46** | −10.08 | −13.87 |
| 0.2 | −2.65 | **−3.99** | −8.44 | −8.33 |

Memory from a different board is worse than none, so the DPT reads what its memories say. Return improves with the
number of memories (p = 0: −23.5 with 0 → −11.6 with 16).

### 5.2 Memory selection matters: a large oracle gap (C1) — [VALIDATION]
With the DPT, the normalised gap ρ was **0.24–1.55** in all 45 configurations (gate passed everywhere; 50 test boards
per configuration; the heuristic chosen on validation boards). ρ > 1 means the validation-chosen heuristic was worse than
random on test boards. A second agent (a hand-built Bayesian planner, 100 boards) gave ρ ≈ 0.2–0.99 in 48 of 54 cases;
the 6 exceptions (mainly p = 0, large B) are reported. The gap is largest after changes (ρ often 0.5–0.9).
*Limits:* above B = 4 the oracle is a greedy/beam search, so ρ is a lower bound; on exhaustively solvable cases greedy
found the exact optimum 63–93% of the time.

### 5.3 Staleness is not the whole story (C2, H2c) — [VALIDATION]
* With the DPT, stale memories were harmful in 37–62% (S1-NS) and 45–58% (S1-REC) of cases, but **helpful in 22–47%**;
  memories that were still valid were harmful in 23–49%.
* Recency rules keep almost no stale memories and lose by choosing poorly among valid ones; jump-priority loses mostly
  to stale memories (40–84% of its gap after changes); in A→B→A, forgotten old-board memories were worth 0.2–10.8 moves
  when the old board returned.
* **Implication:** "is this memory still valid?" is not sufficient; usefulness depends on the memory set and the agent.

### 5.4 Five learned managers did not beat the best heuristic — [CONFIRMATORY for C3; VALIDATION / EXPLORATORY otherwise]

| Attempt | What was learned | Main result |
|---|---|---|
| **C3** (pre-registered; 1,750 labelled boards, 31 managers, 100 test boards) | per-memory signed utility (U), + validity auxiliary (UV), validity only (V) | All κ < 0. B = 8: best heuristic −7.67; U(400 boards) −8.15, κ −0.10 [−0.41, 0.12]; UV −8.92; V −9.70; oracle −2.86. Primary contrast UV − U at 100 boards: −0.02 [−0.19, 0.15] → **validity supervision did not help** |
| **C4** (validation pilot) | structure-aware set selection | Failed its gate (return CI [−1.32, 2.68]); in short histories, structural relevance actively misled the DPT |
| **C5 step 0a/0a+** | imitation of an exact one-step expert, with a STOP action | +0.096 [0.019, 0.174] decisive-state accuracy (below the pre-stated +0.10 bar); stopping like the oracle **hurt** returns (−5.12 [−8.74, −2.14] vs best tuned rule) |
| **C5 DAgger** (exploratory, 2 rounds) | on-policy imitation | Round 1 fixed early stopping (+3.85 [0.79, 7.32]) but stayed below the best rule (−1.70 [−4.32, 0.28]); round 2 imitated better yet returned worse (−3.26 [−6.93, −0.12] vs best rule) |
| **Learned selector** (exploratory) | linear selector over candidate sets | Added nothing over imagined evaluation (−0.26 [−0.41, −0.13]) |

Diagnostics behind these failures: utility labels are noisy (split-half Spearman 0.46) and dominated by rare
catastrophic games; the C3 utility head learned almost nothing from them (Spearman 0.06), although logistic regression
on the same features reaches AUC 0.76; and one-step imitation targets ignore the rare failures that dominate the mean.

### 5.5 Model-based selection by imagination helps a little
* **Point IMAGINE** (exploratory, then replicated on two fresh splits): rebuild the board from the history ("newest
  observation wins"), evaluate each candidate memory set by the frozen DPT's return on that imagined board, keep the
  best (fallback to the default rule if the predicted gain is < 2 moves). Gain over the best rule: +0.43 [0.11, 0.84]
  (validation gate), +0.40 [0.11, 0.74] (test).
* **Bayesian IMAGINE** (posterior over boards, change-aware weights, estimated slip): passed its validation gate
  (+0.96 [0.32, 1.62] over point IMAGINE) but **failed its pre-registered test** (+0.07 [−0.67, 0.86], 100 boards;
  likely winner's curse plus low power).
* **Experiment A — confirmatory study of Bayesian IMAGINE** [CONFIRMATORY; 1,200 new boards × 30 conditions, 3 DPT
  seeds; Kaggle run of commit `9ac3cc7`, pre-registration SHA-256 `8e65e29b…00f1`, 587 minutes, all tests passed]:

| Pre-registered test (DPT seed 0 unless stated) | Estimate [95% CI] |
|---|---|
| **H1 Bayesian − point IMAGINE** | **+0.43 [0.20, 0.67]**, p ≈ 0.0002 → "meaningful improvement" by the pre-registered table (estimate ≥ SESOI 0.3; the CI does not exclude effects below 0.3) |
| H2 Bayesian − best fixed rule | +0.69 [0.44, 0.93] |
| H3 point − best fixed rule | +0.25 [0.18, 0.34] |
| H4 failure-rate difference | −0.38 pp [−0.58, −0.18] |
| H5 difference of medians | **−0.54 [−0.56, −0.44]** (Bayesian is *worse* on the typical game) |
| H6a / H6b DPT seeds 1 / 2 | +0.68 [0.44, 0.92] / +0.53 [0.30, 0.76] |
| H7 short histories | +0.43 [0.02, 0.83], p = 0.044 |
| Meta-analysis, Study 1 + Study 2 | +0.40 [0.18, 0.63] |

Bayesian IMAGINE is better on only 47.5% of boards (median per-board difference ≈ 0): the whole mean gain comes from
fewer catastrophic loops, 80–85% of which occur at p = 0. On failed games the imagined return was ≈ 108–111 moves too
optimistic. Exploratory ablations: the change-aware weighting adds nothing (τ = 16 vs ∞: +0.01 [−0.15, 0.17]).
*Bayesian IMAGINE is a model-based selector; nothing in it is learned.*

### 5.6 Diagnosis: the bottleneck is the belief, not the selection — [CONFIRMATORY, NO-GO]
Pre-registered teacher test (60 new boards): beam search over the whole history scored by imagined returns under the
legacy posterior did **not** beat point IMAGINE (+0.25 [−1.38, 1.82]); a tail-risk (CVaR) version neither
(−0.05 [−1.70, 1.62]). The same search scored on the *true* board reaches −2.72 instead of −6.83 on the imagined one:
**≈ 4.1 moves are lost to a wrong belief about the current board**, not to the search. This redirected the project
from "learn a better selector" to "learn a better belief".

### 5.7 A learned belief model (Experiment C)

**Model.** A transformer (d = 64, 2 set-encoder layers over the 32 memory tokens, 2 decoder layers with 28
square-query tokens; ≈ 0.2 M parameters, CPU) outputs, for every interior square, a distribution over its current
destination. Inputs are observable only (s, a, s′, intended square, age, off-target / overshoot / contradiction flags).
Trained by per-square cross-entropy on 60,000 simulated histories with the true current board as label (training seeds
only). Variant and checkpoint chosen on validation NLL (pure variant, step 6,000, val NLL 0.822). Frozen thereafter
(SHA-256 `07ec22a4…7058`).

**Stage 0 — belief quality [CONFIRMATORY, NO-GO]** (100 untouched test boards). The learned belief was the most
accurate (per-square NLL 0.861 vs 1.035 for the best non-learned Bayesian belief with exact layout constraints, 1.050
for the legacy posterior, 1.185 for point reconstruction), and the learning effect was significant within the
factorial design, while layout constraints had a negligible effect. But the primary rule — lower candidate-ranking
regret than *both* Bayesian baselines with Holm p < 0.05 — was **not met** (vs layout-valid Bayes +0.48 [−0.07, 1.07],
Holm p = 0.095; vs factorized Bayes +0.80 [0.08, 1.52], Holm p = 0.056).

**Stage 1 — learned belief + imagined search [EXPLORATORY]** (run at the student's request despite the Stage-0 NO-GO;
60 new boards). Promising by its exploratory rule: T-L-fact − point IMAGINE +2.79 [1.63, 4.04]; T-L-fact − T-legacy
+2.29 [0.97, 3.75]; failures 0.8% vs 3.1%.

**Stage 2 — confirmatory test of the unchanged method [CONFIRMATORY, CONFIRMED]** (protocol `C_BELIEF_STAGE2.md`,
commit `78b2531`, committed before running; 100 new boards, seeds 4,400,000–4,400,099; 5 settings × 3 slip levels ×
B ∈ {8, 16}; DPT seeds 0 (primary), 1, 2; 4,500 jobs). Method **T-L-fact**: sample 32 boards from the learned
per-square marginals, estimate the slip from the history, and run a width-4 beam search over all 32 memories for the
set (size ≤ B) with the highest mean imagined return of the frozen DPT.

| DPT seed 0 | Mean J | Median J | Failure rate | imagined − true |
|---|---|---|---|---|
| privileged greedy oracle (upper bound) | −2.89 | −3.00 | 0.1% | – |
| **T-L-fact (learned belief + search)** | **−5.38** | −3.34 | **1.3%** | **0.93** |
| T-legacy (same search, non-learned belief) | −7.47 | −4.00 | 2.6% | 3.52 |
| Bayesian IMAGINE | −8.43 | −3.64 | 3.4% | 2.52 |
| point IMAGINE | −9.41 | −3.40 | 4.3% | 6.43 |
| best fixed rule | −9.62 | −3.40 | 4.5% | – |

| Pre-registered test | Estimate [95% CI] | Result |
|---|---|---|
| **H1** T-L-fact − point IMAGINE (seed 0) + failure non-inferiority (margin +1 pp) | **+4.03 [2.78, 5.34]**, p ≈ 0.0002; failure difference −3.1 pp [−4.2, −2.0] | **CONFIRMED** |
| H2 T-L-fact − T-legacy (mechanism: belief only) | +2.09 [1.22, 2.99], Holm p ≈ 0.0006 | supported |
| H3 T-L-fact − best fixed rule | +4.24 [2.92, 5.65] | supported |
| H4 T-L-fact − Bayesian IMAGINE | +3.05 [2.07, 4.11] | supported |
| Replication, DPT seed 1 / seed 2 | +3.90 [2.57, 5.32] / +4.04 [2.67, 5.51], Holm p ≈ 0.0004 | replicates |
| Pooled over 3 seeds (descriptive) | +3.99 [2.76, 5.31] | – |

Descriptive: T-L-fact is better than point IMAGINE on 66–74% of boards (per seed); the median per-board gain
(+0.75 to +1.17) is well below the mean (≈ +4), so a large part of the gain comes from avoiding catastrophic choices;
gains are larger with short histories (+5.06 vs +3.35, seed 0) and similar at B = 8 and 16; the method closes 46% of
the gap between T-legacy and the privileged oracle; it costs ≈ 11.7 CPU-seconds per decision vs < 1 s for the
comparators.

### 5.8 Stage 3: a direct learned memory manager — [CONFIRMATORY, run on Kaggle; NOT CONFIRMED]
Protocol `C_DLMM_STAGE3.md` (committed before any Stage-3 validation/test board; design `C_DLMM_STAGE3_DESIGN.md`).
The student (≈ 0.24 M parameters) reads the history and the frozen belief and outputs the memory set directly. It was
trained on 3,000 training boards (5,000,000+) with the Stage-2 teacher's full beam traces (≈ 1,400 imagined set values
per board), listwise return-aware distillation, two DAgger rounds and a 3-seed ensemble; the encoder (graph-biased
transformer vs GNN), τ, decoding and κ were chosen on 100 validation boards; the validation gate passed (retained gain 0.54).
Test: 100 new boards (5,200,000+) × 30 conditions, DPT seeds 0 (primary), 1, 2.

| DPT seed 0 | Mean J | Median | Failures | Median s / decision |
|---|---|---|---|---|
| teacher T-L-fact (belief + search) | −5.77 | −3.55 | 1.4 % | 32.2 |
| T-L-fact-lite (8 samples, greedy) | −6.90 | −3.98 | 2.2 % | 6.1 |
| **student (direct learned manager)** | **−8.07** | −4.00 | 3.0 % | **0.10** |
| Bayesian IMAGINE | −8.93 | −4.00 | 3.7 % | < 1 |
| point IMAGINE | −9.67 | −3.96 | 4.5 % | < 1 |
| best fixed rule | −9.68 | −3.97 | 4.5 % | – |

| Pre-registered criterion (seed 0) | Estimate [95 % CI] | Met? |
|---|---|---|
| P1 student − point IMAGINE > 0 | +1.60 [0.21, 3.02] | yes |
| P2 student − teacher > −1 move | −2.31 [−3.43, −1.32] | **no** |
| P3 failure increase ≤ +1 pp | +1.6 pp [0.7, 2.5] | **no** |
| P4 ≥ 50× faster | 310× | yes |

**Verdict: NOT CONFIRMED.** Secondary: student − best fixed rule +1.61 (Holm p 0.05); − Bayesian IMAGINE +0.85 (n.s.);
− lite −1.18 (lite better, ≈ 60× slower). DPT seeds 1–2: same direction, gain over point IMAGINE not significant.
Ablations (validation, exploratory): removing listwise distillation (−9.50) or set-level selection (pointwise −8.80),
the belief inputs (−8.03) or the visitation feature (−8.12) hurt relative to the base (−7.80); the risk head and the graph
bias did not help. *Descriptive replication of the main claim:* on these new test boards the teacher beat point IMAGINE by
+3.9 / +3.4 / +2.7 (seeds 0 / 1 / 2).

### 5.9 Why the student falls short — [EXPLORATORY]
* **Stage 3b (student + verify, 50 new boards 5,400,000+; protocol `C_DLMM_HYBRID_EXPLORE.md`):** an imagined check of
  the student's own candidate sets added only +0.07; rule outcome *not promising*.
* **The gap is driven by rare catastrophes.** Stage-3 test: per-board student − teacher mean −2.31 but **median −0.29**;
  66 of 3,000 instances where the student fails and the teacher does not (19 the other way), 83 % at slip p = 0.
* **Root-cause diagnostic (40 development boards, never validation/test):** in 82 % of student-only catastrophes the
  teacher's imagination rates the teacher's set ≥ 2 moves better (imagined −15.0 vs −5.5), yet the student predicts the
  opposite (−8.5 vs −9.5; 11 of 11 cases); 7 of 11 catastrophic sets are full-budget sets absent from the teacher's
  traces, where the student's value is ≈ 10 moves too optimistic. The value loss (Huber) discounted exactly these large
  errors. Imagining only the chosen set detects the catastrophes (AUC 0.83).

### 5.10 What the preliminary results show together
1. **The headroom is real** (C1): good memory sets are worth several moves; heuristics leave most of it unclaimed.
2. **Learning to select directly from oracle signals failed five times** (C3–C5), for identified reasons: noisy,
   failure-dominated labels and myopic imitation targets.
3. **Imagined evaluation is the right selection principle, but only as good as the belief behind it** (teacher test:
   ≈ 4.1 moves lost to belief error).
4. **A learned belief is what makes it work.** Holding the search fixed, swapping the legacy belief for the learned
   one cuts the optimism of the imagined score of the chosen set (imagined − true: 3.5 → 0.9) and raises the true
   return by +2.1 moves (H2). Across procedures that differ in how they search, the two are not strictly in the same
   order (Bayesian IMAGINE: error 2.5 but return below T-legacy, error 3.5), so the claim rests on the controlled H2
   comparison. Together with the small Bayesian gain of Experiment A (+0.43), this supports: **better belief → more
   accurate imagination → fewer catastrophic memory choices**.
5. **Distillation into a fast direct manager works on typical boards but not yet on the tail** (Stage 3): 310× faster,
   better than the earlier methods, median close to the teacher, but rare catastrophic choices keep it ≈ 2.3 moves behind
   on the mean. The reason is identified (value extrapolation off the teacher's traces; a loss that ignored the tail).

## 6. Proposed method: Learned Belief-Guided Memory Selection (LBMS)

Given the history H and budget B:
1. **Belief.** q_φ(b | H) = ∏ₓ q_φ(bₓ | H): per-square destination distributions from the frozen belief network.
2. **Imagination.** Draw K = 32 boards b⁽ᵏ⁾ ~ q_φ; build kernels with the history-estimated slip p̂.
3. **Evaluation.** For a candidate set M, Ĵ(M) = (1/K) Σₖ J_{b⁽ᵏ⁾}(M) — the frozen DPT's exact return on each imagined
   board.
4. **Selection.** Width-4 beam search over subsets of H of size 1..B; return the best set of size ≤ B.

Only observable information is used. The belief is learned; steps 2–4 are planning. **The current method is
therefore a model-based memory manager with a learned belief module, not a learned selection policy.** Stage 3
(§5.8) built the learned selection policy; §7 proposes how to make it as reliable as the search.

## 7. Proposed work

### WP1 — Stage 4: catastrophe-aware direct manager with a calibrated safety net [PLANNED; design `C_DLMM_STAGE4_DESIGN.md`, needs approval]
* **C — fix the cause in training** (same architecture and inputs): tail-aware value loss (MSE + quantiles instead of
  Huber), **expected-regret** listwise loss (cost-sensitive imitation, cf. AggreVaTe), **hard-negative mining** of
  high-regret / high-failure sets, **decision-level DAgger** on the student's own final sets, and superset examples that
  cover the full-budget region the teacher never evaluated.
* **E — calibrated safety net:** imagine only the chosen set (8 samples, ≈ 40 ms) together with the student's risk and
  ensemble disagreement; flagged decisions (budget ≤ 15 %, threshold by conformal risk control on validation) go to the
  lite teacher. Diagnostic simulation (exploratory): escalating 12 % of decisions brought the catastrophe rate to the
  teacher's level.
* **Test:** fresh validation (5,500,000+) and test boards (5,600,000+; 150 boards). Primary (all must hold): failures
  ≤ teacher + 0.5 pp; return ≥ teacher − 1 move; ≥ 20× faster *including* escalations; better than point IMAGINE.
  Ablations isolate C and E and each of their parts.

### WP2 — Generalisation and robustness of LBMS [PLANNED]
* Larger boards (N = 50) and different change schedules; the non-stationary DPT backbones (already trained);
  more slip levels; varying |H| and B.
* Belief-network ablations: inputs (age, contradiction flags), training-set size, calibration.
* Cost–benefit: fewer belief samples, narrower beams, and the accuracy–time trade-off.

### WP3 — Analysis of the mechanism [PLANNED]
* Relate per-instance imagination error to selection regret and to catastrophic loops; test whether improving only
  the squares that matter for the DPT's policy captures most of the gain.

## 8. Methodology and statistical safeguards

* **Pre-registration.** Every confirmatory study commits its protocol, code and decision rule to git before any of its
  boards is evaluated, and records the protocol's SHA-256.
* **Separation of data.** Training, validation and test boards come from disjoint, code-checked seed ranges; every
  study uses fresh boards; no hyper-parameter is chosen on test boards.
* **Unit of analysis.** The board (mean over its conditions); paired board bootstrap (10,000 resamples, fixed seed);
  Holm correction within families; fixed-sequence gatekeeping where pre-specified; equivalence tests via a smallest
  effect size of interest where pre-specified.
* **Reporting.** Means, medians, failure rates, share of boards improved and compute cost are reported for every
  method; privileged oracles are upper bounds only, never comparison claims.
* **Labelling.** Exploratory work is labelled as such and cannot overturn a failed confirmatory test.

## 9. Main research contributions (claims limited to what the evidence supports)

1. **Belief-Guided Memory Selection.** We propose selecting the memories of a frozen in-context RL agent according to
   their expected downstream effect under a *learned belief about which observations are still true* after hidden
   environment changes, rather than by recency, static utility, or raw history. Unlike prior downstream-aware context
   selection [R3], the belief is inferred from the agent's own stale history.
2. **Learned Belief-Conditioned Imagined Search.** We train a belief network that maps the agent's history to a
   distribution over the current board, sample plausible boards from it, and evaluate each candidate memory set by the
   frozen DPT's exact return on these imagined boards; a beam search then selects the memory set (§6).
3. **Confirmatory Evidence and Mechanism.** In a pre-registered study on fresh boards, the method improves the true
   return over the strongest existing method by +4.03 moves [2.78, 5.34] and reduces catastrophic failures from 4.3 % to
   1.3 %. The gain replicates across three DPT seeds and on a further independent board set (descriptive). Holding the
   search fixed, the learned belief alone accounts for +2.09 moves and cuts the optimism of imagined returns from 3.5 to
   0.9 (§5.7, §5.8).
4. **Direct Learned Memory Manager and Failure Analysis.** We distil the imagined search into a direct learned memory
   manager that is 310× faster and outperforms earlier memory-selection methods, but retains only about 41 % of the
   teacher's gain and does not meet its pre-registered reliability criteria. A diagnostic analysis traces the shortfall
   to rare catastrophic selections caused by value errors on memory sets outside the teacher's distribution, which
   motivates catastrophe-aware distillation (§5.8, §5.9, WP1).
5. **Exact-Evaluation Benchmark and Diagnostic Evidence.** We provide BoardMem, a controllable benchmark in which the
   exact value of any memory set for a frozen DPT can be computed. Using it, we show a large gap between heuristic and
   optimal memory selection (C1/C2), document five failed learned-manager designs with their causes (C3–C5), and show
   that imagination-based selection is limited mainly by the agent's belief about the current environment (teacher test).

**Novelty, stated cautiously.** Amortised posterior estimation, model-based evaluation on sampled models and
context selection for ICRL are all established. What appears new — pending full-text checks of R3, R4, R8, R9 — is
learning *what is still true* from a frozen ICRL agent's own stale history and using it to choose that agent's memory,
with exact evaluation and pre-registered tests.

## 10. Limitations and threats to validity

* **Synthetic, small environment** (N = 30, 6 jumps, 32 memories): chosen for exact evaluation, not realism.
* **The fast learned policy is not yet reliable:** the confirmed method uses search (≈ 12–30 CPU-s per decision); the
  direct student is 310× faster but did not meet its pre-registered criteria (rare catastrophic choices).
* **Heavy tails:** results driven by rare catastrophes vary between board sets (student − teacher −2.31 on the Stage-3
  test vs −0.23 on 50 other boards), so larger test sets are planned.
* **Mean vs typical game:** the median gain is much smaller than the mean; both Bayesian and learned beliefs gain
  mostly by avoiding catastrophic loops. Bayesian IMAGINE is slightly *worse* on the median (H5).
* **Path to the confirmed method:** Stage 0 failed its gate and Stage 1 was exploratory; Stage 2 was therefore an
  independent confirmatory test of a method selected after earlier results (a garden-of-forking-paths risk that the
  fresh boards and fixed protocol mitigate but do not remove). In the original design document the distilled policy
  was called "Stage 2"; the confirmatory test of the search took that slot and distillation became WP1.
* **One DPT architecture** (set-structured DPT, three seeds of the same recipe); oracles above B = 4 are approximate.
* **Literature** checked mainly through abstracts (§3).

## 11. Timeline (plan; durations are estimates)

| Phase | Work | Duration |
|---|---|---|
| 1 | Full-text literature check (R3, R4, R8, R9, R23, R26); finalise novelty statement | 1 week |
| 2 | WP1 (Stage 4) design review → pre-registration → training changes + safety net | 2 weeks |
| 3 | WP1 confirmatory test on fresh boards (150 test boards, 3 DPT seeds) | 1 week |
| 4 | WP2 generalisation (N = 50, change schedules, DPT-NS backbone) | 2–3 weeks |
| 5 | WP3 mechanism analysis; writing (workshop paper) | 2–3 weeks |

## 12. Reproducibility

* Code: `boardmem` git repository (environment, exact evaluation, oracles, heuristics, DPT, belief network, all
  experiment scripts); unmodified `smart_dice==1.0.0`; Kaggle bundles with offline wheels.
* Frozen artefacts: DPT checkpoints (SHA-256 verified), belief network `c_belief_net_pure.pt`.
* Protocols: `PREREGISTRATION.md` (Experiment A), `C_TEACHER_TEST.md`, `C_BELIEF_STAGE0.md`, `C_BELIEF_STAGE1.md`,
  `C_BELIEF_STAGE2.md`, `C_DLMM_STAGE3.md` (+ design), `C_DLMM_HYBRID_EXPLORE.md`; Stage-4 design `C_DLMM_STAGE4_DESIGN.md`.
* Kaggle: one reproduction notebook per main experiment (01–08) with a single dataset; **all eight have been run in
  Full mode on Kaggle** (01–03 and the C3 notebook earlier, 04–08 in November 2026); presentation notebook
  `notebooks/BeliefMem_Results_for_Supervisor.ipynb` (+ HTML).
* Results: per-instance rows, reports and summaries for every study; executed notebook
  `notebooks/c_belief_stage2_results.ipynb` re-derives the Stage-2 tests from the saved rows.

## References

Identifiers as in §3; full bibliographic details and verification notes are in `RESEARCH_PROPOSAL.md` (v1.1, §7).
