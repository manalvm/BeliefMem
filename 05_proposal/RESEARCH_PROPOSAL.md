# Research Proposal (v1.1 — for review; no code has been written)

> v1.1 changes: open questions P1–P8 resolved as **recommended decisions** with literature-based reasoning (see `PROJECT_GUIDE.md`, Part 3, decisions T1–T13); related work extended with 2025–2026 papers found in the second literature pass (§7, R23–R29); professor-reward robustness experiment E7 proposed as optional (T13). Recommended decisions become final only when you approve the whole proposal.

# Oracle-Grounded, Validity-Aware Memory Retention for Frozen In-Context RL Agents under Budgets and Hidden Change

**Working short name:** BoardMem
**Target:** workshop paper first (no fixed deadline); quality over speed
**Compute envelope:** Kaggle free tier only (GPU + CPU notebooks)
**Status legend used throughout:**

| Tag | Meaning |
|---|---|
| **[AGREED]** | Decided by you in the clarification round — not changed here |
| **[PROPOSED]** | My recommendation, written into this proposal, **requires your approval** |
| **[HYPOTHESIS]** | A claim that must be tested experimentally; may turn out false |
| **[OPTIONAL]** | Extension; never blocks the core experiments |
| **[VERIFY]** | A factual detail I could not confirm; must be checked in Phase 0 |

---

## 0. Decisions register

### 0.1 Agreed decisions [AGREED]

| # | Decision |
|---|---|
| D1 | Workshop-first, no deadline; Kaggle free tier only |
| D2 | PyTorch for DPT and the manager; NumPy for environment, oracle, non-neural baselines |
| D3 | Separate `boardmem` repository; `smart_dice` preserved (defaults unchanged) as a pinned dependency |
| D4 | Primary objective: goal reaching, −1 per non-terminal move, 0 on reaching the goal. Secondary robustness: the professor's reward table |
| D5 | N=30 primary, N=50 secondary, N=100 optional; counts 3/3, 5/5, 8/8 preserved |
| D6 | Mandatory: dice slips p ∈ {0, 0.1, 0.2}, sudden unannounced changes, recurring regimes A→B→A. Extensions: gradual drift, destination-only changes, announced-change control |
| D7 | S1 = offline memory selection (oracle-gap measurement); S2 = online lifelong adaptation (non-stationarity). All oracle/manager *inputs* causally valid |
| D8 | S1 oracle objective: next-episode expected return (Monte-Carlo when p > 0). S2: adaptation-window objective. Mathematical oracle ≠ its computational approximation |
| D9 | Validity auxiliary target = transition consistency with the current regime; provenance and downstream utility recorded separately; "inconsistent ⇒ harmful" is **not** assumed |
| D10 | Memory = single transition (s, a, r, s′, age); B ∈ {4, 8, 16, 32}; exact enumeration only where tractable; greedy/beam validated against exact |
| D11 | Manager features: handcrafted (board-specific) and backbone-derived, with ablations; transfer not assumed |
| D12 | Go/No-Go: 10% oracle-to-random-gap threshold (provisional practical significance) + paired bootstrap CI on (oracle − best heuristic). A negative non-neural pilot → diagnosis + small DPT feasibility check before a final pivot |
| D13 | Optional extensions, priority order: Dark Room / Key-to-Door transfer → gradual drift → trajectory segments → AD robustness → regret theory |
| D14 | Contributions C1 (oracle gap), C2 (stale imitation vs over-forgetting), C3 (validity supervision for an oracle-distilled signed-utility manager) — **C3 is a hypothesis** |
| D15 | Mandatory comparison set: signed-utility-only, strong heuristics, change detectors, retrieval-based selection, DPT trained on non-stationary contexts |

### 0.2 Proposed additions / changes — now **recommended decisions** (v1.1; reasoning in `PROJECT_GUIDE.md` Part 3, IDs T1–T8 map to P1–P8)

| # | Proposal | Why (short) |
|---|---|---|
| P1 | **Strict retention:** storage budget = context budget = B in S2 (evicted memories are gone). Larger store C > B is an [OPTIONAL] extension | Over-forgetting (C2) is only well-defined if eviction is irreversible; otherwise "retention" collapses into "retrieval" |
| P2 | **Add S1-NS:** offline selection from a *mixed-regime* history (A then B, or A→B→A), evaluated under the current regime | Provides validity and *signed* utility labels at S1 cost; S2 oracles are too expensive to be the main label source on Kaggle |
| P3 | Slip rule: executed die a′ = a + δ, δ ∈ {−1, 0, +1} with P(δ = ±1) = p/2; if a + δ ∉ {1..6} the slip is cancelled (a′ = a). The agent observes only its chosen a | Must be fixed before any oracle is computed; boundary handling otherwise biases dice 1 and 6 |
| P4 | Under the goal-reaching objective, ladder, snake and overshoot moves also cost −1 (they are non-terminal moves). The board-alignment filter is evaluated under the active reward and is therefore vacuous for the primary objective | Consistency of D4 with the course code; avoids silently mixing reward tables |
| P5 | DPT deployment: greedy (argmax) in S1; sampled actions in S2 — **subject to [VERIFY] against the DPT paper/code** | S1 then has deterministic J at p = 0 (cheap exact oracles); S2 needs exploration |
| P6 | DPT architecture follows the published DPT design as closely as Phase 0 confirms (causal transformer over context transitions + query state); memories passed in observation order with an age feature | Faithfulness to the established backbone; deviations become explicit ablations |
| P7 | "Best heuristic" is selected on **validation** boards and evaluated on **test** boards; bootstrap is hierarchical over (backbone seed, board) | Avoids winner's-curse bias and pseudo-replication |
| P8 | Readaptation time is analysed as censored time-to-event data (Kaplan–Meier curves, restricted mean) | "Never recovered" is common; dropping or imputing it biases means |

---

## 1. Abstract

In-context reinforcement learning (ICRL) agents adapt by conditioning a frozen sequence model on past interactions, but deployment-time context is budgeted, and under non-stationary dynamics some stored experiences become wrong. Which experiences a frozen agent should retain is usually decided by heuristics (recency, similarity, deduplication) or, recently, by estimating the downstream effect of removing each item. Whether those choices are close to what is achievable has not, to our knowledge, been measured against an exact optimum. We propose BoardMem, a procedurally generated, controllable benchmark built on a controlled-dice Snakes-and-Ladders environment with stochastic action slips and hidden layout changes, in which (i) the exact best memory subset for a frozen Decision-Pretrained Transformer (DPT) can be computed for small histories, and (ii) the validity of every stored transition with respect to the current dynamics is known to the simulator. We will (C1) measure the gap between the exact memory-selection oracle and strong heuristics across budgets and stochasticity levels; (C2) decompose post-change performance loss into stale-memory imitation and over-forgetting under recurring regimes; and (C3) test the hypothesis that validity supervision, used as an auxiliary task, improves the label efficiency, generalization or adaptation of a memory manager distilled from oracle signed-utility labels. All comparisons use identical frozen backbones and budgets, including a DPT pretrained on non-stationary contexts. The benchmark, oracle labels and negative results are part of the intended contribution.

---

## 2. Background and motivation

1. **ICRL with frozen models.** Algorithm Distillation (AD) trains a causal transformer on learning histories so that it improves in context without weight updates [R1]. The Decision-Pretrained Transformer (DPT) instead predicts an optimal action for a query state given an in-context dataset of interactions, and is linked to posterior sampling [R2]. Both require the relevant evidence to be present in the context window.
2. **Budgets.** Long contexts are expensive; retrieval (RA-DT [R5]), compression (RAD [R6]; theory in [R7]) and history filtering [R4] are responses. For LLM-based ICRL agents, *Downstream-Aware Context Selection* predicts the downstream effect of removing each past interaction to order deletions and set a budget [R3].
3. **Non-stationarity.** When dynamics change, previously correct evidence becomes misleading. A 2026 survey frames non-stationary ICRL as context management and lists stale-context stress tests, validity-aware retrieval and adaptive forgetting as open areas [R8]; a continual-ICRL benchmark reports that non-stationary pretraining is needed for continual adaptation [R9]. In LLM-agent memory, stale-memory detection and validity-aware retrieval are active topics [R12–R15].
4. **What is missing.** We did not find (see §4 for scope of the search) a study that measures how far budgeted memory selection for a *frozen, from-scratch ICRL model* is from the *exact* optimum, nor one that separates stale-memory imitation from over-forgetting with ground-truth validity, nor a test of whether validity labels help a learned retention policy beyond signed utility.

## 3. Problem statement

Given a frozen ICRL policy π_φ, a stream of observed transitions from an environment whose dynamics may change without announcement, and a hard budget of B stored transitions, choose which transitions to retain so that the agent's return is maximized — and quantify how much any selection rule leaves on the table relative to an exact or approximately exact oracle.

## 4. Research gap and novelty assessment

### 4.1 Search scope and limits
Searches covered 2023–2026 ICRL, context selection/compression, learned memory management, data valuation, non-stationary ICRL and stale-memory work. **Full texts of arXiv/OpenReview papers could not be opened from the working environment**; statements about those papers below are based on abstracts and indexed metadata. Phase 0 includes reading the full texts of R3, R4, R5, R8, R9 before any novelty claim is finalized.

### 4.2 What is already established (not claimed as ours)
- Downstream/removal-effect-based context selection for ICRL with LLM agents [R3].
- Selection, retrieval, filtering and compression of context for ICRL [R4–R7].
- Shapley/Banzhaf/counterfactual valuation of training data and of in-context demonstrations [R16–R19].
- RL-trained memory managers (ADD/UPDATE/DELETE) for LLM agents [R11].
- Stale-memory detection and validity-aware retrieval for LLM agents [R12–R15]; adaptive forgetting inside sequence models [R10].
- Non-stationary ICRL benchmarks and the finding that non-stationary pretraining matters [R9].
- Selective experience retention for lifelong RL replay buffers [R20].

### 4.3 What appears open (to be re-checked in Phase 0)
| Candidate contribution | Closest work | Why it may still be new |
|---|---|---|
| C1: exact memory-subset oracle gap for a frozen ICRL model | R3 (single-removal effects, LLM agents), R4 (filtering) | R3 reports not modelling higher-order interactions; we found no exact-subset measurement |
| C2: stale-imitation vs over-forgetting decomposition with ground-truth validity | R8 names both failure modes; R12–R15 (LLM memory) | We found no quantitative decomposition for frozen ICRL agents with simulator ground truth |
| C3: validity as auxiliary supervision for an oracle-distilled signed-utility manager | R3, R11, R12–R15 | We found no learned retention policy for frozen ICRL that tests this; **may yield a negative result** |

### 4.4 Honest novelty verdict
Incremental-but-defensible if C1 and C2 are executed rigorously; C3 adds value only if the hypothesis holds or the negative result is informative. The benchmark is small and synthetic by design; its value is exactness (computable oracles, known validity), not realism.

---

## 5. Research questions and hypotheses

**RQ1 (C1).** For a frozen DPT under budget B, how large is the gap between the exact/approximate memory oracle and the best of a strong heuristic set, as a function of B, slip probability p, board size N and stationarity?
- **H1 [HYPOTHESIS]:** the normalized gap ρ (§8.5) is ≥ 0.10 for at least one tested (B, p) at N = 30; it is largest at small B and decreases as B grows.
- **H1-alt:** ρ < 0.10 everywhere → heuristics are near-optimal in this regime (publishable as a measurement result).

**RQ2 (C2).** After hidden changes, how much of the frozen agent's loss is attributable to retaining inconsistent memories (stale imitation) versus having evicted memories that become valid again (over-forgetting)?
- **H2a [HYPOTHESIS]:** under recency-based retention, stale imitation dominates immediately after A→B.
- **H2b [HYPOTHESIS]:** under aggressive validity-based eviction, over-forgetting dominates after B→A.
- **H2c [HYPOTHESIS]:** inconsistency and harmfulness (negative utility) are related but not equivalent; their agreement decreases with p.

**RQ3 (C3).** Does validity supervision improve an oracle-distilled signed-utility manager?
- **H3a [HYPOTHESIS] (label efficiency):** with validity auxiliary loss, the manager reaches a given oracle-gap-closed with fewer oracle-labelled boards.
- **H3b [HYPOTHESIS] (generalization):** it generalizes better to unseen p, unseen change schedules and N = 50.
- **H3c [HYPOTHESIS] (adaptation):** in S2 it reduces dynamic regret/readaptation time versus signed-utility-only.
- **Null outcome is reportable:** if a signed-utility head alone matches, validity labels are redundant given utility labels.

## 6. Proposed contributions
1. **C1** — An exact/approximate memory-oracle protocol and measured oracle gaps for a frozen DPT (with the approximation error of greedy/beam quantified against exact solutions).
2. **C2** — A counterfactual decomposition of post-change loss into stale imitation and over-forgetting, using simulator ground truth.
3. **C3 [HYPOTHESIS]** — A controlled test of validity supervision for a distilled signed-utility manager, with matched label budgets.
4. **Artifact** — BoardMem: environment extensions, oracle labels, frozen checkpoints, evaluation scripts, all reproducible on Kaggle free tier.

---

## 7. Related work (verified references)

Verification status: **[V-meta]** title/authors/venue confirmed via search metadata; **[V-abs]** content summarized from abstract/snippets only; **[NV]** not verified in this session.

| ID | Reference | Status | Relevance |
|---|---|---|---|
| R1 | Laskin et al., *In-context Reinforcement Learning with Algorithm Distillation*, arXiv:2210.14215 | [V-meta] arXiv; venue ICLR 2023 [NV in this session] | Backbone family (AD) |
| R2 | Lee, Xie, Pacchiano, Chandak, Finn, Nachum, Brunskill, *Supervised Pretraining Can Learn In-Context Reinforcement Learning*, NeurIPS 2023, arXiv:2306.14892 | [V-meta][V-abs] | Primary backbone (DPT); action-selection details [VERIFY] |
| R2b | *Decision Pre-Trained Transformer is a Scalable In-Context Reinforcement Learner*, ICLR 2026 poster | [V-meta] title/venue only | Recent DPT scaling; read in Phase 0 |
| R3 | R. A. Li, S. Zhang, R. Chandra, *Downstream-Aware Context Selection for Online In-Context Reinforcement Learning*, arXiv:2609.33166 (Sept 2026), code on GitHub | [V-meta][V-abs] preprint | Closest to C1/C3 (removal-effect selection, LLM agents) |
| R4 | *Filtering Learning Histories Enhances In-Context Reinforcement Learning*, arXiv:2505.15143 | [V-abs] preprint; venue [NV] | Context filtering for AD/DICP/DPT (reported avg. relative gains 12.6/13.0/4.2%) |
| R5 | Schmied et al., *Retrieval-Augmented Decision Transformer: External Memory for In-context RL*, CoLLAs, PMLR v330; arXiv:2410.07071 | [V-meta][V-abs] | Retrieval baseline inspiration |
| R6 | Ma, Zheng, Xiao, *Scalable In-Context RL with Recurrent Algorithm Distillation*, arXiv:2609.35333 | [V-abs] preprint | Compression alternative |
| R7 | *Provable Transformer Context Compression for In-Context RL*, arXiv:2610.20004 | [V-abs] preprint | Theory of context needs |
| R8 | A Run, Z. Ding, *In-Context RL under Non-Stationarity: A Survey*, arXiv:2607.11906 | [V-abs] preprint | Names stale imitation / over-forgetting; validity-aware retrieval as open |
| R9 | Y. Wang, K. Cui, T. Zhang, Q. Jin, *Towards Unpredictable Worlds: Continual In-Context RL in Non-Stationary Environments*, OpenReview h8OJb8YGNa | [V-abs] ICLR 2026 submission; acceptance [NV] | Non-stationary pretraining baseline motivation |
| R10 | *Learning to Adapt: In-Context Learning Beyond Stationarity*, arXiv:2604.10946 | [V-abs] preprint | Learned forgetting inside the model (counter-hypothesis) |
| R11 | *Memory-R1*, arXiv:2508.19828; ACL 2026 (long) | [V-meta][V-abs] | RL-trained memory manager (LLM QA) |
| R12 | *STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?*, arXiv:2605.06527 | [V-abs] preprint | Stale-memory benchmark (LLM) |
| R13 | *PACMI: Provenance-Aware Cascading Memory Invalidation*, arXiv:2610.05732 | [V-abs] preprint | Provenance vs validity (LLM) |
| R14 | *TEPA: Revoking Stale Memories for Conflict-Robust Language Agents*, arXiv:2608.07429 | [V-abs] preprint | Stale memory can be worse than none (LLM) |
| R15 | Shi et al., *Not All Memories Are Equal: Hierarchical Collaborative Memory for Validity-Aware Retrieval in LLM Agents*, arXiv:2609.30289 | [V-meta][V-abs] preprint | Validity-aware retrieval (LLM) |
| R16 | Ghorbani & Zou, *Data Shapley*, ICML 2019, PMLR 97:2242–2251 | [V-meta] | Valuation basis |
| R17 | Wang & Jia, *Data Banzhaf*, AISTATS 2023, PMLR 206:6388–6421 | [V-meta][V-abs] | Signed utility labels (robust semivalue) |
| R18 | Ilyas et al., *Datamodels*, ICML 2022, PMLR 162:9525–9587 | [V-meta] | Linear surrogate of subset → outcome |
| R19 | *DemoShapley*, arXiv:2410.07523 | [V-abs] preprint | Valuation of in-context demonstrations |
| R20 | Isele & Cosgun, *Selective Experience Replay for Lifelong Learning*, AAAI 2018 | [V-meta][V-abs] | Retention heuristics for lifelong RL |
| R21 | Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021 (rliable) | [V-meta][V-abs] | IQM, stratified bootstrap |
| R22 | Beaussant & Mounsif, *Scaling Algorithm Distillation for Continuous Control with Mamba*, arXiv:2506.13892 | [V-abs] preprint | Why Mamba was dropped (separate question) |
| R23 | *Robust In-Context Reinforcement Learning Under Reward Poisoning Attacks* (AT-DPT), arXiv:2506.06891 | [V-meta][V-abs] ICML 2026 | Corrupted context for DPT, handled by adversarial **retraining**; ours: natural staleness, **frozen** model, memory management |
| R24 | *Remember Less, Adapt Longer: Bounded-State ICRL with Recurrent Summary Memory*, arXiv:2610.25758 | [V-abs] preprint | Competing bounded-memory approach (learned summaries); discussion / optional baseline |
| R25 | *Memo: Training Memory-Efficient Embodied Agents with RL*, arXiv:2510.19732 | [V-abs] venue [NV] | Summarization-based bounded memory |
| R26 | *SPICE: ICRL through Bayesian Fusion of Context and Value Prior*, arXiv:2601.03015 | [V-abs] preprint | Value-based weighting of context transitions |
| R27 | *From Weak Data to Strong Policy: Q-Targets Enable Provable ICRL*, arXiv:2609.30391 | [V-abs] preprint | Reports supervised (DPT-style) pretraining degrades under shift |
| R28 | *Vintix II: Decision Pre-Trained Transformer is a Scalable In-Context RL Learner*, arXiv:2604.05112 (ICLR 2026 poster) | [V-meta] | DPT remains a current backbone (same work as R2b) |
| R29 | DPT official implementation, github.com/jon--lee/decision-pretrained-transformer | [V-meta] repository listing | Phase 0: confirm action-selection rule and architecture |

Additional note from R8 (abstract/snippets): the survey argues DPT-style next-action objectives can reward copying context behaviour after it stops being optimal and calls for stale-context and shift tests — the direct motivation for C2.

Classical tools used without novelty claims: CUSUM / likelihood-ratio change detection; value iteration for stochastic shortest path; Kaplan–Meier estimation; Holm correction; common random numbers for variance reduction.

---

## 8. Mathematical formulation

### 8.1 Environment
- Board size N, squares S = {1,…,N}, start 1, terminal goal N. Layout (regime) θ = (snake map, ladder map) with the course counts (D5).
- Chosen action a ∈ A = {1,…,6}. Executed die a′ per **P3**: a′ = a + δ, δ ∈ {−1,0,+1}, P(δ=±1) = p/2, cancelled at the boundary.
- Deterministic successor f_θ(s, a′) = canonical `smart_dice.rules.transition` (stay on overshoot, at most one jump) — **reused unchanged**.
- Transition kernel T_θ(s′ | s, a) = Σ_δ P(δ) · 1[s′ = f_θ(s, a′(a, δ))].
- Reward (D4 + **P4**): r(s′) = 0 if s′ = N, else −1. Undiscounted, γ = 1; truncation at T_max = 4N. Episode return G = −(number of non-terminal moves); truncated episodes have G = −T_max.
- Optimal values: Q*_θ, V*_θ by stochastic-shortest-path value iteration (all policies incur −1 per step, so proper policies exist on reachable boards); optimal action set A*_θ(s) = {a : Q*_θ(s,a) ≥ max Q*_θ(s,·) − 1e−9}. The truncation-aware optimum can differ near the step limit; we report the SSP optimum and verify the difference empirically (expected negligible).
- Secondary objective (D4): professor rewards, γ = 0.99, goal-aligned boards (existing filter).

### 8.2 Memories, histories, budgets
- Memory item e = (s, a, r, s′, τ), τ = age in environment steps at selection time (normalized by T_max). Ground-truth annotations (never visible to manager/agent): regime id of generation, consistency label, utility label.
- History H_t = all transitions observed up to time t. Retained memory M_t ⊆ H_t with |M_t| ≤ B; in S2 (**P1**) M_{t+1} ⊆ M_t ∪ (new transitions).

### 8.3 Frozen agent
π_φ(a | s, M): DPT with parameters φ fixed at evaluation. S1 action rule: argmax (ties → lowest index, deterministic); S2: sample from π_φ (**P5**, [VERIFY]).

### 8.4 Oracle objectives
- **S1 / S1-NS utility of a subset:** J_θ(M) = E[G | π_φ(·|·,M), T_θ, s_0 = 1], θ = current regime. At p = 0 with greedy actions J is computed exactly by one rollout. At p > 0, J is estimated by R Monte-Carlo rollouts with **common random numbers** (the same slip noise sequences for every subset compared on a board).
- **Mathematical oracle:** M* = argmax_{M ⊆ H, |M| ≤ B} J_θ(M) (≤ B because extra items can hurt).
- **Computational oracles:**
  - Exact enumeration: all subsets of size ≤ B (tractable for |H| ≤ 16, B ≤ 4 at any p; B = 8 at p = 0 only, C(16,8) = 12,870).
  - Greedy forward selection on marginal gains; beam search (width K).
  - Approximation quality on the exact regime: ratio (J(M_greedy) − J̄_rand)/(J(M*) − J̄_rand) and exact-match rate. **This does not certify accuracy for larger |H| or B** (limitation).
- **S2 adaptation-window oracle (privileged upper bound):** at checkpoint t, M*_t = argmax_{M ⊆ H_t, |M| ≤ B} (1/W) Σ_{k=1..W} J_{θ_t}(M) — candidate set = everything observed so far (causal in data), evaluated in the *current* regime θ_t (privileged: uses simulator knowledge of θ_t; assumes no change within the window). Approximated by greedy; computed only at checkpoints (pre-change; +1, +5, +20, +50 episodes after a change).

### 8.5 Gap measures
- J̄_rand = E_{M ~ Unif(H, B)} J(M); h* = best heuristic on validation boards (**P7**).
- Absolute gap: Δ = J(M*) − J(M_{h*}); normalized gap ρ = Δ / (J(M*) − J̄_rand), reported only when the denominator's bootstrap CI excludes 0 (otherwise "selection irrelevant at this setting").
- Gap closed by method m: κ_m = (J(M_m) − J(M_{h*})) / Δ (reported with CI; undefined when Δ's CI includes 0).

### 8.6 Signed utility labels
- **Banzhaf-style cardinality-restricted marginal value** [R17-inspired]: u_B(e) = E_{S ⊆ H∖{e}, |S| = B−1} [J(S ∪ {e}) − J(S)], Monte-Carlo with K subsets, common random numbers. Signed: u < 0 ⇒ harmful on average.
- **Greedy marginal-gain traces:** g_k(e) = J(S_k ∪ {e}) − J(S_k) along the greedy oracle path (set-conditional, used for ranking).
- Validity of estimates checked by split-half reliability of u_B per board.

### 8.7 Validity, provenance, harmfulness
- Consistency (auxiliary target, D9): v(e) = 1[T_{θ_now}(s′ | s, a) > 0].
- Provenance: π(e) = 1[e generated under θ ≠ θ_now].
- Harmfulness: h(e) = 1[u_B(e) < 0] (with CI).
- At p = 0, v is decidable by "latest observation per (s,a)"; at p > 0 an item can be consistent with several regimes. Agreement between v, π, h is itself an RQ2/RQ3 outcome (H2c).

### 8.8 C2 decomposition (S1-NS and S2 checkpoints)
For a retained M under θ_now:
- Stale-imitation loss L_stale(M) = J(Π_valid(M)) − J(M), where Π_valid replaces inconsistent items with the most recent consistent items from H not in M (a fixed, documented refill rule).
- Over-forgetting loss (recurring regimes) L_forget(M) = J(Greedy_B(M ∪ E_valid)) − J(M), where E_valid = previously evicted items consistent with θ_now.
- Report L_stale, L_forget and the residual to the oracle, J(M*) − J(M) − L_stale − L_forget (non-additive interactions are shown, not hidden).

### 8.9 S2 metrics
- Dynamic regret over E episodes: Reg = Σ_e [V*_{θ_e}(1) − G_e].
- Readaptation time after a change at episode c: τ = min{k ≥ 1 : mean_{j=k..k+K−1} (V*_{θ}(1) − G_{c+j}) ≤ ε (V*_θ(1) − V^rand_θ(1))}, K = 5, ε = 0.05 [PROPOSED defaults]; censored if not reached within the segment (**P8**).
- Stale fraction: fraction of M_t with v = 0; inference time per selection; peak memory.

---

## 9. Methodology and architecture

### 9.1 Backbone: DPT (primary)
- Tokens: one per memory (one-hot s, one-hot a, r, one-hot s′, age), plus a query-state token; architecture per **P6** (published DPT design, confirmed in Phase 0). Size starts small (order 10⁶ parameters; tuned on validation boards, not test).
- Pretraining data: tasks = boards from training seeds, p sampled per task from {0, 0.1, 0.2} (p unobserved); contexts = random subsets of sizes uniform in {0,…,32} drawn from histories generated by a uniform-random behaviour policy; query state uniform over non-terminal states; label = **uniform distribution over A*_θ(s)** (soft label — overshoot creates many ties).
- **Variant DPT-NS** (baseline, D15): contexts drawn from mixed-regime histories, labels from the current regime.
- Seeds: 3 pretraining seeds per variant at N = 30 (2 at N = 50 if compute requires).

### 9.2 Memory manager
- Encoder: per-memory MLP on features x(e); set context via DeepSets mean-pooling over the currently selected set (for marginal-gain scoring).
- Features: handcrafted F_h (s, a, r, s′, displacement s′ − s − a, age, number of observations of (s,a) in H, frequency of this s′ among (s,a) observations, existence of a newer conflicting observation) and backbone-derived F_b (removal effect: mean KL between π_φ(·|s, M) and π_φ(·|s, M∖{e}) over a probe set of recently visited states; attention mass on e if the architecture exposes it).
- Heads: signed utility û(e | S) and validity logit v̂(e).
- Selection: greedy using û (marginal-gain form); variants for ablation: û only; û with validity auxiliary loss (selection still by û); û − λ(1 − σ(v̂)); validity-only.
- **Leakage rule:** x(e) may depend only on H_t, the agent's own outputs and φ — never on θ, regime ids, change times, future transitions, or labels. Enforced by an interface that receives only observed transitions, and by a unit test that randomizes hidden fields and asserts identical features.

### 9.3 Training objective
L = λ_u · Huber(û, u_B) + λ_r · ListNet(û over candidates, softmax(g_k)) + λ_v · BCE(v̂, v).
- C3 manipulation: λ_v ∈ {0, λ*}; everything else identical.
- **Label-budget sweep:** n_utility ∈ {50, 100, 200, 400} oracle-labelled training boards; validity labels on all training boards (cheap — no rollouts).
- Training data from S1 and S1-NS histories (**P2**); hyperparameters tuned on validation boards only.

---

## 10. Environment and dataset generation (reusing `smart_dice`)

| Component | Status | Action |
|---|---|---|
| `BoardSpec`, validation, JSON I/O | **Reuse unchanged** | — |
| `board_generator` (seeded, bounded, layout families, alignment option) | **Reuse unchanged** | alignment evaluated under active reward (P4) |
| `rules.transition` (canonical, deterministic) | **Reuse unchanged** | stochastic wrapper in `boardmem` samples a′ then calls it |
| `RewardConfig` | **Reuse unchanged** | goal-reaching = `RewardConfig(goal=0, ladder=-1, snake=-1, normal=-1, overshoot=-1)` |
| `planning.bfs`, `planning.value_iteration` | **Reuse** for p = 0 | add SSP VI with slip expectation in `boardmem` |
| `EpisodeBoundarySchedule`, change logging | **Reuse** | add recurring schedule (A→B→A) as a layout list [A, B, A] — supported already |
| Metrics (convergence, recovery, aggregation) | **Partly reuse** | add censoring-aware readaptation, IQM, hierarchical bootstrap |
| Plotting / Kaggle notebook pipeline | **Reuse pattern** | new notebook for `boardmem` phases |
| Tabular agents | Reuse as sanity baselines only | — |

Splits: train / validation / test boards from **disjoint generator seed ranges**; layout families for changes drawn within the same split; test seeds never used for tuning or label generation.

Histories:
- S1: H = transitions from k episodes of the uniform-random behaviour policy, truncated to |H| ∈ {16 (exact regime), 64 (approx regime)}.
- S1-NS: H = |H|/2 from regime A then |H|/2 from regime B (and A→B→A thirds for recurrence); evaluation under the last regime.
- S2: lifelong run of 3 segments (A, B, A) of E_seg episodes each, agent's own experience, strict retention B.

---

## 11. Baselines (all use the same frozen backbone and the same B)

| Baseline | Definition | Role |
|---|---|---|
| Random-B | uniform subset | floor / ρ denominator |
| FIFO (= sliding window under strict retention) | most recent B | standard |
| Reservoir sampling (S2) | uniform over stream | standard |
| Latest-per-(s,a) dedup | keep newest observation per (s,a), fill by recency | **strong**; exact validity rule at p = 0 |
| Jump-revealing priority | items with s′ ≠ s + a (and not an overshoot stay) first, recency tie-break | **strong** board-specific heuristic |
| Reward-priority | highest r first | weak (degenerate under goal-reaching reward); kept for completeness |
| Change detector + reset | CUSUM / likelihood-ratio on predictive consistency of new transitions under the empirical model of M; on alarm evict items older than the alarm; thresholds tuned on validation | non-stationarity baseline |
| Removal-effect ranking ("inspired by R3", not R3 itself) | keep items with largest removal effect on π_φ over probe states | closest published idea, re-implemented |
| Similarity retrieval ("inspired by R5", not RA-DT itself) | keep items whose s is nearest to recently visited states | retrieval baseline |
| DPT-NS + FIFO, DPT-NS + best heuristic | backbone trained on non-stationary contexts | tests whether a manager is needed at all |
| Count model + VI planner (same B) | certainty-equivalent planner on the empirical model of M (unobserved (s,a) assumed jump-free) | **information reference**, different agent — not a competitor |
| Oracles | exact / greedy / beam / S2 privileged window oracle | upper bounds |

## 12. Ablations
1. Heads: utility-only vs +validity auxiliary vs product/gated vs validity-only.
2. Labels: Banzhaf regression vs greedy-trace ranking vs both.
3. Features: F_h vs F_b vs F_h + F_b.
4. Set-awareness: independent scoring vs marginal-gain (DeepSets) scoring.
5. Age feature removed.
6. Training data: S1 only vs S1 + S1-NS.
7. Backbone: DPT vs DPT-NS (with and without manager).
8. Oracle robustness: oracle subsets computed with DPT seed i evaluated with seed j (does the oracle exploit seed-specific quirks?).

---

## 13. Experimental protocol

**ICL validity checks (before any memory experiment):** empty context; shuffled order; corrupted s′; context swapped from another board (must hurt); non-contextual policy trained on all boards (floor); return vs |M| curve.

**Experiment grid (mandatory):**
| Exp | Setting | N | p | B | Purpose |
|---|---|---|---|---|---|
| E0 | S1, planner agent | 30 | 0, 0.1, 0.2 | 4, 8, 16 | Pilot gap (CPU) |
| E1 | S1 exact regime, DPT | 30 | 0, 0.1, 0.2 | 4 (8 at p=0) | Exact gap; greedy/beam validation |
| E2 | S1 approx regime, DPT | 30 | 0, 0.1, 0.2 | 4, 8, 16, 32 | C1 main |
| E3 | S1-NS, DPT | 30 | 0, 0.1, 0.2 | 8, 16 | C2 decomposition, labels |
| E4 | Manager training + label-budget sweep | 30 | mixed | 8, 16 | C3 (H3a) |
| E5 | Generalization | 30→unseen p / schedules, 30→50 | — | 8, 16 | C3 (H3b) |
| E6 | S2 lifelong A→B→A | 30 | 0, 0.1, 0.2 | 8, 16 | C2 + C3 (H3c), all baselines |
| E7 | Secondary reward (professor) — **[OPTIONAL if T13 approved]** | 30 | 0 | 8 | Robustness |
| E8 | N = 50 replication of E2, E6 (reduced) | 50 | 0, 0.1 | 8, 16 | Secondary |

**Primary endpoints (pre-registered):**
- PE1 (C1): ρ at N = 30, B = 8, p ∈ {0, 0.1, 0.2} in E2.
- PE2 (C2): L_stale / (J(M*) − J(M)) and L_forget / (J(M*) − J(M)) for FIFO and latest-per-(s,a) at the first post-change checkpoints in E6.
- PE3 (C3): κ difference (aux − no-aux) at n_utility = 100 in E4; dynamic-regret difference in E6.
All other comparisons are secondary and labelled as such.

## 14. Statistical validation
- Unit of analysis: test board (≥ 100 per condition; final number fixed by a power analysis from E0/E1 variance, capped by compute).
- Paired design: every method sees the same boards, histories and slip random numbers.
- Hierarchical bootstrap (10,000 resamples): resample backbone seeds, then boards within seeds; 95% percentile CIs; IQM and mean reported [R21].
- Differences: paired bootstrap CI of (oracle − best heuristic) for Go/No-Go (D12); paired Wilcoxon signed-rank with Holm correction across the pre-registered primary family.
- Censored readaptation: Kaplan–Meier, restricted mean time-to-readapt, log-rank for pairwise comparison.
- Probability of improvement P(X > Y) [R21] for method pairs.
- Overfitting controls: tuning on validation only; secondary-reward and N = 50 replications; report every planned condition (no cherry-picking).

## 15. Computational requirements (Kaggle free tier) — **estimates, re-measured in Phase 3**
Kaggle free-tier quotas and session limits change over time: **[VERIFY] current weekly GPU hours and maximum session length in Phase 0**; all jobs are chunked, checkpointed and resumable, with outputs saved as Kaggle Datasets between sessions.

| Stage | Estimate | Basis / assumption |
|---|---|---|
| E0 planner pilot | < 2 CPU-hours | VI on N ≤ 50 per subset evaluation, exact |H| = 16 |
| DPT pretraining | 1–4 GPU-h per model; 6 models at N = 30 (DPT + DPT-NS × 3 seeds) ≈ 6–24 GPU-h | ~10⁶ params, short sequences (≤ 33 tokens) |
| E1 exact oracles | p = 0: one rollout per subset; p > 0: R = 32 CRN rollouts × 1,820 subsets (B = 4) per board; 100 boards ≈ hours | to be benchmarked: rollouts/second on T4 |
| E2/E3 greedy + Banzhaf labels | |H| = 64, K = 64 subsets per item, R = 16 → O(10⁵) rollouts per board; 400 train boards ≈ 10–20 GPU-h | dominant cost; reduce K/R if microbenchmark demands |
| Manager training | minutes per run | MLP |
| E6 S2 runs | 100 boards × 3 segments × (methods ≈ 12) × seeds; privileged oracle at checkpoints only | GPU-h scale, CPU for non-neural baselines |
| **Total mandatory** | **roughly 60–120 GPU-h ≈ 2–4 weeks of free quota** (estimate) | adjusted after Phase 3 benchmark |

## 16. Risks, limitations, mitigations
| # | Risk | Mitigation |
|---|---|---|
| 1 | No oracle gap (heuristics near-optimal) | D12 diagnosis path; C1 + C2 as measurement paper |
| 2 | Validity trivial at p = 0 | p > 0 mandatory; p = 0 kept as sanity check |
| 3 | DPT fails ICL checks | larger model/data, context-size curriculum; stop if still failing (G2) |
| 4 | Oracle exploits backbone quirks | cross-seed oracle transfer ablation |
| 5 | Curated contexts out-of-distribution for DPT | budget-randomized pretraining; report DPT accuracy on curated vs random contexts |
| 6 | Greedy validated only in small regime | stated limitation; beam-width sensitivity at large B |
| 7 | Monte-Carlo noise in labels | CRN, split-half reliability, report label SNR |
| 8 | Leakage | interface restriction + randomized-hidden-field tests |
| 9 | Compute overrun | microbenchmark gate; reduce boards/K/R in pre-declared order |
| 10 | Synthetic benchmark limits external validity | stated; Dark Room transfer as first optional extension |
| 11 | Literature moves (R3-like work on frozen ICRL) | Phase 0 re-search; re-check before submission |

## 17. Go / No-Go gates
| Gate | After | Criterion | If failed |
|---|---|---|---|
| G0 | Phase 1 | all environment/oracle/leakage tests pass; `smart_dice` tests unchanged | fix before continuing |
| G1 | Phase 2 (planner pilot) | ρ ≥ 0.10 and paired-bootstrap 95% CI of (J* − J_{h*}) excludes 0 in ≥ 1 (B, p) at N = 30 | diagnosis (vary |H|, behaviour policy, B) **and** proceed to G2 small DPT check anyway (D12) |
| G2 | Phase 3 | DPT beats non-contextual floor and swapped-context control with CI excluding 0; return increases with |M| | scale model/data once; else stop neural track |
| G3 | Phase 4 | G1 criterion holds for DPT | pivot: C1 (negative) + C2 measurement paper; skip C3 |
| G4 | Phase 5 | manager κ > 0 with CI on test boards in ≥ 1 setting | report negative C3; keep C1/C2 |
| G5 | Phase 6 | — (results reported either way) | — |

## 18. Implementation phases (roadmap)

| Phase | Objective & justification | Inputs / deps | Components | Experiments / tests | Deliverables | Acceptance | Est. cost | Proceed if |
|---|---|---|---|---|---|---|---|---|
| **0 Audit** | Avoid duplicating work; fix [VERIFY] items | papers R2, R2b, R3, R4, R5, R8, R9; DPT code | — | read full texts; confirm DPT action rule & architecture; confirm Kaggle limits | `PHASE0_AUDIT.md` (novelty re-check, verified details) | every [VERIFY] resolved or explicitly open | 0 GPU | novelty table still holds |
| **1 BoardMem env** | Exact, leak-free substrate | `smart_dice` (pinned) | `boardmem` repo; slip wrapper (P3); goal-reaching reward config (P4); SSP VI with slips; recurring schedules; history/memory API; J(M) evaluator with CRN; leakage-safe feature interface | unit tests (slip distribution, VI Bellman checks, schedule invariants, CRN reproducibility, leakage randomization); `smart_dice` suite still passes | tested package + Kaggle notebook | G0 | CPU only | G0 |
| **2 Planner pilot** | Cheapest test of whether selection matters | Phase 1 | planner agent; exact/greedy/beam oracles; all non-neural heuristics; ρ statistics | E0 | `E0_report.md`, figures | G1 evaluated | < 2 CPU-h | always proceed to 3 (D12) |
| **3 DPT backbone** | Frozen agent with genuine ICL | Phase 1 | DPT, DPT-NS, pretraining data generator, soft labels; throughput microbenchmark | ICL checks; held-out accuracy vs A*; rollouts/s | checkpoints (Kaggle Dataset), `E3_icl_report.md`, updated compute plan | G2 | 6–24 GPU-h | G2 |
| **4 Oracle gap (C1)** | Main measurement | Phases 2–3 | DPT-based oracles, greedy validation, cross-seed oracle transfer | E1, E2 | C1 tables/figures | G3 | ~10–20 GPU-h | G3 (else pivot) |
| **5 Labels + manager (C3, S1)** | Test validity supervision | Phase 4 | Banzhaf/greedy label generation, manager, ablations | E3 (labels), E4, E5 | trained managers, C3 report | G4 | ~15–30 GPU-h | G4 (else report negative) |
| **6 S2 lifelong (C2, H3c)** | Non-stationary deployment | Phases 3–5 | lifelong runner, privileged checkpoint oracle, change-detector baseline, C2 decomposition | E6, E7, E8 | C2/C3 S2 report | analyses complete | ~20–40 GPU-h | — |
| **7 Paper** | Workshop manuscript | all | — | — | draft, reproducibility package | internal review against §19 | 0 | — |
| **8 Extensions** [OPTIONAL] | D13 order | — | Dark Room/Key-to-Door → gradual drift → segments → AD → theory | — | — | — | per extension | only after 7 |

## 19. Expected outcomes and publication potential
- **Scenario A (gap exists, C3 positive):** workshop paper with all three contributions; main-conference potential would additionally need transfer (Dark Room/Key-to-Door), a second backbone and direct comparison with R3's released code.
- **Scenario B (gap exists, C3 null):** workshop paper on C1 + C2 with a documented negative C3 (validity labels redundant given utility labels).
- **Scenario C (no gap):** measurement paper: heuristics are near-optimal for frozen DPT in this regime, plus C2. Still workshop-appropriate if the oracle protocol is rigorous.
No outcome is guaranteed; no acceptance is implied.

---

## 20. Self-review (Step 3 of the agreed workflow)
- **Novelty:** depends on Phase 0 confirming that no frozen-ICRL exact-oracle study exists; C2 is the most distinctive element given R8 names but does not (per abstract) quantify the decomposition.
- **Feasibility:** the dominant cost is utility-label generation; it is gated by a measured throughput benchmark (Phase 3) with a pre-declared reduction order (boards → K → R → B=32 dropped).
- **Methodological weaknesses remaining:** greedy validated only on small histories; synthetic environment; S2 oracle is privileged and myopic; DPT action-rule detail unverified; strict-retention choice (P1) shapes C2.
- **Leakage:** handled by interface restriction + tests; labels used only as training targets.
- **Baseline fairness:** identical backbone, B, boards, histories and random numbers; heuristics' hyperparameters tuned on the same validation budget as the manager.
- **Unnecessary complexity removed:** no Mamba, no AD in core, no RL-trained manager, MLP-only manager.

---

## Appendix A — Decision log after implementation started (v1.2)

| Date | Change | Evidence | Status |
|---|---|---|---|
| 2026-11-20 | **Exact J(M) without Monte-Carlo.** A frozen agent with a fixed memory is a stationary policy, so J is computed exactly by propagating the state distribution (dice slips included). Replaces the Monte-Carlo/CRN plan of §8.4. | Unit test: exact J matches 4,000-episode simulation within 4 SE. | Adopted |
| 2026-11-20 | **Pilot agent = BayesPlanner** (per-square posterior over destinations, plans on posterior-mean board) instead of a MAP "count model". | MAP planner made jump-revealing memories worse than *no* memory under slips (committing to the wrong square) — an agent artifact. | Adopted |
| 2026-11-20 | **DPT architecture deviates from the faithful layout (P6).** Memories are an unordered set; the query token comes last; memory features add the nominal target square s+a and a non-plain-landing flag; training samples context sizes 0–32 and draws 50% of query states from squares in the visible context. The original causal layout remains available (`arch="causal"`). | 4k-step CPU G2 checks on 30 test boards (p = 0): causal layout J_full − J_empty = 0.0 (context ignored); set layout +3.9; set layout + context-informed queries +8.1 (95% CI 0.1–19.9), k-curve −23.2 → −15.1. J_full − J_swapped not yet significant → G2 decided by the full GPU run (20k steps, 4,000 boards, 100 test boards). | Adopted provisionally; G2 pending |
