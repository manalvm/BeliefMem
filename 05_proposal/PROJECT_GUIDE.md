# BoardMem — Project Guide (plain-language explanation, literature status, decisions, roadmap)

Companion to `RESEARCH_PROPOSAL.md` (the formal version). Read this first.

---

## Part 1 — What are we building, and why?

### 1.1 The setting in one picture

Imagine a robot playing our Snakes-and-Ladders board. It cannot see the board: it only knows which square it is on. It **can** read a small notebook of past moves, e.g.

> note 17: "on square 5 I chose dice 2 and ended on square 19"  → there is a ladder at 7
> note 23: "on square 12 I chose dice 4 and ended on square 3"  → there is a snake at 16

The robot is a **frozen** neural network (a *Decision-Pretrained Transformer*, DPT). "Frozen" means we never retrain it while it plays; it improves only by reading notes. That is **in-context reinforcement learning (ICRL)**: learning from what is in the context (the notebook), not by changing weights.

### 1.2 The problem — two things go wrong

1. **The notebook is small (budget).** The robot has seen 64 moves but may keep only **B = 8** notes. Which 8?
   - Keep the most recent 8? Keep notes that show ladders? Keep random ones?
   - *Example:* if the 8 kept notes are all "square 3 → square 5" (boring moves), the robot learns nothing about the ladder at 7.
2. **The board changes without warning (staleness).** Someone moves the ladder from 7 to 11.
   - Note 17 ("5 + 2 → 19") is now **wrong**. If the robot still trusts it, it keeps aiming for a ladder that no longer exists → **stale-memory imitation**.
   - If the robot throws note 17 away and later the board is changed **back** (A→B→A), the useful note is gone → **over-forgetting**.

### 1.3 Our approach — three steps, each answering one question

| Step | Question it answers | Simple description |
|---|---|---|
| **C1 — Oracle gap** | *Does choosing notes cleverly even matter?* | On small cases we try **every** possible set of 8 notes, let the frozen robot play with each, and find the best set (the **oracle**). Then we compare the best simple rules (e.g. "keep newest note per square-and-dice") with the oracle. If simple rules are almost as good as the oracle, there is nothing to improve — and that itself is a publishable finding. |
| **C2 — Why does performance drop after a change?** | *Is the loss caused by keeping wrong notes, or by throwing away notes that become useful again?* | Because our simulator knows the true board, it knows exactly which notes are wrong. We measure how much return is lost due to wrong notes (stale imitation) versus due to deleted-but-needed notes (over-forgetting). |
| **C3 — A learned note manager** *(hypothesis)* | *Can a small network learn to pick good notes, and does telling it "this note is wrong now" help?* | We train a small MLP to predict how useful each note is (positive = helps, negative = hurts), using the oracle's scores as teacher. We test whether also training it to predict "is this note still consistent with the board?" makes it learn faster, generalize better, or adapt faster. |

### 1.4 Why each component is necessary

| Component | Why we need it | What happens without it |
|---|---|---|
| Frozen DPT | Isolates the effect of *memory* from the effect of *retraining* | Improvements could come from weight updates, not memory selection |
| Exact oracle (small cases) | Gives a true "best possible" reference | We could not say how much room for improvement exists |
| Greedy/beam oracle (large cases) | Exact search is impossible beyond tiny notebooks | No reference for realistic budgets |
| Dice slips (p = 0.1, 0.2) | With perfect dice, "keep the newest note per (square, dice)" detects wrong notes perfectly — no learning needed | Validity research would be trivial |
| Recurring changes A→B→A | Only way to observe over-forgetting | C2 would only see half the problem |
| Signed utility (± usefulness) | A wrong note is not just "useless", it can be harmful | Manager could not express "delete because harmful" |
| Validity auxiliary task | Cheap labels (no rollouts) that might teach faster | Cannot test C3 |
| Strong baselines | Reviewers reject methods that only beat weak baselines | Claims would not be credible |

### 1.5 What is *not* new (we must say so honestly)

- Choosing context by its downstream effect already exists for **LLM** agents (Li et al. 2026).
- Detecting stale memories already exists for **LLM** memory systems (STALE, PACMI, TEPA, HiCoMER, 2026).
- Selecting/filtering/retrieving/compressing context for ICRL exists (Filtering Learning Histories, RA-DT, RAD, recurrent summary memory, Memo).

### 1.6 What could be new

- **C1:** to our search, nobody has measured the *exact* best memory subset for a frozen ICRL model and compared heuristics against it.
- **C2:** the 2026 non-stationary-ICRL survey *names* stale imitation and over-forgetting and *calls for* stale-context tests, but (from its abstract/snippets) does not provide this measured decomposition with ground truth.
- **C3:** a controlled test of whether validity supervision helps a learned retention policy for frozen ICRL — **may turn out negative**, which is still informative.

The novelty is **measurement-driven**: exact references and ground-truth labels that bigger, more realistic environments cannot provide.

---

## Part 2 — Literature status (2023–2026)

Verification levels: **[V-meta]** title/authors/venue confirmed; **[V-abs]** content from abstract/search snippets only (full texts not openable from this environment — Phase 0 reads them).

### 2.1 Closest work and what it means for us

| Work | Venue / status | What it does | Effect on our novelty |
|---|---|---|---|
| Li, Zhang, Chandra — *Downstream-Aware Context Selection for Online ICRL* (arXiv 2609.33166) | Preprint 2026, code public [V-meta][V-abs] | Predicts effect of removing each past interaction; LLM agents (GPT-4o / GPT-4.1-mini) | Removes novelty of "utility-aware selection" in general; our difference = frozen trained ICRL model, exact subset oracle, non-stationarity |
| A Run, Z. Ding — *ICRL under Non-Stationarity: A Survey* (arXiv 2607.11906) | Preprint 2026 [V-abs] | Says DPT-style next-action objectives can reward **copying stale behaviour**; calls for stale-context and shift tests; names over-forgetting | Strong motivation for C2; also means reviewers know the idea |
| Wang, Cui, Zhang, Jin — *Towards Unpredictable Worlds: Continual ICRL in Non-Stationary Environments* (OpenReview h8OJb8YGNa) | ICLR 2026 submission; acceptance not verified [V-abs] | Benchmark; finds non-stationary pretraining necessary | Mandatory baseline: DPT trained on changing contexts |
| *Robust In-Context RL Under Reward Poisoning Attacks* (arXiv 2506.06891) | ICML 2026 [V-meta][V-abs] | Adversarially trained DPT (AT-DPT) robust to corrupted rewards in context | Shows "bad context" for DPT is studied — but as **attacks on rewards**, fixed by **retraining**; ours: **natural staleness**, handled by **memory management** of a frozen model |
| *Remember Less, Adapt Longer: Bounded-State ICRL with Recurrent Summary Memory* (arXiv 2610.25758) | Preprint 2026 [V-abs] | Fixed-capacity learned summary memory; ~1% of full-history memory | Competing answer to the budget problem (summaries, trained jointly); discuss, optional baseline |
| *Memo* (arXiv 2510.19732; OpenReview PDF) | Status not verified [V-abs] | Summarization for memory-efficient embodied ICL | Same as above |
| *Filtering Learning Histories Enhances ICRL* (arXiv 2505.15143) | Preprint [V-abs] | Filters histories for AD/DICP/DPT; DPT gained ~4.2% on average | Shows gains for DPT may be small → our pilot gate is essential |
| Schmied et al. — *RA-DT* (CoLLAs, PMLR v330) | Peer-reviewed [V-meta] | Retrieves relevant sub-trajectories | Retrieval baseline |
| *SPICE* (arXiv 2601.03015) | Preprint [V-abs] | Bayesian fusion of context transitions with a value prior | Related scoring of context transitions |
| *From Weak Data to Strong Policy: Q-Targets…* (arXiv 2609.30391) | Preprint [V-abs] | Reports supervised pretraining (DPT-style) degrades under shifted test parameters | Supports testing DPT under shift |
| *Vintix II: DPT is a Scalable In-Context RL Learner* (arXiv 2604.05112; ICLR 2026 poster) | ICLR 2026 [V-meta] | Scales DPT (flow matching) | Confirms DPT is a current, credible backbone |
| Memory-R1 (ACL 2026), STALE, PACMI, TEPA, HiCoMER | ACL 2026 / preprints [V-abs] | LLM memory managers, stale-memory detection | Validity-aware memory is not new in LLMs |
| DPT — Lee et al., NeurIPS 2023; official code: github.com/jon--lee/decision-pretrained-transformer | Peer-reviewed [V-meta] | Backbone | Phase 0 confirms action-selection rule from the code |
| Data Shapley (ICML 2019), Data Banzhaf (AISTATS 2023), Datamodels (ICML 2022), rliable (NeurIPS 2021), Selective Experience Replay (AAAI 2018) | Peer-reviewed [V-meta] | Tools we reuse | Not claimed as ours |

### 2.2 Bottom line
The **ideas** (utility-aware selection, validity-aware forgetting) are known in neighbouring areas. A defensible paper must rest on **measurement and controlled testing** in the frozen-ICRL setting: C1 (exact oracle gap), C2 (ground-truth decomposition), C3 (controlled hypothesis test). This is a realistic first paper; a pure "new method" framing would be hard to defend.

### 2.3 Realistic publication path (honest)
- **Step 1 — workshop** (e.g. NeurIPS/ICML/ICLR workshops on in-context learning, lifelong or adaptive agents): realistic with C1 + C2 (+ C3).
- **Step 2 — full venue:** CoLLAs (Conference on Lifelong Learning Agents — where RA-DT appeared) or RLC/RLJ are topically well matched and reputable; NeurIPS/ICML/ICLR main tracks would additionally need a second environment family (Dark Room/Key-to-Door), a second backbone, and direct comparison with released code of the closest work. No acceptance is guaranteed.

---

## Part 3 — Technical decisions (I recommend; you approve the whole proposal at the end)

Each decision: options → what the literature does → recommendation → why.

| # | Decision | Options | Evidence | **Recommendation** | Reasoning |
|---|---|---|---|---|---|
| T1 | Storage in the online setting | (a) strict: store = context = B; (b) larger store C > B, context B | Selective Experience Replay uses a fixed-capacity buffer where evicted items are lost; the survey defines over-forgetting as losing context that becomes useful again | **(a) strict**; (b) optional extension | Over-forgetting (C2) only exists if deletion is irreversible; (a) is also cheaper |
| T2 | Offline mixed-regime setting (S1-NS) | add / do not add | Online oracles are expensive; labels must come from somewhere | **Add** | Gives signed-utility and validity labels at offline cost; needed for C3 |
| T3 | DPT action rule | greedy / sampled | DPT is described as exploring online and conservative offline (posterior-sampling view) | **Greedy offline (S1), sampled online (S2)**; confirm in DPT official code in Phase 0 | Greedy + perfect dice → exact, cheap oracle (one rollout per subset) |
| T4 | DPT architecture | own design / follow DPT | Official code exists; Vintix II shows DPT is current | **Follow official DPT code**, small size (~10⁶ params) | Reviewers trust a faithful backbone; deviations become ablations |
| T5 | Dice-slip rule | various | none specific | **±1 with prob p/2 each; slip cancelled at dice 1/6 edges; agent sees only chosen dice** | Symmetric, simple, documented |
| T6 | Reward under goal-reaching objective | — | your decision D4 | **Every non-terminal move −1 (incl. ladder/snake/overshoot), 0 at goal, γ = 1, cap 4N** | Consistent; reuses existing code without changes |
| T7 | Utility label | leave-one-out / Shapley / Banzhaf / greedy gains | Data Banzhaf is shown most robust among semivalues to noise; Li et al. note single-removal ignores interactions | **Banzhaf-style (fixed set size B) + greedy marginal gains** | Signed, set-aware on average, robust to Monte-Carlo noise |
| T8 | Readaptation definition | many | Our course project already uses "K consecutive checks"; rliable stresses robust statistics | **K = 5 episodes, within 5% of optimal-vs-random range; censored → Kaplan–Meier** | Never discards "never recovered" runs |
| T9 | Seeds and boards | 5 seeds / boards as unit | rliable: few runs → high uncertainty; variance mostly from tasks | **3 backbone seeds × ≥100 test boards, hierarchical bootstrap** | Fits Kaggle; board count provides power |
| T10 | History sizes | — | exact search limits | **16 (exact regime), 64 (approximate regime)** | C(16,4)=1,820 subsets feasible; 64 ≈ 5 random episodes at N = 30 |
| T11 | Label budget sweep | — | needed for H3a | **50 / 100 / 200 / 400 labelled boards** | Tests "learns faster with validity labels" |
| T12 | Primary endpoints | many | pre-registration reduces cherry-picking | **One per contribution** (ρ at B=8; stale/forget shares after change; C3 difference at 100 labels) | Clear claims, fewer statistical tests |
| T13 | Scope trimming for limited time | — | — | **Professor-reward robustness experiment → optional**; N = 50 replication reduced to C1 main result | Saves ~20% of effort without weakening core claims |

**T13 changes one of your earlier choices** (D4 said "secondary robustness where appropriate"). I recommend making it optional; please confirm.

---

## Part 4 — Roadmap (efficient version)

| Phase | Goal | Main output | Gate to continue | Cost (estimate) |
|---|---|---|---|---|
| 0 Audit (≈1 week) | Read full texts of closest papers; confirm DPT details from official code; check Kaggle limits | `PHASE0_AUDIT.md` | Novelty table still holds | none |
| 1 Environment (≈1–2 weeks) | `boardmem` repo: slips, goal-reaching reward, recurring changes, memory API, exact J(M) evaluator, leakage tests | Tested package + notebook | All tests pass | CPU |
| 2 Planner pilot (≈1 week) | Does selection matter even for a perfect planner? | Pilot report | Gap ≥ 10% → strong signal; otherwise diagnose, still try Phase 3 (your rule) | < 2 CPU-h |
| 3 DPT (≈2 weeks) | Train frozen backbone; prove it truly learns from context | Checkpoints, ICL report, compute re-estimate | DPT beats no-context and swapped-context controls | 6–24 GPU-h |
| 4 C1 (≈1–2 weeks) | Oracle gap with DPT | C1 tables/figures | Gap exists → C3; otherwise write C1+C2 paper | 10–20 GPU-h |
| 5 C3 (≈2–3 weeks) | Manager ± validity supervision | C3 results (positive or negative) | — | 15–30 GPU-h |
| 6 C2 + online (≈2 weeks) | Lifelong A→B→A experiments | C2 decomposition, online comparisons | — | 20–40 GPU-h |
| 7 Paper (≈2–3 weeks) | Workshop manuscript | Draft | — | — |

Durations assume roughly 10–15 hours per week and are guesses until you tell me your availability.

---

## Part 5 — Questions only you can answer

1. **Weekly time:** roughly how many hours per week can you work on this? (Sets the realistic timeline in Part 4.)
2. **Supervisor:** do you have a faculty advisor or senior collaborator who could review drafts? (Affects venue choice and how early to seek feedback; a workshop submission with an advisor's review is much more likely to succeed.)
3. **T13:** may the professor-reward robustness experiment become optional?
