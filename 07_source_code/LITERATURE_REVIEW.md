# BeliefMem — related work (verified references) and novelty positioning

Compiled 2026-11-30. **Verification level** for each entry:
* **M** = metadata verified (title, authors, year, venue/arXiv id) from at least one primary listing (arXiv, proceedings,
  publisher) found by web search. The summary comes from the abstract or search excerpts, **not** from reading the paper.
* No entry has been checked against its full text yet: this session cannot open arxiv.org pages (the network change was
  saved, but the fetch tool still cannot reach the host). **Before submission, every M entry that the paper uses for a
  specific claim must be read in full**, starting with the four marked ★ (closest to our contribution).

## 1. In-context RL (ICRL): the agents we build on
| # | Reference | Level | Why it matters for us |
|---|---|---|---|
| 1 | Lee, Xie, Pacchiano, Chandak, Finn, Nachum, Brunskill. *Supervised Pretraining Can Learn In-Context Reinforcement Learning.* NeurIPS 2023. arXiv:2306.14892 | M | The Decision-Pretrained Transformer (DPT), our frozen backbone; relates DPT to posterior sampling. |
| 2 | Laskin et al. *In-context Reinforcement Learning with Algorithm Distillation.* ICLR 2023. arXiv:2210.14215 | M | Founding ICRL method; its context is a queue of the most recent transitions (= our FIFO rule). |
| 3 | Moeini, Wang, Beck, Blaser, Whiteson, Chandra, Zhang. *A Survey of In-Context Reinforcement Learning.* arXiv:2502.07978 (2025) | M | General ICRL survey; notes that one can choose what to put in the context. |
| 4 ★ | A Run, Ziluo Ding. *In-Context Reinforcement Learning under Non-Stationarity: A Survey.* arXiv:2607.11906 (July 2026) | M | Frames non-stationary ICRL as a **context-validity** problem; lists *validity-aware retrieval*, *adaptive forgetting*, *stale-context stress tests* and *finite-context theory* as **open** agenda items, and recommends last-k / full-transcript / retrieval / oracle-context baselines. Directly motivates our problem; we must check it does not already describe a belief-guided selector. |
| 5 | Son, Lee, Kim. *Distilling Reinforcement Learning Algorithms for In-Context Model-Based Planning* (DICP). ICLR 2025. arXiv:2502.19009 | M | Transformers that learn dynamics in context and plan; related to our imagined rollouts (but plans actions, not context). |
| 6 | Chen, Zhang, Subramanian, Paternain. *Filtering Learning Histories Enhances In-Context Reinforcement Learning.* arXiv:2505.15143 (2025) | M | Data filtering at **pretraining** time; ours selects context at **deployment** time. |
| 7 | Zhang, Zhang, Wang, Li, Wen. *Context Value Informed In-Context Reinforcement Learning* (CV-ICRL; arXiv v1 title *Towards Monotonic Improvement in In-Context Reinforcement Learning*). arXiv:2509.23209; NeurIPS 2026 poster page exists | M | Uses a notion of context value during training; must be read to delimit from our set-value head. |
| 8 | *Exploring Lifelong Adaptation: In-Context Reinforcement Learning in Non-Stationary Environments.* NeurIPS 2026 (poster page) | title only | Large empirical study of ICRL under abrupt and gradual drift. **Authors/arXiv id not yet verified** — do not cite until verified. |
| 9 | Zhao, Mo, Wang, Tang, Xu, Kong. *Provable Transformer Context Compression for In-Context Reinforcement Learning.* arXiv:2610.20004 (Oct 2026) | M | Theory of minimal context for in-context TD evaluation (stationary); complementary to our empirical selection. |

## 2. Context / memory selection and retrieval for sequence-model agents
| # | Reference | Level | Relation |
|---|---|---|---|
| 10 ★ | Ruihan A. Li, Shangtong Zhang, Rohan Chandra. *Downstream-Aware Context Selection for Online In-Context Reinforcement Learning.* arXiv:2609.33166 (Sep 2026); code on GitHub | M | **Closest work found.** LLM agents; a learned predictor estimates how removing each past interaction affects downstream performance, giving a deletion order and per-decision budget; goal: token savings at equal performance (driving, ScienceWorld). Overlaps with our *removal-effect* rule and with the idea of learning the value of a context set. Differences to verify in the full text: they target token cost with LLM agents, not hidden-layout change with a frozen pretrained ICRL transformer; no belief over the hidden environment or imagined rollouts is mentioned in the abstract. |
| 11 | Schmied, Paischer, Patil, Hofmarcher, Pascanu, Hochreiter. *Retrieval-Augmented Decision Transformer: External Memory for In-context RL.* CoLLAs 2025 (PMLR vol. 330). arXiv:2410.07071 | M | Retrieves similar sub-trajectories by embedding similarity; selection by relevance, not by validity under change. |
| 12 | Sridhar, Dutta, Jayaraman, Lee. *REGENT: A Retrieval-Augmented Generalist Agent That Can Act In-Context in New Environments.* ICLR 2025. arXiv:2412.04759 | M | Nearest-neighbour retrieval as context; "Retrieve and Play" baseline. |
| 13 | Isele, Cosgun. *Selective Experience Replay for Lifelong Learning.* AAAI 2018. arXiv:1802.10269 | M | Which experiences to keep in a long-term memory (surprise, reward, distribution matching, coverage) — for parameter learning, not context. |
| 14 | Schaul, Quan, Antonoglou, Silver. *Prioritized Experience Replay.* ICLR 2016. arXiv:1511.05952 | M | Priority by TD error (replay, not context). |

## 3. Beliefs, non-stationarity, change detection, imagination
| # | Reference | Level | Relation |
|---|---|---|---|
| 15 | Zintgraf et al. *VariBAD: Variational Bayes-Adaptive Deep RL via Meta-Learning.* JMLR 22 (2021); conference version ICLR 2020 (arXiv:1910.08348) | M | Policy conditioned on a learned belief over the task; we instead use a learned belief to choose the context of a frozen policy. |
| 16 | Beck, Vuorio, Liu, Xiong, Zintgraf, Finn, Whiteson. *A Survey of Meta-Reinforcement Learning.* arXiv:2301.08028 | M | Background (meta-RL / BAMDP framing). |
| 17 | Adams, MacKay. *Bayesian Online Changepoint Detection.* arXiv:0710.3742 (2007) | M | Classic run-length posterior; a natural baseline family for "which memories are still valid". |
| 18 | *Online Reinforcement Learning in Non-Stationary Context-Driven Environments* (LCPO). ICLR 2025. arXiv:2302.02182 | M (title, venue) | Parameter learning under non-stationarity with an observed context process; authors to be added after verification. |
| 19 | Weber et al. *Imagination-Augmented Agents for Deep Reinforcement Learning.* NeurIPS 2017. arXiv:1707.06203 | M | Using model-imagined rollouts to inform decisions (we use them to score context sets). |

## 4. Training the direct learned memory manager (Stage 3)
| # | Reference | Level | Relation |
|---|---|---|---|
| 20 | Ross, Gordon, Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger). AISTATS 2011, PMLR 15:627–635 | M | Our DAgger rounds. |
| 21 | Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531 (NIPS Deep Learning workshop) | M | Teacher → student distillation. |
| 22 | Cao, Qin, Liu, Tsai, Li. *Learning to Rank: From Pairwise Approach to Listwise Approach* (ListNet). ICML 2007, pp. 129–136 | M | Our listwise distillation loss. |

## 5. Novelty positioning (honest, provisional until the ★ papers are read in full)
What the verified literature already covers:
* That stale context is the core problem of non-stationary ICRL, and that validity-aware retrieval / forgetting are
  needed (#4 — stated as an **open** agenda, which supports our motivation).
* Learned, downstream-aware selection of what to keep in a bounded context (#10) — so "learning which memories to keep"
  is **not** new by itself, and our paper must cite and contrast #10 explicitly.
* Similarity-based retrieval for transformer agents (#11, #12); replay selection for parameter learning (#13, #14);
  belief-conditioned policies (#15); in-context planning (#5).

What we can claim, worded carefully ("to our knowledge", pending the full-text check):
1. Selecting the context of a **frozen** pretrained ICRL agent under **hidden, unannounced** environment change by
   scoring candidate sets with **imagined rollouts of that same agent under a learned belief** over the current
   environment (T-L-fact) — and a pre-registered confirmation that this beats point-estimate, Bayesian and fixed-rule
   selection (Stage 2), generalizes to unseen change types and beats an agent trained on change (G1).
2. An **exact-evaluation benchmark** (BoardMem) where the true return of every context set is computable, which allows
   oracle gaps, staleness decomposition and mechanism analysis — something #4 lists as missing (stale-context stress
   tests, lifecycle evaluation).
3. A pre-registered **negative result with diagnosis** for direct distillation (Stage 3).

Claims to avoid: "first to select context for ICRL", "first learned memory manager", "first to study stale context".

## 6. To do before writing related work
* Read #4, #10, #7, #8 in full (★ first); add exact quotes / section numbers for every comparison we make.
* Verify authors of #8 and #18.
* Search once more (after access works) for: "context selection" + "Decision-Pretrained Transformer"; "memory
  management" + "in-context RL"; "stale context" + transformer agent; belief-based retrieval.
