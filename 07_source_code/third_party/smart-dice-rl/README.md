# Smart Dice Board Game — Tabular Reinforcement Learning (Static Board + Dynamic Board / Challenge 3)

A reproducible, tested implementation of the course project *"Smart Dice Board Game — Learning to Win Using
Reinforcement Learning"*. In this snakes-and-ladders game the agent **chooses the dice value (1–6)** as its action.

* **Static Board Mode** (mandatory core): N = 30 / 50 / 100 with 3/3, 5/5, 8/8 snakes/ladders.
* **Dynamic Board Mode** (Challenge 3): snake and ladder *positions* change between episodes on an explicit
  schedule. N and the snake/ladder counts never change.
* Three tabular algorithms, all in NumPy: **Q-Learning, SARSA, Expected SARSA**, plus a random baseline.
* **BFS** (minimum moves) and **Value Iteration** (reward-optimal) planning references. They are used only for
  evaluation, never for training.
* Matplotlib board renderer and demo (PNG + GIF), the required plots, and report-ready tables.

The results and their interpretation are in **[`REPORT.md`](REPORT.md)**. Generated tables are in
`results/tables/` and figures in `results/figures/`.

This stage is ordinary RL. It does **not** implement In-Context RL, Transformers, memory managers, DQN, or other
research extensions. The environment, logging schema, and board/schedule abstractions are designed so those can
be added later without rewriting the environment.

---

## 1. Setup

Requires Python ≥ 3.11 (developed and tested with 3.13).

```bash
cd smart-dice-rl
```

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt && pip install -e .
```

No external dataset or download is needed. All data comes from agent–environment interaction.

## 2. Reproduce everything

**On Kaggle:** upload `dist/smart_dice_project.zip` as a Dataset and run `smart_dice_kaggle.ipynb`; see
[`KAGGLE_SETUP.md`](KAGGLE_SETUP.md). Rebuild both with `python scripts/build_kaggle_bundle.py`.

**Locally:**

```bash
python -m pytest -q
```

```bash
python scripts/run_all_experiments.py
```

`run_all_experiments.py` runs, in order: static experiments, dynamic experiments, the misalignment case study,
the robustness study, and then figure and table generation. It takes about 6 minutes on 4 CPU cores. Individual
steps:

```bash
python scripts/run_static.py                 # Static mode: 3 sizes x 3 algorithms x 5 seeds
```

```bash
python scripts/run_dynamic.py                # Dynamic mode: 3 sizes x 3 conditions x 3 algorithms x 5 seeds
```

```bash
python scripts/generate_report_figures.py    # figures + Markdown tables from the saved logs only
```

```bash
python scripts/demo.py                       # board, random/untrained/training/trained agent, Q vs SARSA, dynamic demo
```

Useful options: `--sizes 30 50`, `--seeds 0 1`, `--workers 1`, `--results-dir <dir>`, `--config-dir <dir>`.
`demo.py` also accepts `--size`, `--compare-size`, and `--no-gif`.

All runs are deterministic given the configs. The same seed produces the same board, the same Q-table, and the
same logs; `tests/test_agents.py::test_training_is_reproducible` checks this.

## 3. Project structure

```
configs/            boards.yaml, algorithms.yaml, experiments.yaml   (every parameter and seed)
src/smart_dice/
  board.py            BoardSpec (snakes, ladders, combined jumps), validation, JSON I/O
  board_generator.py  seed-controlled, bounded generate-and-validate; layout families for dynamic mode
  rules.py            THE canonical transition function (shared by env, BFS, VI, rendering)
  rewards.py          RewardConfig (professor's table by default) and EventType
  environment.py      Gymnasium env; StaticSchedule / EpisodeBoundarySchedule / StepBoundarySchedule
  agents/             base (epsilon-greedy, tie-breaking, TD skeleton), q_learning, sarsa, expected_sarsa, random
  training/           train.py (static and dynamic conditions), evaluate.py (greedy, read-only)
  planning/           bfs.py, value_iteration.py
  evaluation/         metrics.py (convergence, recovery, aggregation, 95% CI)
  visualization/      board_renderer.py, plots.py
  logs/               experience_logger.py (one schema for static and dynamic)
  experiments.py      orchestration and saving;  reporting.py: Markdown tables
  run_modes.py        Quick-test vs Full configs for the notebook (budgets only)
scripts/            run_static.py, run_dynamic.py, run_all_experiments.py, generate_report_figures.py, demo.py
tests/              117 unit tests (environment, generator, dynamic mode, agents, BFS/VI, metrics, run modes)
results/            generated outputs (see §8)
```

## 4. MDP formulation (as implemented)

| Element | Implementation |
|---|---|
| State | Current square only, `s ∈ {1..N}`. Square 1 is the start; square N is terminal. Q-table row = `s − 1`. |
| Action | Dice value `a ∈ {1..6}` chosen by the agent: `Discrete(6, start=1)`, so external action = dice value. Q-table column = `a − 1`. |
| Transition | `target = s + a`. If `target > N`, the overshoot rule applies. Otherwise the player moves to `target`, and if `target` is a snake or ladder source, it jumps once. Implemented in `rules.transition` only. |
| Reward (one event per action) | goal +100 · ladder +20 · snake −20 · normal −1 · overshoot −10 (professor's table) |
| Episode | Starts at square 1. **Terminated** on reaching N. **Truncated** (success = false, no extra penalty) after `max_steps`. `step()` after the end raises `EpisodeEndedError`. |

The agent observes **only the current square**. Layout ids, step counters, and the board map appear only in the
environment's `info` dictionary and the logs; they are never passed to the agent. A test spies on the agent
inputs to check this.

## 5. Assumptions and provisional conventions

The professor's assignment fixes the board sizes, counts, actions, reward table, and the transition order. It
explicitly leaves the invalid-move rule, the episode limit, and the convergence criterion to the students. Every
convention below is configurable in `configs/*.yaml` and was applied consistently everywhere.

| # | Topic | Professor specified | Convention used here (configurable) |
|---|---|---|---|
| 1 | Invalid move beyond N | reward −10; "define consistently whether rejected, penalised while staying, or other" | **Stay** on the square, reward −10, counts as a step (`overshoot_rule: stay`). `bounce_back` exists as an opt-in alternative. No clamping or wrapping. |
| 2 | Jump chaining | not specified | **No chaining**: at most one jump per action (`chain_jumps: false`). Default boards have no overlapping endpoints, so chaining cannot occur on them anyway. |
| 3 | Episode limit | "a configured limit" | `max_steps = 4N`. Truncation gives no extra penalty. |
| 4 | TD target at truncation | — | True termination uses a zero bootstrap. Truncation **bootstraps from s′** for all three algorithms (`bootstrap_on_truncation: true`), because the time limit is not part of the observed state. For SARSA, a′ is sampled from the behaviour policy at s′ and not executed. |
| 5 | Snake/ladder positions | not specified | Seed-controlled generator. Endpoints are never 1 or N, sources are unique, endpoints don't overlap, and the goal must be reachable (BFS). Each board is saved as JSON. |
| 6 | **Reward/goal alignment of boards** | not specified | **Important; see below.** By default the generator only accepts boards whose reward-optimal policy (VI, γ = 0.99) reaches the goal (`require_goal_aligned: true`). |
| 7 | Convergence criterion | "define the criterion used" | First greedy-evaluation checkpoint (every 5 episodes) starting **5 consecutive checkpoints** with 100% success and reward within **5% of the VI reference**. A secondary criterion requires successful-path length to equal the BFS minimum. NaN if never reached. |
| 8 | Hyperparameters | not specified | α = 0.1, γ = 0.99, ε from 1.0 to 0.01, decaying multiplicatively per episode so the floor is reached at 70% of the budget. Q initialised to 0. Random tie-breaking. |
| 9 | Third algorithm | "at least three RL approaches" | Expected SARSA (model-free). BFS and VI are references, not RL algorithms. |
| 10 | Dynamic schedule | "change positions between episodes" | 3 layouts (A, B, C) × E episodes each. Layout A equals the static board. In the main condition, Q-table **and ε schedule** carry over (ε is not reset). |

### Why the goal-alignment constraint exists (assumption 6)

Under the professor's reward table, a ladder → ladder → snake cycle earns +20 +20 −20 −1 = **+19 per lap**. On
such a board the policy that maximises discounted return loops forever instead of finishing. With γ = 0.99,
this happens for **16% / 38% / 75%** of random 30 / 50 / 100 boards (measured on 300 seeds each). On those boards
the professor's "success rate" metric would measure reward hacking rather than learning. The rules and rewards are
**not** modified. Instead, the generator rejects such layouts by default, and the
`results/case_study_misaligned/` experiment shows what happens on one of them: Q-Learning learns the loop and
gets 0% success. This is question #1 for the professor (§10).

## 6. Algorithms

All three share `agents/base.py` (Q-table, ε-greedy, tie-breaking, decay, terminal and truncation handling) and
differ only in the bootstrap term:

* **Q-Learning:** `r + γ max_a' Q(s′,a′)`. The next action is chosen *after* the update.
* **SARSA:** `r + γ Q(s′,a′)`, where a′ is drawn from the ε-greedy behaviour policy *before* the update and is
  the action actually executed next.
* **Expected SARSA:** `r + γ Σ_a′ π(a′|s′) Q(s′,a′)`, where π is the current ε-greedy policy. The greedy
  probability mass (1−ε) is split equally among all tied maximal actions.

Greedy evaluation (`training/evaluate.py`) uses ε = 0, no updates, and no decay. It runs in its own static
environment with a separate RNG used only for tie-breaking. A built-in assertion checks that the Q-table and ε
are unchanged after evaluation. Because the board and the greedy policy are deterministic, repeated evaluation
episodes differ only through random tie-breaking among equal Q-values.

## 7. Dynamic Board Mode (Challenge 3)

* `EpisodeBoundarySchedule(layouts, segment_lengths)`: the layout changes only in `reset()`. Every layout must
  have the same N and exact snake/ladder counts (enforced). Each change is logged as a `LayoutChangeEvent`.
* Conditions, which are never mixed in the results:
  * `continual`: the same Q-table carries across changes. This is ordinary RL adaptation, **not ICRL**.
  * `reset_on_change`: an explicit baseline that re-initialises Q and ε at each change. It relies on oracle
    knowledge of when the change happens.
  * `fixed_policy`: the no-adaptation baseline. It learns on layout A, then acts greedily with frozen Q.
  * Random policy baseline: evaluated on every layout.
* At every change the trainer evaluates on the old layout (`pre_change`), switches, and evaluates on the new
  layout **before any learning** on it (`post_change`). BFS and VI references are recomputed for each layout.
* The optional within-lifetime test (`StepBoundarySchedule`, condition `continual_step`) changes the layout
  atomically between actions at configured global step indices, without moving the player. It is implemented and
  tested but **disabled by default** (`experiments.yaml → dynamic.step_boundary_test.enabled`).
* **Partial observability:** the agent sees only its square. Under changing hidden layouts the same square can
  lead to different outcomes, so dynamic mode is **non-Markovian** from the agent's point of view. Tabular
  Q-Learning carries no optimality guarantee here; dynamic results are empirical adaptation measurements only.

## 8. Outputs (`results/`)

| Path | Content |
|---|---|
| `boards/*.json` | every board/layout: board_id, size, snakes, ladders, generation_seed, generation_version, layout_version |
| `static/N{N}/{algo}/seed{s}/` | `episodes.csv.gz`, `evaluations.csv.gz`, `transitions.csv.gz`, `q_table.npy`, `policy.csv`, `run_config.yaml` |
| `dynamic/N{N}/{condition}/{algo}/seed{s}/` | the same files, plus `layout_changes.csv` and `q_end_layout{k}.npy` (Q at the end of each layout) |
| `static/summary_runs.csv`, `summary_aggregate.csv` | per-run and per-(N, algorithm) metrics (mean, sd, 95% CI, n defined) |
| `static/references.csv`, `dynamic/references.csv` | BFS path / minimum moves, VI path / reward per layout |
| `*/random_baseline.csv` | random policy, 1000 games per board/layout |
| `dynamic/change_metrics.csv`, `change_aggregate.csv`, `segment_*.csv` | pre/post/drop/recovery per change |
| `static_robustness/`, `case_study_misaligned/` | supplementary studies |
| `figures/*.png`, `tables/*.md`, `demo/*.png|gif` | report figures, tables, and demo |

Transition log columns: `run_id, board_id, layout_version, mode, condition, algorithm, seed, episode_id, step_id,
global_step, state, action, target_square, next_state, reward, event_type, terminated, truncated, success,
epsilon, updates_enabled`. The schema is identical in static and dynamic modes.

The full `results/` directory is about 230 MB, mostly transition logs. Set `logging.log_transitions: false` to
skip them.

## 9. Limitations

* **Single board per required size.** The headline static results come from one fixed board per size. The
  robustness study adds 10 boards per size but still trains and evaluates on the same board. **No claim of
  generalisation to unseen boards is made.**
* **The core problem is easy.** It is deterministic with ≤ 100 states and 6 actions. Greedy policies become
  optimal on the required boards within a few dozen episodes, so differences between algorithms only appear on
  some boards (robustness study) and in the dynamic and misaligned settings.
* **The goal-alignment board filter** restricts the distribution of boards. Results on unrestricted boards would
  differ, as the case study shows.
* **Dynamic mode** keeps ε at its floor (0.01) after layout A in the continual condition. Adaptation therefore
  relies on very little exploration, which explains much of the continual-vs-reset gap. Resetting ε on change
  would require knowing when the change happened (oracle information). Only one schedule (3 equal segments) and
  one layout family per size were run.
* **Evaluation episodes** are near-deterministic (n = 10 per checkpoint). Variability comes from seeds, not from
  evaluation noise.
* The confidence intervals use a Student-t table over 5 seeds and are wide.

## 10. Open questions for the professor

1. **Reward/goal misalignment:** with the given rewards, many boards make "loop forever" reward-optimal. Should
   such boards be excluded (our default), should the reward table change (e.g. ladder reward only once per
   ladder), or should the misalignment itself be studied?
2. Is "stay in place, −10" the intended invalid-move rule (the alternatives are rejecting the action or
   bouncing back)?
3. Should jumps chain if a ladder ends on another jump's source (our boards avoid this)?
4. Which episode limit is intended (we use 4N)?
5. Which objective should be compared with BFS: minimum moves (BFS) or maximum return (VI)? We report both.
6. In Challenge 3, may the agent be told *that* the board changed (allowing an ε reset), or must it detect this
   itself?
7. The report questions are numbered 5–14. Are questions 1–4 missing from the handout?
