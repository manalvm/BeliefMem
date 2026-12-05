# BoardMem — oracle-grounded, validity-aware memory retention for frozen in-context RL agents

Research code accompanying `RESEARCH_PROPOSAL.md` / `PROJECT_GUIDE.md` (in `/home/user/boardmem-proposal`).
Depends on the **unmodified** Smart Dice course project, pinned at `smart_dice==1.0.0` (checked at import).

## What is implemented (Phases 1–4 of the roadmap)

| Module | Content |
|---|---|
| `env.py` | dice slips (±1, prob. p/2 each, cancelled at dice edges), goal-reaching reward (−1 per non-terminal move, 0 at goal, γ = 1, cap 4N), exact kernels from the canonical `smart_dice.rules.transition`, regime histories (A, A→B, A→B→A), consistency (validity) labels |
| `planning.py` | finite-horizon value iteration; **exact** policy evaluation (no Monte-Carlo: a frozen agent with a fixed memory is a stationary policy) |
| `agents.py` | `BayesPlanner` — information-reference agent: per-square Bayesian posterior over destinations from the memory, plans on the posterior-mean board |
| `oracle.py` | exact subset enumeration, greedy, beam, random baseline, Banzhaf-style signed utilities |
| `heuristics.py` | FIFO, latest-per-(s,a) dedup, jump-revealing priority, removal-effect (inspired by Li et al. 2026) — all causal, leakage-tested |
| `analysis.py` | privileged C2 decomposition: stale-memory loss, valid-selection loss, residual; old-regime value for A→B→A |
| `pilot.py`, `summarize.py`, `figures.py`, `stats.py` | E0/C1 experiment runner (any frozen agent), gate G1, paired bootstrap, Holm, IQM, figures |
| `dpt.py`, `dpt_eval.py` | DPT backbone (stationary and non-stationary variants), frozen DPT agent, gate-G2 ICL checks |

## Reproduce

```bash
pip install -e /home/user/smart-dice-rl && pip install -e .
```

```bash
python -m pytest -q
```

```bash
python scripts/run_pilot.py --mode full --workers 4
```

```bash
python scripts/train_dpt.py --variant stationary --seed 0
```

```bash
python scripts/run_g2.py --ckpt results/dpt/dpt_stationary_N30_seed0.pt
```

```bash
python scripts/run_pilot.py --mode dpt --agent dpt --ckpt results/dpt/dpt_stationary_N30_seed0.pt
```

On Kaggle: `python scripts/build_kaggle_bundle.py`, upload `dist/boardmem_project.zip` as a Dataset, run
`boardmem_kaggle.ipynb` (GPU accelerator for Sections 3–5).

## Open items (Phase 0, not yet verified)
* DPT architecture/action-selection details vs the official code (github.com/jon--lee/decision-pretrained-transformer).
* Full-text reading of the closest papers (only abstracts were accessible from the development environment).
