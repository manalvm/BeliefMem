"""Run modes for notebook / Kaggle execution.

* ``full``  -- the configs in ``configs/*.yaml`` UNCHANGED (original budgets, 5 seeds). Use for final results.
* ``quick`` -- a smoke test that only shrinks the *budgets*: fewer episodes, seeds and extra boards.
  Board sizes, snake/ladder counts, board seeds, rules, rewards, alpha, gamma, epsilon_start/min,
  evaluation protocol and convergence criteria are NOT changed. The only derived hyperparameter is
  ``epsilon_decay``, recomputed with the SAME documented formula used for the full configs
  (``exp(ln(epsilon_min / epsilon_start) / (0.7 * E))``) so that epsilon still reaches its floor after
  70% of the (smaller) budget. Quick-mode numbers are for verifying the pipeline only -- never report them.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

QUICK_BUDGETS = {
    "seeds": [0, 1],
    "static_episodes": {30: 300, 50: 400, 100: 600},
    "dynamic_segment_episodes": {30: 150, 50: 200, 100: 300},
    "robustness_board_seeds": [101, 102],
    "robustness_seeds": [0],
    "case_study_episodes": 300,
}


def epsilon_decay_for_budget(episodes: int, epsilon_start: float, epsilon_min: float, fraction: float = 0.7) -> float:
    """Same formula as documented in configs/algorithms.yaml."""
    return round(math.exp(math.log(epsilon_min / epsilon_start) / (fraction * episodes)), 6)


def make_run_config(base: dict, mode: str) -> dict:
    """Return the config dict (boards / algorithms / experiments) for ``mode`` ('quick' or 'full')."""
    if mode not in ("quick", "full"):
        raise ValueError("mode must be 'quick' or 'full'")
    cfg = copy.deepcopy(base)
    if mode == "full":
        return cfg
    q = QUICK_BUDGETS
    ex, al, bo = cfg["experiments"], cfg["algorithms"], cfg["boards"]
    ex["seeds"] = list(q["seeds"])
    ex["static"]["episodes"] = dict(q["static_episodes"])
    ex["dynamic"]["segment_episodes"] = dict(q["dynamic_segment_episodes"])
    ex["case_study"]["episodes"] = q["case_study_episodes"]
    ex["robustness"]["seeds"] = list(q["robustness_seeds"])
    bo["robustness_boards"]["board_seeds"] = list(q["robustness_board_seeds"])
    d = al["defaults"]
    al["epsilon_decay"] = {
        "static": {n: epsilon_decay_for_budget(e, d["epsilon_start"], d["epsilon_min"])
                   for n, e in q["static_episodes"].items()},
        "dynamic": {n: epsilon_decay_for_budget(e, d["epsilon_start"], d["epsilon_min"])
                    for n, e in q["dynamic_segment_episodes"].items()},
    }
    return cfg


def write_config_dir(cfg: dict, out_dir: str | Path) -> Path:
    """Write boards/algorithms/experiments YAMLs so scripts (e.g. demo.py) use the same active config."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("boards", "algorithms", "experiments"):
        (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg[name], sort_keys=False))
    return out
