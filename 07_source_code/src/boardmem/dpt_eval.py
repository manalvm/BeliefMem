"""Gate G2: does the frozen DPT genuinely learn from context? (proposal §13, ICL validity checks)

On held-out TEST boards (disjoint seeds), with the true regime and exact policy evaluation:
  full      : context = the board's own history (k most recent transitions)
  empty     : no context (non-contextual floor of the same network)
  swapped   : history taken from a DIFFERENT test board (must hurt if the agent uses context)
  shuffled  : own history, random order (sensitivity to order)
  corrupted : own history with s2 replaced by uniformly random squares
  k-curve   : J for context sizes k in {0, 4, 8, 16, 32}
Also: the BayesPlanner on the same contexts (information reference) and the optimum J_opt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from smart_dice import generate_layout_family

from .agents import BayesPlanner
from .env import GOAL_REACHING_REWARDS, Regime, generate_history
from .planning import evaluate_policy, greedy_policy
from .stats import paired_bootstrap_mean_ci

COUNTS = {30: (3, 3), 50: (5, 5), 100: (8, 8)}


def icl_checks(agent, n: int, p_levels=(0.0, 0.1, 0.2), n_boards: int = 100, ks=(0, 4, 8, 16, 32),
               seed_offset: int = 300_000) -> pd.DataFrame:
    s, l = COUNTS[n]
    T = 4 * n
    rows = []
    for p in p_levels:
        regs, banks = [], []
        for b in range(n_boards):
            seed = seed_offset + b
            fam = generate_layout_family(n, s, l, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
            reg = Regime(fam[0], p)
            regs.append(reg)
            banks.append(generate_history([reg], [max(ks)], np.random.default_rng([seed, 99, int(p * 100)])))
        for b, (reg, bank) in enumerate(zip(regs, banks)):
            rng = np.random.default_rng([b, 7, int(p * 100)])
            mem = bank.public()
            J = lambda pi: evaluate_policy(reg.P, pi, T)[0]
            row = {"p": p, "board": b, "J_opt": J(greedy_policy(reg.P, T)[0])}
            K = max(ks)
            for k in ks:
                idx = list(range(K - k, K))
                row[f"J_k{k}"] = J(agent.policy(mem, idx))
            full = list(range(K))
            other = banks[(b + 1) % n_boards].public()
            row["J_full"] = row[f"J_k{K}"]
            row["J_empty"] = row["J_k0"]
            row["J_swapped"] = J(agent.policy(other, full))
            perm = rng.permutation(K)
            shuffled = {k2: v[perm] for k2, v in mem.items()}
            shuffled["t"] = mem["t"]  # keep ages/order slots, permute contents
            row["J_shuffled"] = J(agent.policy(shuffled, full))
            corrupted = dict(mem)
            corrupted["s2"] = rng.integers(2, n, size=K)
            row["J_corrupted"] = J(agent.policy(corrupted, full))
            planner = BayesPlanner(n, s + l, p)
            row["J_bayes_full"] = J(planner.policy(mem, full))
            rows.append(row)
    return pd.DataFrame(rows)


def g2_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p, g in df.groupby("p"):
        r = {"p": p, "n": len(g), "J_opt": g.J_opt.mean(), "J_full": g.J_full.mean(), "J_empty": g.J_empty.mean(),
             "J_swapped": g.J_swapped.mean(), "J_shuffled": g.J_shuffled.mean(), "J_corrupted": g.J_corrupted.mean(),
             "J_bayes_full": g.J_bayes_full.mean()}
        for name in ("empty", "swapped"):
            m, lo, hi = paired_bootstrap_mean_ci(g.J_full - g[f"J_{name}"])
            r[f"full_minus_{name}"] = m
            r[f"full_minus_{name}_ci"] = (round(lo, 3), round(hi, 3))
        ks = sorted(int(c[3:]) for c in g.columns if c.startswith("J_k"))
        r["k_curve"] = {k: round(g[f"J_k{k}"].mean(), 2) for k in ks}
        r["G2_pass"] = bool(paired_bootstrap_mean_ci(g.J_full - g.J_empty)[1] > 0 and
                            paired_bootstrap_mean_ci(g.J_full - g.J_swapped)[1] > 0)
        out.append(r)
    return pd.DataFrame(out)
