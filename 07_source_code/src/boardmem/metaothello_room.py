"""G3-MO feasibility ("room") check — generator statistics only: NO agent is trained and NO selection method is run.

Question: in MetaOthello histories with an unannounced rule change, how often is the CURRENT rule identifiable from the
history while the point belief (BoardMem's point IMAGINE belief) gets it wrong? Only in those instances can a better
belief (Bayesian / learned) change the memory selection. Dark Room had 0.5 % such instances at H = 32 (3.6 % at H = 100).

History = H transitions, each from a uniformly random step of a fresh random game of the phase's rule (the DPT-style
random roll-in). Settings and phase lengths are BoardMem's own (S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short).

Beliefs (each transition i gives C_i = the set of rules consistent with it):
  * oracle (ideal change-aware belief that knows where the last change happened): intersection of C_i over the
    current phase == {current rule}  -> "identifiable";
  * point (newest decisive): the newest transition with |C_i| = 1 decides; none -> no information;
  * point-elim (a stronger point belief): walk back from the newest transition intersecting C_i until one rule is
    left; stop before the intersection would become empty;
  * Bayes (change-robust, tau): L_i(v) = (1 - rho_i) 1[v in C_i] + rho_i |C_i| / 3, rho_i = 1 - exp(-age_i / tau),
    uniform prior; correct iff the unique argmax is the current rule.
room = identifiable AND belief wrong (or uninformative).

Stakes (also agent-free): on query positions of the current rule, a player that acts greedily (max disc difference)
under a believed rule v; illegal-move rate and value regret against acting under the true rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metaothello_env as E

SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
NV = len(E.VARIANTS)


def phases(H: int, setting: str) -> list[int]:
    """BoardMem's own phase lengths (identical to boardmem.c4.phases)."""
    return {"S1": [H], "S1-NS": [H // 2, H - H // 2], "S1-REC": [H // 3, H // 3, H - 2 * (H // 3)],
            "S1-NS-short": [H - 4, 4], "S1-REC-short": [(H - 4) // 2, H - 4 - (H - 4) // 2, 4]}[setting]


def rules_for(setting: str, rng) -> list[int]:
    a, b = (int(x) for x in rng.choice(NV, 2, replace=False))
    return {"S1": [a], "S1-NS": [a, b], "S1-NS-short": [a, b], "S1-REC": [a, b, a], "S1-REC-short": [a, b, a]}[setting]


def build_pool(n_games: int, seed: int, log=print) -> dict:
    """Per rule: consistency masks of all non-pass transitions of n_games random games (+ game id, for splitting)."""
    pool = {}
    for vi, v in enumerate(E.VARIANTS):
        rng = np.random.default_rng([seed, vi])
        C, gid, Q = [], [], []
        for g in range(n_games):
            for (b, c, m, a, step) in E.random_game(v, rng):
                C.append(E.consistent(b, c, m, a)); gid.append(g); Q.append((b, c))
            if (g + 1) % max(1, n_games // 5) == 0:
                log(f"[pool] {v}: {g + 1}/{n_games} games")
        pool[v] = {"C": np.array(C), "game": np.array(gid), "pos": Q}
    return pool


def informativeness(pool: dict) -> pd.DataFrame:
    rows = []
    for v, P in pool.items():
        C = P["C"]
        rows.append({"rule": v, "transitions": len(C),
                     "consistent with own rule (sanity, must be 100%)": 100 * C[:, E.VARIANTS.index(v)].mean(),
                     **{f"also consistent with {w}": 100 * C[:, j].mean() for j, w in enumerate(E.VARIANTS) if w != v},
                     "decisive (only own rule)": 100 * (C.sum(1) == 1).mean()})
    return pd.DataFrame(rows).round(1)


def point_belief(C: np.ndarray) -> int | None:
    for i in range(len(C) - 1, -1, -1):
        if C[i].sum() == 1:
            return int(np.argmax(C[i]))
    return None


def point_elim(C: np.ndarray) -> int | None:
    cur = np.ones(NV, bool)
    for i in range(len(C) - 1, -1, -1):
        nxt = cur & C[i]
        if not nxt.any():
            break
        cur = nxt
        if cur.sum() == 1:
            return int(np.argmax(cur))
    return None


def bayes(C: np.ndarray, tau: float) -> int | None:
    m = len(C)
    age = np.arange(m)[::-1].astype(float)
    rho = 1.0 - np.exp(-age / tau) if np.isfinite(tau) else np.zeros(m)
    p0 = C.sum(1, keepdims=True) / NV
    lp = np.log((1 - rho[:, None]) * C + rho[:, None] * p0 + 1e-300).sum(0)
    top = np.flatnonzero(lp >= lp.max() - 1e-12)
    return int(top[0]) if len(top) == 1 else None


def instances(pool: dict, H: int, n: int, seed: int) -> pd.DataFrame:
    rows = []
    for si, st in enumerate(SETTINGS):
        for i in range(n):
            rng = np.random.default_rng([seed, H, si, i])
            rules = rules_for(st, rng)
            parts = []
            for r, k in zip(rules, phases(H, st)):
                Cv = pool[E.VARIANTS[r]]["C"]
                parts.append(Cv[rng.choice(len(Cv), k, replace=False)])
            C = np.concatenate(parts)
            cur, last = rules[-1], parts[-1]
            ident = bool(np.array_equal(last.all(0), np.eye(NV, dtype=bool)[cur]))
            row = {"H": H, "setting": st, "i": i, "pair": "->".join(E.VARIANTS[r] for r in rules[-2:]) if len(rules) > 1
                   else E.VARIANTS[cur], "identifiable": ident,
                   "point_ok": point_belief(C) == cur, "point_elim_ok": point_elim(C) == cur}
            for tau in (8.0, 16.0, 32.0, np.inf):
                row[f"bayes{tau:g}_ok"] = bayes(C, tau) == cur
            rows.append(row)
    R = pd.DataFrame(rows)
    for b in ("point", "point_elim", "bayes16", "bayesinf"):
        R[f"room_vs_{b}"] = R.identifiable & ~R[f"{b}_ok"]
    return R


def stakes(pool: dict, n_pos: int, seed: int) -> pd.DataFrame:
    """Greedy play under a believed rule, evaluated under the true rule, on positions of the true rule."""
    rng = np.random.default_rng(seed)
    rows = []
    for ti, t in enumerate(E.VARIANTS):
        pos = pool[t]["pos"]
        for j in rng.choice(len(pos), min(n_pos, len(pos)), replace=False):
            b, c = pos[j]
            best = E.greedy_move(b, c, t)
            if best is None:
                continue
            vbest = E.disc_diff(E.apply(b, c, best, t), c)
            for v in E.VARIANTS:
                m = E.greedy_move(b, c, v)
                legal = m is not None and E.is_valid(b, c, *divmod(m, E.N), t)
                val = E.disc_diff(E.apply(b, c, m, t), c) if legal else np.nan
                rows.append({"true": t, "believed": v, "illegal": not legal, "regret": vbest - val if legal else np.nan,
                             "same_move": m == best})
    S = pd.DataFrame(rows)
    return S.groupby(["true", "believed"]).agg(illegal_pct=("illegal", lambda x: 100 * x.mean()),
                                               regret_if_legal=("regret", "mean"),
                                               same_move_pct=("same_move", lambda x: 100 * x.mean()),
                                               n=("illegal", "size")).round(2).reset_index()


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
