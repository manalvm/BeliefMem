"""Generalization study G1: new kinds of hidden change (never seen by the belief network) + the DPT-NS baseline.

New settings (history length H = 32, N = 30, 3 snakes + 3 ladders, same slip model):
  G-LOCAL    A -> B where B differs from A by ONE relocated jump (a local, gradual-looking change); phases 16 / 16
  G-ABC      A -> B -> C (two unannounced changes); phases 11 / 11 / 10; current layout C
  G-RANDTIME A -> B with the change at a random time: the current layout supplies k ~ U{4..28} of the 32 transitions
The original settings are delegated unchanged to `c5confirm.build_instance`.
"""
from __future__ import annotations

import numpy as np

N, H = 30, 32
NEW_SETTINGS = ["G-LOCAL", "G-ABC", "G-RANDTIME"]
CODE = {"G-LOCAL": 6, "G-ABC": 7, "G-RANDTIME": 8}


def local_change(board, rng, n: int = N, tries: int = 2000):
    """Return a valid BoardSpec equal to `board` except that ONE jump (same type) is moved to a new position."""
    from smart_dice.board import BoardSpec
    jumps = [("ladder", s, d) for s, d in board.ladders.items()] + [("snake", s, d) for s, d in board.snakes.items()]
    for _ in range(tries):
        kind, s0, d0 = jumps[int(rng.integers(len(jumps)))]
        lad = {k: v for k, v in board.ladders.items() if not (kind == "ladder" and k == s0)}
        sna = {k: v for k, v in board.snakes.items() if not (kind == "snake" and k == s0)}
        used = set(lad) | set(lad.values()) | set(sna) | set(sna.values())
        a, b = sorted(int(x) for x in rng.choice(np.arange(2, n), size=2, replace=False))
        if a in used or b in used:
            continue
        src, dst = (a, b) if kind == "ladder" else (b, a)
        if (src, dst) == (s0, d0):
            continue
        (lad if kind == "ladder" else sna)[src] = dst
        try:
            return BoardSpec(board_size=n, snakes=sna, ladders=lad)
        except Exception:
            continue
    raise RuntimeError("no valid local change found")


def build_instance_g(seed: int, setting: str, p: float):
    """Same contract as c5confirm.build_instance: (history bank, current regime, number of jumps)."""
    from smart_dice import generate_layout_family
    from . import c5confirm as A
    from .env import GOAL_REACHING_REWARDS, Regime, generate_history
    if setting not in NEW_SETTINGS:
        return A._orig_build_instance(seed, setting, p) if hasattr(A, "_orig_build_instance") else A.build_instance(seed, setting, p)
    seeds = [seed, seed + 50_000] + ([seed + 100_000] if setting == "G-ABC" else [])
    fam = generate_layout_family(N, 3, 3, seeds, rewards=GOAL_REACHING_REWARDS)
    if setting == "G-LOCAL":
        boards = [fam[0], local_change(fam[0], np.random.default_rng([seed, 606]))]
        counts = [16, 16]
    elif setting == "G-ABC":
        boards, counts = fam, [11, 11, 10]
    else:
        k = int(np.random.default_rng([seed, 808]).integers(4, 29))
        boards, counts = fam, [H - k, k]
    regs = [Regime(b, p) for b in boards]
    bank = generate_history(regs, counts, np.random.default_rng([seed, H, int(p * 100), CODE[setting]]))
    return bank, regs[-1], 6


def install():
    """Make c5confirm (and code built on it) understand the new settings in THIS process. Original files untouched."""
    from . import c5confirm as A
    if not hasattr(A, "_orig_build_instance"):
        A._orig_build_instance = A.build_instance
        A.build_instance = build_instance_g
        A.SETTINGS = list(A.SETTINGS) + [s for s in NEW_SETTINGS if s not in A.SETTINGS]
