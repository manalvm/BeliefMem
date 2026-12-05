"""G-SLIPSHIFT: the dice dynamics change during the history (pre-registered: G_SLIPSHIFT.md).

The slip probability changes once, at the midpoint (16 + 16 transitions), from p_old to the current p:
  p = 0.0 <- p_old = 0.2  (dice become reliable)   p = 0.1 <- p_old = 0.0   p = 0.2 <- p_old = 0.0  (dice become noisy)
  G-SLIP         same layout A in both phases (only the dynamics change)
  G-SLIP-LAYOUT  layout A with p_old, then layout B with p (dynamics and layout change together)
Every method (and the belief network) assumes ONE stationary slip estimated from the whole history: never seen before.
Layouts: generate_layout_family(seed), second layout seed + 50,000. Original and G1 settings are delegated unchanged."""
from __future__ import annotations

import numpy as np

N, H = 30, 32
SLIP_SETTINGS = ["G-SLIP", "G-SLIP-LAYOUT"]
CODE = {"G-SLIP": 9, "G-SLIP-LAYOUT": 10}
P_OLD = {0.0: 0.2, 0.1: 0.0, 0.2: 0.0}


def build_instance_s(seed: int, setting: str, p: float):
    from smart_dice import generate_layout_family
    from . import c5confirm as A
    from .env import GOAL_REACHING_REWARDS, Regime, generate_history
    if setting not in SLIP_SETTINGS:
        return A._pre_slip_build_instance(seed, setting, p)
    fam = generate_layout_family(N, 3, 3, [seed, seed + 50_000], rewards=GOAL_REACHING_REWARDS)
    boards = [fam[0], fam[0]] if setting == "G-SLIP" else fam
    regs = [Regime(boards[0], P_OLD[float(p)]), Regime(boards[1], float(p))]
    bank = generate_history(regs, [16, 16], np.random.default_rng([seed, H, int(p * 100), CODE[setting]]))
    return bank, regs[-1], 6


def install():
    """G1 settings first (unchanged), then the slip settings; in-process only, original files untouched."""
    from . import c5confirm as A
    from .generalization import install as g1_install
    g1_install()
    if not hasattr(A, "_pre_slip_build_instance"):
        A._pre_slip_build_instance = A.build_instance
        A.build_instance = build_instance_s
        A.SETTINGS = list(A.SETTINGS) + [s for s in SLIP_SETTINGS if s not in A.SETTINGS]
