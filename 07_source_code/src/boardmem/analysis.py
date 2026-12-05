"""PRIVILEGED analysis tools (use simulator ground truth). Never used by agents or heuristics.

C2 decomposition (proposal §8.8, operationalized for the offline mixed-regime setting S1-NS):
for a selected memory M and the approximate oracle value J*:

  J* - J(M) = L_stale + L_select + residual
  L_stale  = J(refill_valid(M)) - J(M)          loss from keeping inconsistent (stale) items
  L_select = J(G_B(V_H)) - J(refill_valid(M))   loss from not keeping the most useful valid items
  residual = J* - J(G_B(V_H))                    (can be < 0 or > 0: stale items may help; greedy approx.)

with V_H = items of H consistent with the current regime and G_B = greedy selection (budget B).
For recurring regimes (A -> B -> A, current A) the *over-forgetting value* of the old A-phase
memories is  VF = J(G_B(V_H)) - J(G_B(V_H minus first-phase items)).
"""

from __future__ import annotations

import numpy as np

from .oracle import SubsetEvaluator, greedy_oracle


def refill_valid(M: list[int], cands: list[int], valid: np.ndarray, t: np.ndarray) -> list[int]:
    """Replace each inconsistent item of M by the most recent consistent item of H not in M."""
    keep = [i for i in M if valid[i]]
    pool = sorted([c for c in cands if valid[c] and c not in set(M)], key=lambda i: -int(t[i]))
    n_missing = len(M) - len(keep)
    return keep + pool[:n_missing]


def c2_decomposition(ev: SubsetEvaluator, M: list[int], cands: list[int], valid: np.ndarray,
                     t: np.ndarray, B: int, J_star: float, regime: np.ndarray | None = None,
                     recurring: bool = False) -> dict:
    JM = ev.value(M)
    J_refill = ev.value(refill_valid(M, cands, valid, t))
    V_H = [c for c in cands if valid[c]]
    J_GV, _, _ = greedy_oracle(ev, V_H, B)
    out = {"J_M": JM, "J_refill_valid": J_refill, "J_greedy_valid_only": J_GV,
           "L_stale": J_refill - JM, "L_select": J_GV - J_refill, "residual": J_star - J_GV,
           "stale_fraction": float(np.mean([0 if valid[i] else 1 for i in M])) if M else 0.0}
    if recurring and regime is not None:
        V_noA = [c for c in V_H if regime[c] != 0]
        J_noA, _, _ = greedy_oracle(ev, V_noA, B)
        out["VF_old_regime_value"] = J_GV - J_noA
    return out
