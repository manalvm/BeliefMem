"""Exact finite-horizon planning and exact policy evaluation (no Monte-Carlo).

Key fact used throughout BoardMem: while a frozen agent plays an episode with a FIXED memory M,
it implements a fixed (stationary) policy pi_M: square -> action (or action distribution). The
expected episode return J(M) is therefore computable exactly by propagating the state
distribution through the kernel for T = 4N steps, even with dice slips.
"""

from __future__ import annotations

import numpy as np

from .env import N_ACTIONS, step_reward_vector


def greedy_policy(P: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Finite-horizon value iteration for the goal-reaching objective (gamma = 1).

    Returns the stationary greedy policy pi[s] (lowest die on ties, deterministic) w.r.t. the
    horizon-T value function, and V_T. pi[0] and pi[N] are 0 (unused)."""
    n = P.shape[0] - 1
    r = step_reward_vector(n)
    V = np.zeros(n + 1)
    Pa = P[:, 1:, :]  # (n+1, 6, n+1)
    exp_r = Pa @ r  # expected immediate reward per (s, a)
    for _ in range(horizon):
        Q = exp_r + Pa @ V
        Q[n] = 0.0
        V = Q.max(axis=1)
        V[n] = 0.0
        V[0] = 0.0
    Q = exp_r + Pa @ V
    pi = np.argmax(Q[:, :], axis=1) + 1
    pi[0] = 0
    pi[n] = 0
    return pi, V


def evaluate_policy(P: np.ndarray, pi: np.ndarray, horizon: int, start: int = 1) -> tuple[float, float]:
    """Exact expected undiscounted return and success probability of a deterministic stationary
    policy over `horizon` steps, starting at `start`. Goal is absorbing with zero reward."""
    n = P.shape[0] - 1
    r = step_reward_vector(n)
    Ppi = np.zeros((n + 1, n + 1))
    idx = np.arange(1, n)
    Ppi[idx] = P[idx, pi[idx], :]
    Ppi[n, n] = 1.0
    rpi = Ppi @ r
    rpi[n] = 0.0
    d = np.zeros(n + 1)
    d[start] = 1.0
    J = 0.0
    for _ in range(horizon):
        J += float(d @ rpi)
        d = d @ Ppi
    return J, float(d[n])


def evaluate_stochastic_policy(P: np.ndarray, probs: np.ndarray, horizon: int, start: int = 1):
    """Same as evaluate_policy for a stochastic stationary policy probs[s, a] (a = 1..6 in cols 0..5)."""
    n = P.shape[0] - 1
    r = step_reward_vector(n)
    Ppi = np.einsum("sa,sat->st", probs[:, :N_ACTIONS], P[:, 1:, :])
    Ppi[n] = 0.0
    Ppi[n, n] = 1.0
    Ppi[0] = 0.0
    rpi = Ppi @ r
    rpi[n] = 0.0
    d = np.zeros(n + 1)
    d[start] = 1.0
    J = 0.0
    for _ in range(horizon):
        J += float(d @ rpi)
        d = d @ Ppi
    return J, float(d[n])
