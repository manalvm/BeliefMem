"""C4: observable structure-aware memory features (exploratory).

Everything here is computed from the PUBLIC history arrays (s, a, r, s2, t), the board size N and the
frozen agent's own outputs -- never from the true board, regime ids, validity labels or the slip level.

Slip-agnostic jump inference: the intended landing square of an item is x = s + a. With action slips the
real landing can be x - 1, x or x + 1 (the slip level is unknown to the agent), so an item is JUMP
EVIDENCE iff it did not overshoot (s2 != s) and s2 is not in {x - 1, x, x + 1}. Its jump key is the
destination s2 (one key per observed snake/ladder); its estimated source square is x.
Jumps that move by exactly one square are indistinguishable from a slip and are not detected.
"""

from __future__ import annotations

import numpy as np

from .env import successor_table_from_jumps
from .manager import PUBLIC_KEYS

STRUCT_NAMES = ["jump_ev", "jump_up", "jump_down", "jump_mag", "log_jump_support", "newest_of_jump", "x_pos",
                "sq_newer_conflict", "sq_older_conflict", "log_n_same_x", "est_visit_s", "est_visit_x",
                "jump_value", "claim_is_current_estimate"]
SET_NAMES = ["same_jump_in_S", "same_sa_in_S", "same_x_in_S", "conflict_x_in_S"]
ASSUMED_SLIP = 0.1  # smoothing of the estimated visitation only (a modelling assumption, not the true p)


def _arrays(mem):
    if set(mem) - set(PUBLIC_KEYS):
        raise ValueError(f"structure features may only see public memory fields, got {sorted(mem)}")
    return tuple(np.asarray(mem[k]).astype(np.int64) for k in ("s", "a", "s2", "t"))


def jump_evidence(mem: dict, n: int):
    s, a, s2, t = _arrays(mem)
    x = s + a
    over = x > n
    plain = (np.abs(s2 - x) <= 1) | (s2 == s) | (s2 == n)
    jump = ~over & ~plain
    return jump, x, s2


def estimated_successors(mem: dict, n: int, override: tuple[int, int] | None = None) -> np.ndarray:
    """Deterministic successor table F[s, a] of the board reconstructed from the history: for each square x
    the NEWEST observation landing-intent x decides 'jump to s2' or 'plain'. Unobserved squares are plain.
    override=(x, dest) forces square x (dest = x means plain)."""
    s, a, s2, t = _arrays(mem)
    jump, x, _ = jump_evidence(mem, n)
    est = {}
    for i in np.argsort(t, kind="stable"):  # newest last -> wins
        if x[i] <= n and s2[i] != s[i]:
            est[int(x[i])] = int(s2[i]) if jump[i] else int(x[i])
    if override is not None:
        est[override[0]] = override[1]
    F = successor_table_from_jumps(n, {xx: d for xx, d in est.items() if xx < n})
    return F


def steps_to_goal(F: np.ndarray, n: int) -> np.ndarray:
    """Shortest number of moves to N on the deterministic estimated board (cap 4N)."""
    INF = 4 * n
    D = np.full(n + 1, INF, dtype=np.int64)
    D[n] = 0
    for _ in range(n + 1):
        D_new = D.copy()
        for sq in range(1, n):
            D_new[sq] = min(INF, 1 + min(D[F[sq, d]] for d in range(1, 7)))
        if np.array_equal(D_new, D):
            break
        D = D_new
    return D


def estimated_visitation(F: np.ndarray, pi: np.ndarray, n: int) -> np.ndarray:
    """Occupancy of the agent's own (full-history) policy pi on the estimated board, with ASSUMED_SLIP
    smoothing, from square 1 for 4N steps; normalized to sum 1 over squares."""
    from .env import kernel_from_successors
    P = kernel_from_successors(F, ASSUMED_SLIP)
    d = np.zeros(n + 1); d[1] = 1.0
    occ = np.zeros(n + 1)
    for _ in range(4 * n):
        occ += d
        nxt = np.zeros(n + 1)
        for sq in range(1, n):
            if d[sq] > 0:
                nxt += d[sq] * P[sq, int(pi[sq])]
        nxt[n] += d[n]
        d = nxt
    occ[n] = 0
    return occ / max(occ.sum(), 1e-12)


def structure_features(mem: dict, n: int, policy_full: np.ndarray | None = None) -> np.ndarray:
    """(|H|, len(STRUCT_NAMES)) features. `policy_full`: the frozen agent's greedy policy with the whole
    history in context (its own output); without it, visitation uses the reconstructed-board optimum."""
    s, a, s2, t = _arrays(mem)
    m = len(s)
    jump, x, dest = jump_evidence(mem, n)
    F = estimated_successors(mem, n)
    if policy_full is None:
        D = steps_to_goal(F, n)
        policy_full = np.ones(n + 1, dtype=np.int64)
        for sq in range(1, n):
            policy_full[sq] = 1 + int(np.argmin([D[F[sq, d]] for d in range(1, 7)]))
    visit = estimated_visitation(F, policy_full, n)
    Xs = np.zeros((m, len(STRUCT_NAMES)), dtype=np.float32)
    valid_x = (x <= n) & (s2 != s)
    jv_cache: dict = {}
    for i in range(m):
        Xs[i, 0] = jump[i]
        Xs[i, 1] = jump[i] and dest[i] > x[i]
        Xs[i, 2] = jump[i] and dest[i] < x[i]
        Xs[i, 3] = abs(dest[i] - x[i]) / n if jump[i] else 0.0
        same_jump = jump & (dest == dest[i]) if jump[i] else np.zeros(m, bool)
        Xs[i, 4] = np.log1p(same_jump.sum())
        Xs[i, 5] = bool(jump[i]) and not np.any(same_jump & (t > t[i]))
        Xs[i, 6] = min(x[i], n) / n
        same_x = valid_x & (x == x[i]) if valid_x[i] else np.zeros(m, bool)
        Xs[i, 7] = np.any(same_x & (t > t[i]) & (s2 != s2[i]))
        Xs[i, 8] = np.any(same_x & (t < t[i]) & (s2 != s2[i]))
        Xs[i, 9] = np.log1p(same_x.sum())
        Xs[i, 10] = visit[s[i]] * n
        Xs[i, 11] = visit[x[i]] * n if x[i] <= n else 0.0
        if valid_x[i]:
            claim = int(dest[i]) if jump[i] else int(x[i])
            key = (int(x[i]), claim)
            if key not in jv_cache:  # value (in moves from the start) of believing this item's claim
                Fc = estimated_successors(mem, n, override=key)
                Fp = estimated_successors(mem, n, override=(int(x[i]), int(x[i])))
                jv_cache[key] = (steps_to_goal(Fp, n)[1] - steps_to_goal(Fc, n)[1]) / n
            Xs[i, 12] = jv_cache[key]
            Xs[i, 13] = F[min(s[i], n - 1), a[i]] == claim if s[i] + a[i] <= n else 0.0
    return Xs


def pair_relations(mem: dict, n: int) -> np.ndarray:
    """(4, m, m) bool relations used for set-conditional inputs and redundancy:
    same jump key (both jump evidence), same (s, a), same intended square x, conflicting claim about x."""
    s, a, s2, t = _arrays(mem)
    jump, x, dest = jump_evidence(mem, n)
    valid_x = (x <= n) & (s2 != s)
    eye = np.eye(len(s), dtype=bool)
    R = np.zeros((4, len(s), len(s)), dtype=bool)
    R[0] = jump[:, None] & jump[None, :] & (dest[:, None] == dest[None, :])
    R[1] = (s[:, None] == s[None, :]) & (a[:, None] == a[None, :])
    R[2] = valid_x[:, None] & valid_x[None, :] & (x[:, None] == x[None, :])
    R[3] = R[2] & (s2[:, None] != s2[None, :])
    R[:, eye] = False
    return R


def set_features(pair: np.ndarray, chosen: list[int]) -> np.ndarray:
    """(m, 4): does the already-selected set S contain an item related to each candidate."""
    if not chosen:
        return np.zeros((pair.shape[1], pair.shape[0]), dtype=np.float32)
    return pair[:, :, chosen].any(-1).T.astype(np.float32)


def jump_cover(mem, cands, B, n=None, agent=None, **_):
    """Non-learned structure-aware heuristic (C4 baseline): newest evidence of each distinct observed jump
    first, ordered by estimated visitation of its source square under the agent's full-history policy;
    then the newest item per intended square x (by visitation); then the rest by recency."""
    s, a, s2, t = _arrays(mem)
    jump, x, dest = jump_evidence(mem, n)
    pol = agent.policy(mem, list(cands)) if agent is not None else None
    F = estimated_successors(mem, n)
    if pol is None:
        D = steps_to_goal(F, n)
        pol = np.ones(n + 1, dtype=np.int64)
        for sq in range(1, n):
            pol[sq] = 1 + int(np.argmin([D[F[sq, d]] for d in range(1, 7)]))
    visit = estimated_visitation(F, pol, n)
    rec = sorted(cands, key=lambda i: -int(t[i]))
    first, seen = [], set()
    for i in sorted([i for i in rec if jump[i]], key=lambda i: (-visit[min(x[i], n)], -int(t[i]))):
        if int(dest[i]) not in seen:
            seen.add(int(dest[i])); first.append(i)
    second, seen_x = [], set()
    for i in sorted([i for i in rec if i not in set(first) and x[i] <= n],
                    key=lambda i: (-visit[min(x[i], n)], -int(t[i]))):
        if int(x[i]) not in seen_x:
            seen_x.add(int(x[i])); second.append(i)
    rest = [i for i in rec if i not in set(first) | set(second)]
    return (first + second + rest)[:B]
