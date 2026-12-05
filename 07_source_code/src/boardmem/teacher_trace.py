"""Experiment C Stage 3: the Stage-2 teacher (T-L-fact) with a full trace of its beam search.

`traced_beam` is a line-by-line copy of `itmm_teacher.imagined_beam` with objective = mean imagined return; it returns
the same sets (unit-tested) plus every evaluated set with its imagined mean return and imagined failure fraction.
`stage2_teacher_inputs` rebuilds exactly the belief samples / kernels the Stage-2 script used for an instance.
Only observable information is used (history, frozen belief network, frozen DPT, history-estimated slip).
"""
from __future__ import annotations

import numpy as np

FAIL = -60.0


def traced_beam(ev, cands: list[int], B_list, width: int = 4):
    Bmax = max(B_list)
    beam: list[tuple] = [()]
    best = {B: (-np.inf, ()) for B in B_list}
    table: dict[tuple, tuple[float, float]] = {}
    groups: list[tuple[tuple, list[tuple]]] = []
    for depth in range(1, Bmax + 1):
        new = sorted({tuple(sorted(s + (c,))) for s in beam for c in cands if c not in s})
        if not new:
            break
        samp = ev.samples(new)
        scores = [float(x.mean()) for x in samp]
        for s_, x in zip(new, samp):
            table[s_] = (float(x.mean()), float((x <= FAIL).mean()))
        for s in beam:
            groups.append((s, [tuple(sorted(s + (c,))) for c in cands if c not in s]))
        order = np.argsort(scores)[::-1][:width]
        beam = [new[i] for i in order]
        top_score, top_set = scores[order[0]], new[order[0]]
        for B in B_list:
            if depth <= B and top_score > best[B][0] + 1e-12:
                best[B] = (top_score, top_set)
    return {B: v[1] for B, v in best.items()}, table, groups


def stage2_teacher_inputs(net, agent, mem, n: int, seed: int, p: float, sidx: int, n_samples: int = 32):
    """Belief marginals, the 32 factorized samples and their kernels exactly as in scripts/c_belief_stage2.py."""
    from .bayes_imagine import estimate_slip
    from .belief import learned_marginals, sample_factorized_marginals
    from .env import kernel_from_successors, successor_table_from_jumps
    p_hat = estimate_slip(mem, n)
    M = learned_marginals(net, mem, n)
    S = sample_factorized_marginals(M, n, np.random.default_rng([seed, int(p * 100), sidx, 99, 1]), n_samples)
    K = np.stack([kernel_from_successors(successor_table_from_jumps(n, {x: int(b[x]) for x in range(2, n) if b[x] != x}), p_hat) for b in S])
    return M, p_hat, K
