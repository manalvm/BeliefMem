# G1 — Generalization to new kinds of hidden change + the DPT-NS baseline — PRE-REGISTRATION

Committed before any G1 board is evaluated. Code: `src/boardmem/generalization.py`, `scripts/g1_generalization.py`,
`tests/test_generalization.py` (this commit). All methods are frozen: the belief network, the Stage-2 teacher
(T-L-fact), the Stage-3 student, the comparators and both DPT backbones. **Nothing is trained or tuned.** Experiments A
and C Stages 0–3 are untouched.

## Questions
1. Does learned belief-guided memory selection still help under kinds of hidden change it was **never trained on**?
2. Is it better than simply **training the agent on changing environments** (the non-stationary DPT, DPT-NS)?

## New change types (never seen by the belief network; history length 32, N = 30, 3 snakes + 3 ladders, slips p ∈ {0, 0.1, 0.2})
* **G-LOCAL:** A → B, where B differs from A by **one** relocated ladder or snake; 16 + 16 transitions.
* **G-ABC:** A → B → C (two unannounced changes); 11 + 11 + 10 transitions; the current layout is C.
* **G-RANDTIME:** A → B with the change at a random time; the current layout supplies k ~ U{4..28} transitions.
The five original settings (S1, S1-NS, S1-REC, S1-NS-short, S1-REC-short) are also evaluated on the same boards.

## Boards and backbones
100 new boards, seeds **5,700,000 – 5,700,099** (second layouts + 50,000, third layouts + 100,000), disjoint from every
earlier range (checked in code). 8 settings × 3 slips × B ∈ {8, 16}. Backbones: stationary DPT seed 0 (as in all
earlier studies) and **DPT-NS seed 0** (trained on changing boards; SHA-256 verified). Unit: board (mean over its
conditions). Failure: J ≤ −60. Bootstrap: `c5confirm.boot` (10,000, seed 2026).

## Methods per backbone (budget B unless stated)
best fixed rule, point IMAGINE, Bayesian IMAGINE (frozen Experiment-A parameters), **T-L-fact** (Stage-2 teacher);
for the stationary DPT also T-L-fact-lite and the Stage-3 student; reference: full history (32 memories, over budget).

## Primary hypotheses (Holm over the two; supported iff Holm p < 0.05, estimate > 0 and 95 % CI lower bound > 0)
* **H1 (generalization):** on the three new change types pooled, J(DPT + T-L-fact) − J(DPT + point IMAGINE) > 0.
* **H2 (vs training on change):** on all eight settings pooled, J(DPT + T-L-fact) − J(DPT-NS + best fixed rule) > 0.

## Descriptive (reported regardless)
H1 per new setting; replication on the original settings; DPT-NS + T-L-fact − DPT-NS + best fixed rule (does the
method also help an agent trained on change?); DPT + T-L-fact − DPT-NS + T-L-fact; comparison with DPT-NS full history
(over budget); Stage-3 student − point IMAGINE on the new types; failure rates, medians, set sizes.

## Note on later studies
Seeds 5,700,000 – 5,800,099 are now used; the planned Stage-4 ranges (5,500,000+, 5,600,000+) stay disjoint from them.
