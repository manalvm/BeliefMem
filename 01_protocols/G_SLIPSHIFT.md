# G-SLIPSHIFT — the dice dynamics change during the history — PRE-REGISTRATION

Committed before any G-SLIPSHIFT board is evaluated (the quick pipeline check ran only on reserved seeds 9,670,000+).
Code: `src/boardmem/slipshift.py`, `scripts/g_slipshift.py`, `tests/test_slipshift.py` (this commit). Every method is
frozen (belief network, Stage-2 teacher T-L-fact, Stage-3 student, comparators, DPT seed 0 and DPT-NS seed 0).
**Nothing is trained or tuned.** All earlier experiments and G1 are untouched.

## Question
In every earlier study the slip probability p was unknown but **stationary**; only the layout changed. Here the
**dynamics themselves change**: p changes once, at the midpoint (16 + 16 transitions). Every method (and the belief
network) assumes one stationary slip estimated from the whole history, so this is a kind of change none of them models.
Does learned belief-guided memory selection still help?

## Settings (N = 30, 3 snakes + 3 ladders, history 32)
* **G-SLIP:** the same layout in both phases; only p changes.
* **G-SLIP-LAYOUT:** layout A with p_old, then layout B with p (dynamics and layout change together).
* Current slip p ∈ {0, 0.1, 0.2} with p_old = 0.2, 0.0, 0.0 respectively (0.2 → 0: the dice become reliable;
  0 → 0.1 and 0 → 0.2: the dice become noisy). True return J is evaluated on the current layout with the current p.

## Boards
100 new boards, seeds **5,900,000 – 5,900,099** (second layouts + 50,000), disjoint from every earlier and planned range
(checked in code). 2 settings × 3 slips × B ∈ {8, 16} = 600 instances. Unit: board (mean over its conditions).
Failure: J ≤ −60. Bootstrap: `c5confirm.boot` (10,000, seed 2026).

## Methods
Exactly the G1 job (both backbones: best fixed rule, point IMAGINE, Bayesian IMAGINE, T-L-fact; DPT only: T-L-fact-lite,
Stage-3 student; full history as over-budget reference), plus two DPT-only **references** that are not methods:
the history-estimated slip p̂ and **T-L-fact with the true current slip** in its kernels (same belief samples), which
measures how much the stationary-slip assumption costs.

## Primary hypotheses (Holm over the two; supported iff Holm p < 0.05, estimate > 0 and 95 % CI lower bound > 0)
* **H1:** pooled over both settings, J(DPT + T-L-fact) − J(DPT + point IMAGINE) > 0.
* **H2:** pooled, J(DPT + T-L-fact) − J(DPT-NS + best fixed rule) > 0.

## Descriptive (reported regardless)
H1 per setting and per slip direction; true-slip T-L-fact − T-L-fact; student − point IMAGINE; DPT-NS + T-L-fact −
DPT-NS + best fixed rule; T-L-fact − Bayesian IMAGINE; p̂ by setting and direction; failure rates, medians, set sizes.

## Seed note
Seeds 5,900,000 – 5,950,099 are now used.
