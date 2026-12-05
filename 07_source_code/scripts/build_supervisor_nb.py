"""Build + execute notebooks/BoardMem_Results_for_Supervisor.ipynb: one presentation notebook that walks through every
BoardMem experiment in order, reading ONLY the saved original result files (no experiment is rerun).
Usage: python scripts/build_supervisor_nb.py"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# BeliefMem — results of all experiments (presentation for the supervisor)

*BeliefMem: Learned Belief-Guided Memory Selection for Non-Stationary In-Context Reinforcement Learning. The benchmark is called BoardMem.*

**Research question.** A frozen in-context RL agent (a Decision-Pretrained Transformer, DPT) plays a Snakes-and-Ladders
board whose layout can change without warning. It may keep only **B = 8 or 16** of its 32 past observations as memory.
*Which memories should it keep?*

**How to read this notebook.** Each section is one experiment, in the order they were done; every result led to the
next experiment. Each section states **the question, what was done, the result, and its status**:
**CONFIRMATORY** = protocol and decision rule committed to git before running, evaluated once on untouched boards;
**VALIDATION** = gate on validation boards; **EXPLORATORY** = hypothesis-generating only.
All numbers are read from the original result files of the project (nothing is rerun here); the last section lists
the Kaggle notebook that reproduces each experiment from scratch.

Return **J** = minus the expected number of moves to the goal (closer to 0 is better). A game with J ≤ −60 is a
**catastrophic failure** (the agent is stuck in a snake loop).
""")
code(r"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
warnings.filterwarnings("ignore")
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "reference").is_dir() and (p / "results").is_dir())
R, REF = ROOT / "results", ROOT / "reference"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
INK, MUTED, BLUE, ORANGE, GREEN, GRAY = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9})
J = lambda p: json.loads(Path(p).read_text())
ci = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"

def boot(d, n=10_000, seed=2026):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.quantile(m, [0.025, 0.975])

def method_plot(rows, title, highlight=(), order=None):
    W = rows.groupby(["board", "method"]).J.mean().unstack()
    order = order or W.mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 1.1))
    for i, m in enumerate(order):
        mu, lo, hi = boot(W[m].dropna()); c = BLUE if m in highlight else GRAY
        ax.plot([lo, hi], [i, i], color=c, lw=2); ax.plot(mu, i, "o", ms=7, color=c, mec="#fcfcfb", mew=2)
        ax.text(hi, i - 0.25, f" {mu:.2f}", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), order); ax.invert_yaxis(); ax.grid(axis="x", color="#e4e3df"); ax.set_axisbelow(True)
    ax.set_xlabel("mean true return J per board, 95% board-bootstrap CI (higher is better)")
    ax.set_title(title, loc="left", fontsize=10, color=INK); fig.tight_layout(); plt.show()
print("project root:", ROOT)
""")

md("## 0. Overview of all experiments")
code(r"""
S3R, S3B = J(R / "c_dlmm_stage3_kaggle/report.json"), J(R / "c_dlmm_hybrid_explore/report.json")
A, T, S0, S1, S2 = (J(R / "experiment_A_full/report.json"), J(R / "c_teacher_test/report.json"), J(R / "c_belief_stage0/report.json"),
                    J(R / "c_belief_stage1/report.json"), J(R / "c_belief_stage2/report.json"))
c1 = pd.read_csv(REF / "c1_dpt/oracle_gap.csv")
ov = [
 ("1", "DPT training + G2", "Does the frozen DPT actually use its memory?", "VALIDATION gate", "PASSED (18/18 checks)", "own memory -3.8 vs none -23.5 moves (p=0)"),
 ("2", "C1 / C2", "Is choosing memories worth it? Why do heuristics lose?", "VALIDATION gate", f"PASSED ({int(c1.gate_pass.sum())}/{len(c1)} configs)", f"normalised gap rho {c1.rho.min():.2f}-{c1.rho.max():.2f}"),
 ("3", "C3, C4, C5", "Can a network learn to choose memories directly from oracle signals?", "CONFIRMATORY (C3) / VALIDATION / EXPLORATORY", "FAILED (5 designs)", "no learned manager beat the best heuristic"),
 ("4", "IMAGINE (point / Bayesian, B1)", "Does choosing by imagined return help?", "VALIDATION + test", "small gain; Bayesian part not confirmed in Study 1", "point IMAGINE +0.40 vs rule"),
 ("5", "Experiment A", "Does a Bayesian belief beat the simple belief? (1,200 boards)", "CONFIRMATORY", A["H1_primary"]["decision"].upper(), f"+{A['H1_primary']['estimate']:.2f} moves {ci(A['H1_primary']['ci95'])}"),
 ("6", "Teacher test", "Is imagined search limited by the belief about the board?", "CONFIRMATORY", T["DECISION"], f"T-mean +{T['primary']['T-mean']['d_vs_point']:.2f} {ci(T['primary']['T-mean']['ci95'])}"),
 ("7", "Exp. C Stage 0", "Can a network learn a better belief about the current board?", "CONFIRMATORY", S0["DECISION"], "most accurate belief; regret gain not significant"),
 ("8", "Exp. C Stage 1", "Learned belief + imagined search", "EXPLORATORY", S1["VERDICT"].upper(), f"+{S1['primary']['d']:.2f} {ci(S1['primary']['ci95'])}"),
 ("9", "Exp. C Stage 2", "Same method, new boards, 3 DPT seeds", "CONFIRMATORY", S2["VERDICT"], f"+{S2['H1']['d']:.2f} {ci(S2['H1']['ci95'])}"),
 ("10", "Exp. C Stage 3 (direct learned manager)", "Can a fast network select directly and keep the teacher's return?", "CONFIRMATORY (Kaggle)", S3R["VERDICT"],
  f"310x faster; vs point +{S3R['per_dpt_seed']['0']['P1 student - point IMAGINE']['d']:.2f}; vs teacher {S3R['per_dpt_seed']['0']['P2 student - teacher']['d']:.2f}"),
 ("11", "Stage 3b student + verify", "Does a small imagined check of the student's candidates help?", "EXPLORATORY", S3B["VERDICT"].upper(), f"vs student +{S3B['secondary']['hybrid-8 | student DLMM']['d']:.2f}"),
]
display(pd.DataFrame(ov, columns=["#", "experiment", "question", "status", "outcome", "key number"]).set_index("#"))
""")

md(r"""
## 1. The setting
Board N = 30, 3 ladders and 3 snakes; the agent chooses a die value 1-6, and with probability p ∈ {0, 0.1, 0.2} the
executed value slips by ±1. In the non-stationary settings the layout changes from A to B (and back to A in S1-REC) without
warning, so older observations can be wrong. Example (a board from a reserved, never-analysed seed):
""")
code(r"""
import sys
for s in (ROOT / "src", ROOT / "third_party/smart-dice-rl/src"): sys.path.insert(0, str(s))
from boardmem import c5confirm as AC
bank, cur, _ = AC.build_instance(2_900_000, "S1-NS", 0.1)
from smart_dice import generate_layout_family
from boardmem.env import GOAL_REACHING_REWARDS
fam = generate_layout_family(30, 3, 3, [2_900_000, 2_950_000], rewards=GOAL_REACHING_REWARDS)
def xy(s):
    r, c = divmod(s - 1, 6); c = c if r % 2 == 0 else 5 - c; return c, r
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, lay, name in zip(axs, fam, ("layout A (before the change)", "layout B (current)")):
    for s in range(1, 31):
        x, y = xy(s); ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#f3f2ee", ec="#d6d5cf")); ax.text(x - .4, y + .25, s, fontsize=7, color=MUTED)
    for a, b in lay.ladders.items(): (x0, y0), (x1, y1) = xy(a), xy(b); ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    for a, b in lay.snakes.items(): (x0, y0), (x1, y1) = xy(a), xy(b); ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    ax.set_xlim(-.6, 5.6); ax.set_ylim(-.6, 4.6); ax.axis("off"); ax.set_title(name, fontsize=10, loc="left")
fig.suptitle("green = ladder, orange = snake. After the change, memories about layout A are stale.", x=.01, ha="left", fontsize=9, color=MUTED)
fig.tight_layout(); plt.show()
print(f"history: {len(bank)} observations, of which {np.mean(bank.regime != bank.regime.max()):.0%} come from the old layout")
""")

md(r"""
## 2. DPT training and gate G2 — does the frozen DPT use its memory?  `VALIDATION — PASSED`
**What was done.** Six DPTs (stationary + non-stationary, seeds 0/1/2; 20,000 steps on 4,000 generated boards) were
trained on Kaggle (GPU T4). G2 compares, on 100 test boards per slip level, the return with the agent's **own** memory,
**no** memory, and memory from **another board**.
""")
code(r"""
g = pd.read_csv(REF / "g2/g2_stationary_seed0.csv")
display(g[["p", "J_opt", "J_full", "J_empty", "J_swapped", "full_minus_empty", "full_minus_empty_ci", "G2_pass"]]
        .rename(columns={"J_opt": "optimal", "J_full": "own memory", "J_empty": "no memory", "J_swapped": "another board's memory"}).round(2))
passes = {f.stem[3:]: bool(pd.read_csv(f).G2_pass.all()) for f in sorted((REF / "g2").glob("g2_*.csv"))}
print("G2 passed for all slip levels:", passes)
x = np.arange(len(g)); w = .26; fig, ax = plt.subplots(figsize=(7, 3))
for j, (col, lab, c) in enumerate([("J_full", "own memory", BLUE), ("J_empty", "no memory", ORANGE), ("J_swapped", "another board's memory", GREEN)]):
    ax.bar(x + (j - 1) * w, g[col], width=w - .03, color=c, label=lab)
ax.set_xticks(x, [f"slip p = {p}" for p in g.p]); ax.set_ylabel("mean return J"); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color="#e4e3df")
ax.set_title("The DPT reads what its memories say (wrong-board memory is worse than none)", loc="left", fontsize=10); fig.tight_layout(); plt.show()
""")
md("**Result.** With its own memory the DPT needs ≈ 4 moves, without memory ≈ 24 (p = 0); another board's memory is even worse. All 18 checks pass → memory selection matters for this agent.")

md(r"""
## 3. C1 / C2 — is choosing memories worth it, and why do heuristics lose?  `VALIDATION — PASSED`
**What was done.** For each board we compare the **best memory set** (exact search for small cases, greedy/beam search
otherwise — a lower bound on the optimum) with four causal heuristics (fifo, newest-per-move, jump-priority,
removal-effect; the best one h* chosen on separate validation boards).
**ρ** = share of the achievable improvement that h* leaves unclaimed (0 = heuristic is optimal, 1 = no better than random).
""")
code(r"""
c1b = pd.read_csv(REF / "c1_bayes/oracle_gap.csv")
print(f"Frozen DPT: gate passed in {int(c1.gate_pass.sum())}/{len(c1)} configurations, rho {c1.rho.min():.2f}-{c1.rho.max():.2f}")
print(f"BayesPlanner agent: gate passed in {int(c1b.gate_pass.sum())}/{len(c1b)} configurations")
display(c1.groupby("setting")[["rho", "J_star", "J_random", "gap_mean"]].mean().round(2).rename(columns={"J_star": "J best set", "J_random": "J random set", "gap_mean": "gap best set - h*"}))
f = R / "kaggle_full/zip/results_boardmem_full/pilot_dpt/fig_c1_rho_dpt.png"
if f.exists(): display(Image(filename=str(f), width=820))
h = pd.read_csv(REF / "c1_dpt/h2c_validity_vs_harm.csv"); display(Markdown("**H2c — are stale memories always harmful?** (frozen DPT)")); display(h.round(2).head(12))
""")
md("**Result.** The best memory sets are far better than every heuristic, especially after a change. But stale (outdated) memories are not simply bad: many of them still help, and many valid ones hurt — so *“delete what is outdated”* is not enough; usefulness depends on the agent and the set.")

md(r"""
## 4. C3, C4, C5 — can a network learn to choose memories directly?  `FAILED (documented negative results)`
Five designs, each trained from oracle signals: C3 per-memory utility (± validity labels; pre-registered, 100 test boards),
C4 structure-aware set selection (validation pilot), C5 imitation of an exact expert with a STOP action, DAgger
(2 rounds) and a learned selector (exploratory). The comparison below uses the same 100 evaluation boards (C3 training-split boards 300-399, B = 8).
""")
code(r"""
c3 = pd.read_csv(R / "kaggle_c3/results_boardmem_full/c3/c3_kappa.csv"); c3 = c3[c3.B == 8]
pick = {"jump_priority": "jump-priority heuristic", "U_n400": "C3: utility manager (400 boards)", "UV_n100": "C3: utility + validity (primary)", "V": "C3: validity only", "random": "random"}
t = c3[c3.family.isin(pick)].assign(manager=lambda d: d.family.map(pick))[["manager", "J_mean", "kappa", "kappa_lo", "kappa_hi"]]
display(Markdown(f"**C3 (pre-registered, 100 test boards, B = 8).** kappa = share of the gap to the oracle closed relative to the validation-chosen heuristic (J = {c3.J_hstar.iloc[0]:.2f}); oracle J = {c3.J_oracle.iloc[0]:.2f}."))
display(t.round(2).set_index("manager"))
pe = pd.read_csv(R / "kaggle_c3/results_boardmem_full/c3/c3_PE3_UV_minus_U.csv"); display(Markdown("**Primary C3 test: does adding validity labels help? (UV − U)**")); display(pe[["B", "n_utility", "d_kappa", "d_kappa_lo", "d_kappa_hi"]].round(3))
gate = J(R / "c4_full/c4_pilot_gate.json"); print("C4 pilot gate:", "PASS" if gate["PASS"] else "FAIL", gate["criteria"])
sel = pd.read_csv(R / "c5_selector/selector_summary.csv"); d2 = pd.read_csv(R / "c5_dagger_r2/dagger2_summary.csv"); d1 = pd.read_csv(R / "c5_dagger/dagger_summary.csv")
rows = pd.concat([sel[sel.B == 8][["label", "J_mean", "J_median", "fail_rate", "size"]], d1[(d1.B == 8)][["label", "J_mean", "J_median", "fail_rate", "size"]],
                  d2[(d2.B == 8)][["label", "J_mean", "J_median", "fail_rate", "size"]]]).drop_duplicates("label")
keep = {"greedy oracle": "oracle (upper bound)", "best fixed rule (default)": "best fixed rule", "IMAGINE (no learning, fallback)": "point IMAGINE (no learning)",
        "SELECT (learned, fallback)": "C5 learned selector", "D1 STOP": "C5 DAgger round 1", "D2 fill-B": "C5 DAgger round 2", "R0 STOP": "C5 imitation + STOP", "C3 head (fill B)": "C3 manager", "random": "random"}
r = rows[rows.label.isin(keep)].assign(method=lambda d: d.label.map(keep)).set_index("method")[["J_mean", "J_median", "fail_rate", "size"]].sort_values("J_mean", ascending=False)
display(r.round(2))
fig, ax = plt.subplots(figsize=(7.5, 3.4)); cols = [ORANGE if "selector" in m else GRAY if ("C3" in m or "C5" in m) else (BLUE if "IMAGINE" in m else "#b9b8b3") for m in r.index]
ax.barh(r.index, r.J_mean, color=cols); ax.invert_yaxis(); ax.set_xlabel("mean return J (B = 8, 100 boards)"); ax.grid(axis="x", color="#e4e3df")
ax.set_title("Learned managers (grey) stay below the best fixed rule; the learned selector (orange) works on top of\nimagination scores and is worse than imagination alone (blue)", loc="left", fontsize=9); fig.tight_layout(); plt.show()
""")
md("**Result.** No learned manager beat the best heuristic significantly. The C3/C4/C5 managers stayed below it; the C5 learned selector, which re-weights the *imagined* scores of the candidates, was borderline vs the rule (+0.62 [−0.00, 1.52]) and significantly worse than imagination without learning (−0.26 [−0.41, −0.13]). Diagnostics: the training labels are noisy and dominated by rare catastrophic games, and one-step imitation ignores those catastrophes. The only thing that helped was *choosing by imagined return* (blue) — which led to sections 5-6.")

md(r"""
## 5. IMAGINE and Experiment A — does a better (Bayesian) belief help?  `CONFIRMATORY — MEANINGFUL IMPROVEMENT`
**Idea.** Rebuild the current board from the history, let the frozen DPT “play” each candidate memory set on that
imagined board, keep the best set. *Point IMAGINE* rebuilds one board (newest observation wins); *Bayesian IMAGINE*
samples 32 boards from a posterior. Bayesian IMAGINE passed validation (+0.96) but not its first 100-board test
(+0.07 [−0.67, 0.86]); Experiment A is the pre-registered 1,200-board confirmatory study (run on Kaggle, 3 DPT seeds).
""")
code(r"""
h1 = A["H1_primary"]
display(Markdown(f"**H1 (primary): Bayesian − point IMAGINE = {h1['estimate']:+.3f} moves, 95% CI {ci(h1['ci95'])}, p = {h1['paired_t_p']:.4f} → {h1['decision'].upper()}**"))
display(pd.DataFrame({k: {"estimate": v["estimate"], "95% CI": ci(v["ci95"]), "p (Holm)": v["p_holm"]} for k, v in A["secondary"].items()}).T)
m = A["meta_study1_test_plus_study2"]; print(f"Meta-analysis Study 1 + Study 2: {m['estimate']:+.3f} {ci(m['ci95'])}")
for f in ("fig_forest_bayes_vs_point.png", "fig_board_diff_hist.png"):
    display(Image(filename=str(R / "experiment_A_full" / f), width=700))
""")
md("**Result.** Confirmed, but small: +0.43 moves, replicated on all 3 DPT seeds. The gain comes entirely from **fewer catastrophic failures**; on the typical game Bayesian IMAGINE is slightly worse (H5, medians −0.54), and it is better on only about half of the boards.")

md(r"""
## 6. Teacher test — why is the gain of imagination so small?  `CONFIRMATORY — NO-GO (and the key diagnosis)`
**What was done.** Instead of picking among 8 heuristic candidates, a beam search over *all* 32 memories chooses the set
with the best imagined return (T-mean; T-CVaR = tail-aware). If even this cannot beat point IMAGINE, the limit is the
imagination, not the selection procedure.
""")
code(r"""
display(pd.DataFrame({k: {"d vs point IMAGINE": v["d_vs_point"], "95% CI": ci(v["ci95"]), "p (Holm)": v["p_holm"]} for k, v in T["primary"].items()}).T)
ts = pd.read_csv(R / "c_teacher_test/summary.csv").set_index("method"); display(ts.round(2))
method_plot(pd.read_csv(R / "c_teacher_test/rows.csv.gz"), "Teacher test: imagined search does not beat point IMAGINE", highlight=("T-mean", "privileged greedy oracle"))
gap = ts.loc["privileged greedy oracle", "J_mean"] - ts.loc["T-mean", "J_mean"]
display(Markdown(f"**Diagnosis.** Searching with *imagined* returns gives J = {ts.loc['T-mean','J_mean']:.2f}; searching the same memories with the *true* returns gives "
                 f"{ts.loc['privileged greedy oracle','J_mean']:.2f}. About **{gap:.1f} moves are lost because the imagined board (the belief) is wrong**, not because of the search."))
""")

md(r"""
## 7. Experiment C — learn the belief about the current board
### Stage 0: belief quality  `CONFIRMATORY — NO-GO`
A transformer (≈ 0.2 M parameters) reads the 32 observations and outputs, for every square, a probability for where it
leads *now*. Trained on 60,000 simulated histories; compared with point reconstruction, the legacy posterior and two
Bayesian posteriors with a change-robust likelihood (factorized B-fact, exact-layout B-valid) on 100 test boards.
""")
code(r"""
st = pd.read_csv(R / "c_belief_stage0/test_summary.csv")
display(st[["method", "nll_all", "map_err_obs", "ece", "regret", "top1"]].round(3).rename(columns={"nll_all": "NLL per square (lower=better)", "map_err_obs": "wrong squares (observed)", "regret": "ranking regret"}))
display(pd.DataFrame({k: {"regret reduction": v["regret_reduction"], "95% CI": ci(v["ci95"]), "p (Holm)": v["p_holm"]} for k, v in S0["primary_test"].items()}).T)
tc = pd.read_csv(R / "c_belief_stage0/training_curves.csv"); fig, ax = plt.subplots(figsize=(6, 2.8))
for (res, gg), c in zip(tc.groupby("residual"), (BLUE, ORANGE)): ax.plot(gg.step, gg.val_nll, "o-", color=c, lw=2, label="residual" if res else "pure (selected)")
ax.set_xlabel("training step"); ax.set_ylabel("validation NLL"); ax.legend(frameon=False); ax.set_title("Belief network training", loc="left", fontsize=10); fig.tight_layout(); plt.show()
""")
md("**Result.** The learned belief is clearly the most accurate (NLL 0.86 vs ≥ 1.03), but the pre-registered rule (significantly better ranking regret than *both* Bayesian baselines after Holm) was not met (p = 0.095 / 0.056) → NO-GO, reported as such.")

md("### Stage 1: learned belief + imagined search  `EXPLORATORY — promising` (run at the student's request despite the Stage-0 NO-GO; 60 boards)")
code(r"""
print("primary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S1["primary"].items()})
method_plot(pd.read_csv(R / "c_belief_stage1/rows.csv.gz"), "Stage 1 (exploratory): learned belief + search", highlight=("T-L-fact",))
""")

md(r"""
### Stage 2: confirmatory test  `CONFIRMATORY — CONFIRMED`
The unchanged Stage-1 method (**T-L-fact**: 32 boards sampled from the learned belief, beam search over all memories)
on **100 new boards × 30 conditions × 3 DPT seeds**; protocol committed before running (commit 78b2531).
""")
code(r"""
h = S2["H1"]
display(Markdown(f"**H1: T-L-fact − point IMAGINE (seed 0) = {h['d']:+.2f} {ci(h['ci95'])}, p = {h['p_two']:.4f}; failures {h['fail_T-L-fact']:.1%} vs {h['fail_point']:.1%} → {S2['VERDICT']}**"))
tab = [{"test": k, "d": v["d"], "95% CI": ci(v["ci95"]), "p (Holm)": v["p_holm"], "supported": v["supported"]} for k, v in S2["secondary_family"].items()]
tab += [{"test": f"replication, {k}", "d": v["d"], "95% CI": ci(v["ci95"]), "p (Holm)": v["p_holm"], "supported": v["replicates"]} for k, v in S2["replication"].items()]
display(pd.DataFrame(tab).round(4))
R2 = pd.read_csv(R / "c_belief_stage2/rows.csv.gz")
method_plot(R2[R2.dpt_seed == 0], "Stage 2, DPT seed 0 (primary): true return by method", highlight=("T-L-fact",))
W = R2[R2.dpt_seed == 0].groupby(["board", "method"]).J.mean().unstack(); d = (W["T-L-fact"] - W["point IMAGINE"]).sort_values().to_numpy()
fig, ax = plt.subplots(figsize=(8.5, 2.8)); ax.bar(np.arange(len(d)), d, color=np.where(d >= 0, BLUE, ORANGE)); ax.axhline(0, color=MUTED, lw=1)
ax.set_title(f"Per board (seed 0): T-L-fact better on {np.mean(d > 0):.0%} of boards; median gain {np.median(d):+.2f}, mean {d.mean():+.2f}", loc="left", fontsize=10)
ax.set_xlabel("board (sorted)"); ax.set_ylabel("T-L-fact − point IMAGINE"); fig.tight_layout(); plt.show()
""")

md(r"""
## 8. Experiment C Stage 3 — a direct learned memory manager (student)  `CONFIRMATORY (run on Kaggle) — NOT CONFIRMED`
**Goal.** Remove the expensive search: a network (≈ 0.24 M parameters) reads the history and the frozen belief and picks the
memory set directly, trained to imitate the Stage-2 teacher (3,000 training boards, listwise distillation, DAgger,
3-seed ensemble; transformer and GNN encoders compared on validation). Pre-registered rule (all must hold): P1 better than
point IMAGINE, P2 at most 1 move below the teacher, P3 at most +1 pp failures vs the teacher, P4 at least 50x faster.
Test: 100 new boards x 30 conditions, DPT seeds 0 (primary), 1, 2.
""")
code(r"""
tr = pd.read_csv(R / "c_dlmm_stage3_kaggle/test_rows.csv.gz"); tr["fail"] = tr.J <= -60
p0 = S3R["per_dpt_seed"]["0"]
display(Markdown(f"**VERDICT: {S3R['VERDICT']}** - P1 {p0['P1_ok']}, P2 {p0['P2_ok']}, P3 {p0['P3_ok']}, P4 {p0['P4_ok']}"))
display(pd.DataFrame([{"criterion": k, "estimate": v["d"], "95% CI": ci(v["ci95"])} for k, v in p0.items() if k.startswith("P") and isinstance(v, dict)]
                     + [{"criterion": "P4 speed-up (median teacher / median student)", "estimate": p0["P4 speed-up (median teacher s / median student s)"], "95% CI": ""}]).round(3))
t0 = tr[tr.dpt_seed == 0]; inst = t0.drop_duplicates(["board", "setting", "p", "method"])
secs = {"teacher T-L-fact": inst.sec_teacher.median(), "T-L-fact-lite": inst.sec_lite.median(), "student DLMM": inst.sec_student.median()}
summ = t0.groupby("method").agg(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), size=("size", "mean"))
summ["median seconds per decision"] = pd.Series(secs); display(summ.sort_values("J_mean", ascending=False).round(3))
""")
code(r"""
# Speed vs return: where each method sits (DPT seed 0, Stage-3 test)
pts = [("teacher T-L-fact", secs["teacher T-L-fact"]), ("T-L-fact-lite", secs["T-L-fact-lite"]), ("student DLMM", secs["student DLMM"])]
fig, ax = plt.subplots(figsize=(6.8, 3.6))
for m, sec_ in pts:
    ax.plot(sec_, summ.loc[m, "J_mean"], "o", ms=10, color=BLUE if m == "student DLMM" else GRAY, mec="#fcfcfb", mew=2)
    ax.text(sec_ * 1.15, summ.loc[m, "J_mean"], m, fontsize=8, va="center")
for m, lab in (("point IMAGINE", "point IMAGINE / best fixed rule (both about %.2f)" % summ.loc["point IMAGINE", "J_mean"]), ("Bayesian IMAGINE", "Bayesian IMAGINE")):
    ax.axhline(summ.loc[m, "J_mean"], color="#d6d5cf", lw=1, ls="--"); ax.text(0.012, summ.loc[m, "J_mean"] + 0.08, lab, fontsize=7, color=MUTED)
ax.set_xscale("log"); ax.set_xlim(0.01, 100); ax.set_xlabel("seconds per decision (log scale; both budgets)"); ax.set_ylabel("mean true return J")
ax.set_title("Speed vs return: the student is 310x faster than the teacher and beats the old methods,\nbut keeps only ~41% of the teacher's gain", loc="left", fontsize=9)
ax.grid(color="#e4e3df"); fig.tight_layout(); plt.show()
W = t0.groupby(["board", "method"]).J.mean().unstack(); d = (W["student DLMM"] - W["teacher T-L-fact"]).sort_values().to_numpy()
fig, ax = plt.subplots(figsize=(8.5, 2.8)); ax.bar(np.arange(len(d)), d, color=np.where(d >= 0, BLUE, ORANGE)); ax.axhline(0, color=MUTED, lw=1)
ax.set_title(f"Per board: student - teacher. Median {np.median(d):+.2f}, mean {d.mean():+.2f}: a few catastrophic boards drive the gap", loc="left", fontsize=10)
ax.set_xlabel("board (sorted)"); fig.tight_layout(); plt.show()
vs = S3R["validation_summary"]
abl = {k: vs[k]["J_mean"] for k in ["teacher T-L-fact", "T-L-fact-lite", "gnn_tau1|truncate|k0", "transformer_tau1|truncate|k0", "abl_norisk|truncate|k0", "abl_nograph|truncate|k0",
                                     "abl_nobelief|truncate|k0", "abl_novisit|truncate|k0", "abl_pointwise|truncate|k0", "abl_nolistwise|truncate|k0", "point IMAGINE"]}
display(Markdown("**Ablations (validation boards, exploratory).** Removing the listwise distillation or the set-level selection hurts most; removing the belief or visitation inputs also hurts; the risk head and graph bias did not help."))
display(pd.Series(abl, name="validation mean J").round(3).to_frame())
""")
md(r"""
**Result.** The student is **310x faster** than the teacher and better than point IMAGINE and the best fixed rule on DPT
seed 0, but it keeps only about 41 % of the teacher's gain (student - teacher -2.31 [-3.43, -1.32]) and fails slightly
more often, so P2 and P3 fail: **NOT CONFIRMED**, reported as pre-registered. On seeds 1-2 the gain over point IMAGINE
is not significant. Notably the **teacher itself** again beat point IMAGINE on these new boards by +3.9 / +3.4 / +2.7
(seeds 0 / 1 / 2) - a further, descriptive replication of the Stage-2 result.
""")
md(r"""
## 9. Why the student fails: catastrophic choices  `EXPLORATORY diagnostics`
* **Stage 3b (student + verify, 50 new boards):** checking the student's own candidate sets with a small imagination added
  only +0.07 - the candidates themselves are the problem (rule: *not promising*).
* **Root-cause diagnostic (40 development boards, never validation/test):**
""")
code(r"""
D = pd.read_csv(R / "c_dlmm_catastrophe_diag/diag.csv"); C = D[(D.J_s <= -60) & (D.J_t > -60)]
facts = {"student-only catastrophes": f"{len(C)} of {len(D)} decisions (teacher-only: {int(((D.J_t <= -60) & (D.J_s > -60)).sum())})",
         "teacher's imagination rates its own set >= 2 moves better": f"{((C.imag_t - C.imag_s) > 2).mean():.0%} of them",
         "imagined return: student set vs teacher set": f"{C.imag_s.mean():.1f} vs {C.imag_t.mean():.1f}",
         "student's own predicted value: student set vs teacher set": f"{C.predV_s.mean():.1f} vs {C.predV_t.mean():.1f} (prefers its own set in {int((C.predV_s > C.predV_t).sum())}/{len(C)})",
         "full-budget student sets absent from the teacher's training traces": f"{int(((C.size_s == C.B) & ~C.in_trace).sum())} of {len(C)}"}
display(pd.Series(facts, name="").to_frame())
""")
md(r"""
**Diagnosis.** The teacher's imagination *knows* these sets are bad; the student's value estimate is wrong exactly on sets
the teacher never evaluated (mostly full-budget sets with stale memories), and the training loss (Huber) discounted those
large errors. Catastrophes are cheap to detect (imagining only the final set predicts them with AUC 0.83).
**Proposed Stage 4 (design for review, `C_DLMM_STAGE4_DESIGN.md`):** catastrophe-aware training (expected-regret loss,
tail-aware value loss, hard-negative mining, decision-level DAgger) **plus** a calibrated safety net that hands only
flagged decisions (target <= 15 %) to the slower teacher - pre-registered on fresh boards.
""")
md("## 10. Why it works — one mechanism behind Experiments A and C")
code(r"""
s = R2.groupby("method").agg(J=("J", "mean"), err=("imag_minus_true", "mean"), fail=("J", lambda v: (v <= -60).mean())).dropna()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.annotate("", (s.loc["T-L-fact", "err"] + .15, s.loc["T-L-fact", "J"] - .05), (s.loc["T-legacy", "err"] - .15, s.loc["T-legacy", "J"] + .05),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5, ls="--"))
ax.text((s.loc["T-L-fact", "err"] + s.loc["T-legacy", "err"]) / 2, (s.loc["T-L-fact", "J"] + s.loc["T-legacy", "J"]) / 2 + .15,
        "same search,\nlearned belief: +2.1", fontsize=8, color=BLUE, ha="center")
for mth, rr in s.iterrows():
    c = BLUE if mth == "T-L-fact" else GRAY; ax.plot(rr.err, rr.J, "o", ms=9, color=c, mec="#fcfcfb", mew=2); ax.text(rr.err + .12, rr.J, mth, fontsize=8, va="center")
ax.set_xlabel("belief error: imagined − true return of the chosen set (lower = more accurate)"); ax.set_ylabel("mean true return J")
ax.grid(color="#e4e3df"); ax.set_title("Holding the search fixed (T-legacy → T-L-fact), the learned belief cuts imagination error\nand raises the return. Across different procedures the relation is not strictly monotone.", loc="left", fontsize=9); fig.tight_layout(); plt.show()
display(s.round(3).rename(columns={"err": "imagined - true", "fail": "failure rate"}))
""")
md(r"""
**Synthesis.**
1. The frozen DPT uses its memory (G2), and good memory sets are worth several moves (C1) — the headroom is real.
2. Learning to pick memories directly from oracle signals failed five times (C3-C5).
3. Choosing by imagined return is the right principle, but its quality is limited by the **belief about the current board** (teacher test: ≈ 4 moves lost).
4. A better belief gives a more accurate imagination and therefore fewer catastrophic memory choices. The cleanest evidence: holding the search fixed, replacing the legacy belief by the learned one cuts the imagination error (3.5 → 0.9) and raises the return by +2.1 (H2). Overall, the Bayesian belief gives a small confirmed gain (+0.43, Experiment A) and the **learned** belief a large confirmed gain (**+4.0**, Stage 2, replicated on 3 seeds). (Across procedures that differ in *how* they search, imagination error and return are not strictly in the same order: Bayesian IMAGINE has a smaller error than T-legacy but a lower return.)

**Limitations stated honestly.** The median per-board gain (≈ +1) is much smaller than the mean (≈ +4): much of the gain is avoiding bad boards. The confirmed method is a learned belief **plus search** (≈ 12 CPU-s per decision); the fast direct student (Stage 3) is 310x faster but did not meet its pre-registered criteria, because of occasional catastrophic choices. Stage 0 failed its gate and Stage 1 was exploratory; Stage 2 is the confirmatory evidence. Synthetic, small environment (N = 30).

**Next step (proposed, needs approval).** Stage 4: catastrophe-aware training of the direct manager plus a calibrated safety net that escalates only risky decisions, tested on fresh boards with a pre-registered rule.
""")

md("## 11. Where everything is, and how to reproduce it")
code(r"""
rep = [("DPT training + G2", "01_dpt_training_and_g2.ipynb", "done on Kaggle (Full)", "results/kaggle_full/"),
       ("C1/C2 - frozen DPT (Part B)", "02_c1_c2_oracle_gap.ipynb", "done on Kaggle (Full)", "results/kaggle_full/"),
       ("C1/C2 - BayesPlanner (Part A)", "02_c1_c2_oracle_gap.ipynb", "done on Kaggle (Full)", "results/pilot_E0/"),
       ("C3", "(old Kaggle notebook)", "done on Kaggle (Full)", "results/kaggle_c3/"),
       ("C4, C5", "(scripts only)", "cloud only", "results/c4_*, results/c5_*"),
       ("Experiment A", "03_experiment_A_bayesian_imagine.ipynb", "done on Kaggle (Full)", "results/experiment_A_full/"),
       ("Teacher test", "04_teacher_test.ipynb", "done on Kaggle (Full)", "results/c_teacher_test/"),
       ("Stage 0", "05_experiment_c_stage0_belief.ipynb", "done on Kaggle (Full)", "results/c_belief_stage0/"),
       ("Stage 1", "06_experiment_c_stage1.ipynb", "done on Kaggle (Full)", "results/c_belief_stage1/"),
       ("Stage 2", "07_experiment_c_stage2.ipynb", "done on Kaggle (Full)", "results/c_belief_stage2/"),
       ("Stage 3 (direct learned manager)", "08_experiment_c_stage3_dlmm.ipynb", "done on Kaggle (Full)", "results/c_dlmm_stage3_kaggle/"),
       ("Stage 3b + diagnostic (exploratory)", "(scripts)", "cloud", "results/c_dlmm_hybrid_explore/, results/c_dlmm_catastrophe_diag/")]
display(pd.DataFrame(rep, columns=["experiment", "Kaggle notebook that reruns it from scratch", "status on Kaggle", "original result files"]))
""")


def main():
    nb = nbf.v4.new_notebook(); nb.cells = C
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i:02d}"
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    out = ROOT / "notebooks" / "BeliefMem_Results_for_Supervisor.ipynb"; nbf.write(nb, out); print(out)


if __name__ == "__main__":
    main()
