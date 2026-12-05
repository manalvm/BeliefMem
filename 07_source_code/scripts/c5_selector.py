"""C5 EXPLORATORY: Memory Manager as a SET SELECTOR among candidate memory sets.
C3 TRAINING boards only: 0..199 train the selector, 200..299 tune (default rule, fallback thresholds), 300..399 eval.
No validation / test boards. Frozen DPT, exact J.

Candidates (per board, per B): fifo / dedup_latest / jump_priority / removal_effect at k = B and at the tuned k of
step 0a+ (duplicates merged). DAgger sets are excluded (trained on boards 0..199 -> in-sample there).
Observable candidate features (no hidden information): "imagined" return / success of the DPT policy pi_M on the board
reconstructed from the history (estimated_successors; slip 0.1 assumed and 0), disagreement of pi_M with the
full-history policy, set statistics (size, observed jumps, contradicted items, recency), rule one-hot, B.
Methods: best fixed rule (tuned on 200..299); IMAGINE (argmax imagined return, fallback to the default rule unless the
gain exceeds delta); SELECT (linear scorer, any-of softmax on near-best candidates eps = 0.05, trained on exact J of
boards 0..199; fallback to the default rule unless its probability margin exceeds tau). delta, tau tuned on 200..299.
Usage: python scripts/c5_selector.py --c3 results/kaggle_c3/results_boardmem_full/c3
"""
import argparse
import json
import time
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RULES = ["fifo", "dedup_latest", "jump_priority", "removal_effect"]
EPS = 0.05


def main():
    from boardmem.c3 import agent_for, build_instance
    from boardmem.env import kernel_from_successors
    from boardmem.heuristics import HEURISTICS
    from boardmem.oracle import SubsetEvaluator
    from boardmem.planning import evaluate_policy
    from boardmem.stats import paired_bootstrap_mean_ci
    from boardmem.structure import estimated_successors, jump_evidence, structure_features
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--s0a", default=str(_common.ROOT / "results" / "c5_step0a"))
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_selector"))
    args = ap.parse_args()
    C3, S0A, out = Path(args.c3), Path(args.s0a), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    cfg.update(backbone_path=str(_common.ROOT / cfg["backbone"]), device="cpu")
    torch.set_num_threads(4)
    n, T = cfg["n"], 4 * cfg["n"]
    agent = agent_for(cfg["backbone_path"], "cpu")
    v0 = json.loads((S0A / "step0a_returns_verdict.json").read_text())
    tuned_k = {B: {r: int(v0["tuning"][str(B)]["k_per_heuristic"][r].rsplit("_k", 1)[1]) for r in RULES} for B in (8, 16)}
    cs = [(st, p) for st in cfg["settings"] for p in cfg["slip_p"]]
    rows = []
    t0 = time.time()
    for b in range(400):
        st, p = cs[b % len(cs)]
        inst = build_instance({"split": "train", "board": b, "setting": st, "p": p}, cfg)
        mem = inst["mem"]; m = len(mem["s"]); cands = list(range(m))
        ev = SubsetEvaluator(agent, mem, inst["current"].P, T)
        F_hat = estimated_successors(mem, n)
        P_hat = {0.1: kernel_from_successors(F_hat, 0.1), 0.0: kernel_from_successors(F_hat, 0.0)}
        jump, _, _ = jump_evidence(mem, n)
        Xs = structure_features(mem, n)
        newer_conf = Xs[:, 7]
        pol_full = agent.policy(mem, cands)
        orders = {r: list(HEURISTICS[r](mem, cands, m, n=n, p=p, agent=agent)) for r in RULES}
        split = "train" if b < 200 else "tune" if b < 300 else "eval"
        for B in (8, 16):
            cand = {}
            for r in RULES:
                for k in sorted({B, tuned_k[B][r]}):
                    key = tuple(sorted(orders[r][:k]))
                    cand.setdefault(key, []).append(f"{r}_k{k}")
            sets = list(cand)
            Js = ev.values(sets)
            pols = agent.policies(mem, [list(s) for s in sets])
            for s_, J, pi in zip(sets, Js, pols):
                im1, su1 = evaluate_policy(P_hat[0.1], pi, T)
                im0, su0 = evaluate_policy(P_hat[0.0], pi, T)
                sel = list(s_)
                f = {"imag_J_slip": im1 / n, "imag_success_slip": su1, "imag_J_det": im0 / n, "imag_reach_det": su0,
                     "disagree_full": float(np.mean(pi[1:n] != pol_full[1:n])), "size": len(sel) / 16,
                     "n_jump": float(jump[sel].sum()) / 8, "n_contradicted": float(newer_conf[sel].sum()) / 8,
                     "recency": float(np.mean(mem["t"][sel]) / max(1, mem["t"].max())), "B16": float(B == 16)}
                for r in RULES:
                    f[f"rule_{r}"] = float(any(nm.startswith(r) for nm in cand[s_]))
                rows.append({"board": b, "split": split, "setting": st, "p": p, "B": B, "names": "|".join(cand[s_]),
                             "J": J, "size_raw": len(sel), **f})
        if b % 50 == 49:
            print(f"[selector] {b + 1}/400 boards ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows); D.to_csv(out / "selector_candidates.csv.gz", index=False)
    FEATS = [c for c in D.columns if c.startswith(("imag_", "disagree", "size", "n_", "recency", "B16", "rule_"))
             and c != "size_raw"]
    # ---------------- default rule per B: best single candidate name on tuning boards
    def pick_named(df, name):
        return df[df.names.str.split("|").apply(lambda xs: name in xs)]
    names = sorted({nm for s in D.names for nm in s.split("|")})
    default = {}
    for B in (8, 16):
        tu = D[(D.split == "tune") & (D.B == B)]
        default[B] = max([nm for nm in names if nm.endswith(f"_k{B}") or any(nm == f"{r}_k{tuned_k[B][r]}" for r in RULES)],
                         key=lambda nm: pick_named(tu, nm).J.mean() if len(pick_named(tu, nm)) else -1e9)
    # ---------------- learned selector (linear, any-of softmax over near-best candidates)
    tr = D[D.split == "train"]
    mu, sd = tr[FEATS].mean(), tr[FEATS].std().replace(0, 1)
    def groups(df):
        return [g for _, g in df.groupby(["board", "B"])]
    def tensors(gs):
        X = [torch.as_tensor(((g[FEATS] - mu) / sd).to_numpy(np.float32)) for g in gs]
        J = [g.J.to_numpy() for g in gs]
        Y = [torch.as_tensor(j >= j.max() - EPS) for j in J]
        return X, Y
    Xtr, Ytr = tensors(groups(tr))
    torch.manual_seed(0)
    w = torch.zeros(len(FEATS), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = sum(torch.logsumexp(x @ w, 0) - torch.logsumexp((x @ w).masked_fill(~y, -1e9), 0) for x, y in zip(Xtr, Ytr)) / len(Xtr)
        loss = loss + 1e-2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    W = dict(zip(FEATS, w.detach().numpy().round(3)))

    def choose(g, method, thr):
        B = int(g.B.iloc[0])
        dflt = pick_named(g, default[B]).index[0]
        if method == "default":
            return dflt
        if method == "imagine":
            i = g.imag_J_slip.idxmax()
            return i if g.imag_J_slip[i] - g.imag_J_slip[dflt] > thr else dflt
        sc = ((g[FEATS] - mu) / sd).to_numpy(np.float32) @ w.detach().numpy()
        pr = np.exp(sc - sc.max()); pr /= pr.sum()
        i = g.index[int(np.argmax(pr))]
        return i if pr[int(np.argmax(pr))] - pr[list(g.index).index(dflt)] > thr else dflt

    grids = {"imagine": [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 1e9], "select": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1e9]}
    thr = {}
    for meth, grid in grids.items():
        tu = groups(D[D.split == "tune"])
        score = {t: np.mean([g.J[choose(g, meth, t)] for g in tu]) for t in grid}
        thr[meth] = max(grid, key=lambda t: (round(score[t], 9), -t))
    res = []
    for g in groups(D[D.split == "eval"]):
        b, B = int(g.board.iloc[0]), int(g.B.iloc[0])
        best = g.J.max()
        for meth in ("default", "imagine", "select", "imagine_nofallback", "select_nofallback"):
            base_m = meth.replace("_nofallback", "")
            i = choose(g, base_m, 0.0 if "nofallback" in meth else thr.get(base_m, 0))
            res.append({"board": b, "B": B, "method": meth, "J": g.J[i], "size": g.size_raw[i],
                        "pick_near_best": float(g.J[i] >= best - EPS), "chosen": g.names[i]})
        res.append({"board": b, "B": B, "method": "best candidate (privileged)", "J": best,
                    "size": g.size_raw[g.J.idxmax()], "pick_near_best": 1.0, "chosen": g.names[g.J.idxmax()]})
    Rz = pd.DataFrame(res)
    base0 = pd.read_csv(S0A / "step0a_returns_rows.csv.gz"); base0 = base0[base0.split == "eval"]
    extra = []
    for B in (8, 16):
        for lab, meth in (("C3 head (fill B)", "C3_head"), ("jump_priority (B)", f"jump_priority_k{B}"), ("greedy oracle", "greedy_oracle")):
            extra += [{"board": r.board, "B": B, "method": lab, "J": r.J, "size": r.size, "pick_near_best": np.nan, "chosen": meth}
                      for r in base0[(base0.B == B) & (base0.method == meth)].itertuples()]
    d1 = pd.read_csv(_common.ROOT / "results" / "c5_dagger" / "dagger_rows.csv.gz")
    d1 = d1[(d1.split == "eval") & (d1.model == "D1") & (d1.rule == "stop")].groupby(["board", "B"]).agg(J=("J", "mean"), size=("size", "mean")).reset_index()
    extra += [{"board": r.board, "B": r.B, "method": "DAgger round 1, STOP (seed avg)", "J": r.J, "size": r.size,
               "pick_near_best": np.nan, "chosen": "D1"} for r in d1.itertuples()]
    Rz = pd.concat([Rz, pd.DataFrame(extra)], ignore_index=True)
    lab = {"default": "best fixed rule (default)", "imagine": "IMAGINE (no learning, fallback)", "select": "SELECT (learned, fallback)",
           "imagine_nofallback": "IMAGINE (no fallback)", "select_nofallback": "SELECT (no fallback)"}
    Rz["label"] = Rz.method.map(lambda x: lab.get(x, x))
    summ = (Rz.groupby(["B", "label"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                           fail_rate=("J", lambda v: float((v <= -60).mean())), size=("size", "mean"),
                                           pick_near_best=("pick_near_best", "mean"))
            .round(3).reset_index().sort_values(["B", "J_mean"], ascending=[True, False]))
    Wd = Rz.pivot_table(index="board", columns="label", values="J", aggfunc="mean")
    contrasts = {}
    for a, b2 in [("SELECT (learned, fallback)", "best fixed rule (default)"), ("IMAGINE (no learning, fallback)", "best fixed rule (default)"),
                  ("SELECT (learned, fallback)", "IMAGINE (no learning, fallback)"), ("SELECT (learned, fallback)", "jump_priority (B)"),
                  ("SELECT (learned, fallback)", "C3 head (fill B)"), ("SELECT (no fallback)", "best fixed rule (default)"),
                  ("IMAGINE (no fallback)", "best fixed rule (default)"), ("SELECT (learned, fallback)", "DAgger round 1, STOP (seed avg)")]:
        m_, lo, hi = paired_bootstrap_mean_ci((Wd[a] - Wd[b2]).to_numpy())
        contrasts[f"{a} - {b2}"] = {"dJ": round(m_, 3), "ci": [round(lo, 3), round(hi, 3)]}
    report = {"label": "EXPLORATORY - set selector; C3 training boards only (0-199 train, 200-299 tune, 300-399 eval)",
              "default_rule": default, "thresholds_tuned": thr, "selector_weights": W,
              "chosen_counts_SELECT": Rz[Rz.method == "select"].chosen.value_counts().head(8).to_dict(),
              "contrasts_pooled_B8_B16": contrasts}
    summ.to_csv(out / "selector_summary.csv", index=False); Rz.to_csv(out / "selector_eval_rows.csv", index=False)
    (out / "selector_report.json").write_text(json.dumps(report, indent=2, default=float))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
