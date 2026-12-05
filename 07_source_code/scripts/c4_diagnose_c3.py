"""C4 step 1: diagnose why the C3 managers fail (uses the saved C3 Kaggle data + models; no test boards).

Boards: C3 TRAINING boards 200..(200+n-1) -- held out from the n<=200 managers, never test boards.
D1 label reliability   : Banzhaf u_B (K=16, stored) vs an independent re-estimate (K=16, new RNG) and K=64.
D2 independent scoring : J of top-B by (stored / K=64) Banzhaf labels and by first-step greedy gains, vs the
                         greedy oracle, heuristics, jump-cover and the C3 managers (U/UV, n=200).
D3 redundancy          : observed-jump coverage / duplicates / (s,a) duplicates / stale share of each set.
D4 ranking accuracy    : Spearman(manager utility head, labels); Jaccard overlap with the greedy-oracle set.
D5 feature coverage    : grouped-CV AUC of predicting greedy-oracle membership from C3 vs C3+structure features.
Usage: python scripts/c4_diagnose_c3.py --c3 results/kaggle_c3/results_boardmem_full/c3 [--n-boards 90]
"""
import argparse
import json
import time
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def main():
    from boardmem.c3 import SPLIT_OFFSET, agent_for, build_instance
    from boardmem.heuristics import HEURISTICS
    from boardmem.manager import load_manager
    from boardmem.oracle import SubsetEvaluator, banzhaf_utilities, greedy_oracle, random_baseline
    from boardmem.structure import jump_cover, jump_evidence, pair_relations, structure_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--n-boards", type=int, default=90)
    ap.add_argument("--first-board", type=int, default=200)
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c4_diagnostics"))
    args = ap.parse_args()
    C3 = Path(args.c3); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    cfg.update(backbone_path=str(_common.ROOT / cfg["backbone"]), device="cpu")
    n, T = cfg["n"], 4 * cfg["n"]
    agent = agent_for(cfg["backbone_path"], "cpu")
    mans = {k: load_manager(C3 / "models" / f) for k, f in
            (("U_n200", "U_n200_s0.pt"), ("UV_n200", "UV_n200_lv1_s0.pt"))}
    rows, items = [], []
    t0 = time.time()
    for b in range(args.first_board, args.first_board + args.n_boards):
        cs = [(st, p) for st in cfg["settings"] for p in cfg["slip_p"]]
        st, p = cs[b % len(cs)]
        j = {"split": "train", "board": b, "setting": st, "p": p}
        d = pd.read_pickle(C3 / "data" / f"train_{st}_{p}_{b}.pkl")
        inst = build_instance(j, cfg)
        mem, cur = inst["mem"], inst["current"]
        assert np.array_equal(d["t"], mem["t"])
        cands = list(range(len(mem["s"])))
        ev = SubsetEvaluator(agent, mem, cur.P, T)
        seed = SPLIT_OFFSET["train"] + b
        jump, x, dest = jump_evidence(mem, n)
        pair = pair_relations(mem, n)
        pol_full = agent.policy(mem, cands)
        Xs = structure_features(mem, n, pol_full)
        u64 = banzhaf_utilities(ev, cands, 8, 64, np.random.default_rng([seed, 8, 98]))
        u16b = banzhaf_utilities(ev, cands, 8, 16, np.random.default_rng([seed, 8, 99]))
        u64 = np.array([u64[i] for i in cands]); u16b = np.array([u16b[i] for i in cands])
        _, Sg8, _ = greedy_oracle(ev, cands, 8)
        with torch.no_grad():
            z, h = mans["U_n200"].model.encode(torch.as_tensor(d["X"][None]))
            upred = mans["U_n200"].model.utility(z, h, 8)[0].numpy()
        for i in cands:
            items.append({"board": b, "setting": st, "p": p, "item": i, "u16": d["u_8"][i], "u16b": u16b[i], "u64": u64[i],
                          "upred_U": upred[i], "in_greedy8": int(i in Sg8), "valid": int(d["valid"][i]), "jump_ev": int(jump[i]),
                          **{f"c3f_{k}": v for k, v in enumerate(d["X"][i])}, **{f"sf_{k}": v for k, v in enumerate(Xs[i])}})
        for B in (8, 16):
            J_g, S_g, _ = greedy_oracle(ev, cands, B)
            top = lambda sc: list(np.argsort(-np.asarray(sc), kind="stable")[:B])
            sels = {"greedy_oracle": list(S_g), "top_u16": top(d[f"u_{B}"]), "top_g0": top(np.nan_to_num(d["greedy_gains"][0], nan=-1e9))}
            if B == 8:
                sels["top_u64"] = top(u64)
            for hname, f in HEURISTICS.items():
                sels[hname] = list(f(mem, cands, B, n=n, p=p, agent=agent))
            sels["jump_cover"] = jump_cover(mem, cands, B, n=n, agent=agent)
            for mname, man in mans.items():
                sels[mname] = man.select(d["X"], d["t"], B)
            Js = ev.values([tuple(v) for v in sels.values()])
            J_rand = random_baseline(ev, cands, B, 32, np.random.default_rng([seed, B, 7]))
            n_jumps_H = len(set(dest[jump].tolist()))
            for (name, sel), J in zip(sels.items(), Js):
                sel = list(sel)
                jd = [int(dest[i]) for i in sel if jump[i]]
                sa = [(int(mem["s"][i]), int(mem["a"][i])) for i in sel]
                rows.append({"board": b, "setting": st, "p": p, "B": B, "method": name, "J": J, "J_random": J_rand,
                             "J_greedy": J_g, "size": len(sel), "n_jump_ev": len(jd), "distinct_jumps": len(set(jd)),
                             "jumps_in_H": n_jumps_H, "dup_jump_items": len(jd) - len(set(jd)),
                             "dup_sa_items": len(sa) - len(set(sa)), "stale_frac": float(np.mean(1 - d["valid"][sel])),
                             "jaccard_greedy": len(set(sel) & set(S_g)) / len(set(sel) | set(S_g)) if len(S_g) else np.nan})
        if (b - args.first_board) % 10 == 9:
            print(f"[diag] {b - args.first_board + 1}/{args.n_boards} boards ({time.time() - t0:.0f}s)", flush=True)
    R, I = pd.DataFrame(rows), pd.DataFrame(items)
    R.to_csv(out / "diag_selectors.csv", index=False); I.to_parquet(out / "diag_items.parquet") if False else I.to_csv(out / "diag_items.csv.gz", index=False)

    # ---- summaries
    def sp(a, b_):
        return float(spearmanr(a, b_).statistic)
    per = I.groupby("board")
    rel = pd.DataFrame({
        "spearman_u16_vs_u16b (reliability)": per.apply(lambda g: sp(g.u16, g.u16b)),
        "spearman_u16_vs_u64": per.apply(lambda g: sp(g.u16, g.u64)),
        "spearman_U_pred_vs_u16": per.apply(lambda g: sp(g.upred_U, g.u16)),
        "spearman_U_pred_vs_u64": per.apply(lambda g: sp(g.upred_U, g.u64)),
        "frac_items_|u64|<0.05": per.apply(lambda g: float((g.u64.abs() < 0.05).mean())),
        "sign_agree_u16_u16b": per.apply(lambda g: float((np.sign(g.u16) == np.sign(g.u16b)).mean())),
    })
    D1 = rel.agg(["mean", "median"]).T
    D1.to_csv(out / "D1_label_reliability.csv")
    D2 = R.groupby(["B", "method"]).agg(J=("J", "mean"), J_median=("J", "median"), fail_rate=("J", lambda v: float((v <= -60).mean())), size=("size", "mean"), jaccard_greedy=("jaccard_greedy", "mean"),
                                         distinct_jumps=("distinct_jumps", "mean"), jumps_in_H=("jumps_in_H", "mean"),
                                         dup_jump_items=("dup_jump_items", "mean"), dup_sa_items=("dup_sa_items", "mean"),
                                         n_jump_ev=("n_jump_ev", "mean"), stale_frac=("stale_frac", "mean")).round(3)
    D2.to_csv(out / "D2_D3_selectors.csv")
    # D5 feature coverage: grouped CV logistic regression for greedy-oracle membership
    from scipy.optimize import minimize
    from scipy.stats import rankdata

    def roc_auc_score(y_, sc):
        r = rankdata(sc); npos = y_.sum(); nneg = len(y_) - npos
        return float((r[y_ == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))

    def logreg_fit_predict(Xtr, ytr, Xte, l2=1.0):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        A, Bm = (Xtr - mu) / sd, (Xte - mu) / sd
        A1 = np.hstack([A, np.ones((len(A), 1))]); B1 = np.hstack([Bm, np.ones((len(Bm), 1))])

        def f(w):
            zz = A1 @ w
            ll = np.logaddexp(0, zz) - ytr * zz
            gr = A1.T @ (1 / (1 + np.exp(-zz)) - ytr)
            return ll.sum() + 0.5 * l2 * (w[:-1] ** 2).sum(), gr + l2 * np.r_[w[:-1], 0]
        w = minimize(f, np.zeros(A1.shape[1]), jac=True, method="L-BFGS-B").x
        return 1 / (1 + np.exp(-(B1 @ w)))

    y = I.in_greedy8.to_numpy(); g = I.board.to_numpy()
    feats = {"C3 features": [c for c in I if c.startswith("c3f_")],
             "C3 + structure": [c for c in I if c.startswith("c3f_") or c.startswith("sf_")],
             "structure only": [c for c in I if c.startswith("sf_")]}
    ub = np.unique(g); folds = {bb: k % 5 for k, bb in enumerate(ub)}
    fold = np.array([folds[bb] for bb in g])
    D5 = []
    for name, cols in feats.items():
        pred = np.zeros(len(y))
        Xall = I[cols].to_numpy(float)
        for k in range(5):
            tr, te = fold != k, fold == k
            pred[te] = logreg_fit_predict(Xall[tr], y[tr], Xall[te])
        D5.append({"features": name, "auc_in_greedy_oracle_set_B8": roc_auc_score(y, pred)})
    D5.append({"features": "jump_ev alone", "auc_in_greedy_oracle_set_B8": roc_auc_score(y, I.jump_ev)})
    D5.append({"features": "U_n200 utility head", "auc_in_greedy_oracle_set_B8": roc_auc_score(y, I.upred_U)})
    D5.append({"features": "true Banzhaf u (K=64)", "auc_in_greedy_oracle_set_B8": roc_auc_score(y, I.u64)})
    D5 = pd.DataFrame(D5); D5.to_csv(out / "D5_feature_coverage.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(D1.round(3)); print(D2); print(D5.round(3))


if __name__ == "__main__":
    main()
