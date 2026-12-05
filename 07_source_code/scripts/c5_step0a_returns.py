"""C5 step 0a+ : do the step-0a decision head's choices (incl. STOP) give better RETURNS?
Only C3 TRAINING boards (no validation/test boards). Exact J with the frozen DPT.

Pre-stated (before running):
  models   : decision head of step 0a retrained identically (boards 0..199, seeds 0,1,2; saved this time)
  tuning   : boards 200..299 choose k <= B for every heuristic and the best tuned heuristic (per B, pooled)
  eval     : boards 300..399, B in {8, 16}
  methods  : DH (decision head, STOP allowed, <= B), DH-fill (forced to B), C3 head (fill B, as in C3),
             fifo / dedup_latest / jump_priority / removal_effect at B and tuned-k, random, greedy oracle
  pass     : mean_board[ J(DH) - J(C3 head) ] and mean_board[ J(DH) - J(best tuned-k heuristic) ] both > 0 with
             board-bootstrap 95% CI > 0 (per-board average over B = 8 and 16; DH averaged over its 3 seeds)
Usage: python scripts/c5_step0a_returns.py --c3 results/kaggle_c3/results_boardmem_full/c3
"""
import argparse
import importlib.util
import json
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
import torch

S0A = Path(__file__).resolve().parent / "c5_step0a.py"
spec = importlib.util.spec_from_file_location("s0a", S0A); s0a = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0a)
HEURS = ["fifo", "dedup_latest", "jump_priority", "removal_effect"]


def dh_select(net, X, B, allow_stop=True):
    m = X.shape[0]
    chosen = []
    with torch.no_grad():
        for _ in range(min(B, m)):
            pre = np.zeros((1, 1, m), np.float32); pre[0, 0, chosen] = 1
            lg = net(torch.as_tensor(X[None]), torch.as_tensor(pre))[0, 0].numpy().astype(np.float64)
            lg[chosen] = -np.inf
            if not allow_stop:
                lg[m] = -np.inf
            a = int(np.argmax(lg))
            if a == m:
                break
            chosen.append(a)
    return chosen


def main():
    from boardmem.c3 import agent_for, build_instance
    from boardmem.heuristics import HEURISTICS
    from boardmem.manager import load_manager
    from boardmem.oracle import SubsetEvaluator, greedy_oracle, random_baseline
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_step0a"))
    args = ap.parse_args()
    C3, out = Path(args.c3), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    cfg.update(backbone_path=str(_common.ROOT / cfg["backbone"]), device="cpu")
    torch.set_num_threads(4)
    n_sq, T = cfg["n"], 4 * cfg["n"]
    tr = s0a.states(s0a.load_boards(C3, range(0, 200), cfg))
    nets = {}
    for s in (0, 1, 2):
        nets[s], _ = s0a.train(s, tr)
        torch.save(nets[s].state_dict(), out / f"decision_head_s{s}.pt")
    c3man = load_manager(C3 / "models" / "U_n200_s0.pt")
    agent = agent_for(cfg["backbone_path"], "cpu")
    rows = []
    for split, boards in (("tune", range(200, 300)), ("eval", range(300, 400))):
        for d in s0a.load_boards(C3, boards, cfg):
            inst = build_instance({"split": "train", "board": d["board"], "setting": d["setting"], "p": d["p"]}, cfg)
            mem = inst["mem"]
            cands = list(range(len(mem["s"])))
            ev = SubsetEvaluator(agent, mem, inst["current"].P, T)
            base = {"split": split, "board": d["board"], "setting": d["setting"], "p": d["p"]}
            orders = {h: list(HEURISTICS[h](mem, cands, len(cands), n=n_sq, p=d["p"], agent=agent)) for h in HEURS}
            for B in (8, 16):
                sels = {f"{h}_k{k}": tuple(orders[h][:k]) for h in HEURS for k in range(1, B + 1)}
                sels["C3_head"] = tuple(c3man.select(d["X"], d["t"], B))
                if split == "eval":
                    for s in (0, 1, 2):
                        sels[f"DH_s{s}"] = tuple(dh_select(nets[s], d["X"], B, True))
                        sels[f"DH-fill_s{s}"] = tuple(dh_select(nets[s], d["X"], B, False))
                Js = ev.values(list(sels.values()))
                for (name, sel), J in zip(sels.items(), Js):
                    rows.append({**base, "B": B, "method": name, "J": J, "size": len(sel)})
                if split == "eval":
                    J_g, S_g, _ = greedy_oracle(ev, cands, B)
                    rows.append({**base, "B": B, "method": "greedy_oracle", "J": J_g, "size": len(S_g)})
                    rows.append({**base, "B": B, "method": "random", "size": B,
                                 "J": random_baseline(ev, cands, B, 32, np.random.default_rng([d["board"], B, 7]))})
        print(f"[0a+] {split} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "step0a_returns_rows.csv.gz", index=False)
    # --- tuning on boards 200..299: k per heuristic and the best tuned heuristic (per B)
    Tn = R[R.split == "tune"]
    tuned = {}
    for B in (8, 16):
        best_k = {}
        for h in HEURS:
            mk = Tn[(Tn.B == B) & Tn.method.str.startswith(h + "_k")].groupby("method").J.mean()
            best_k[h] = mk.idxmax()
        best_h = max(HEURS, key=lambda h: Tn[(Tn.B == B) & (Tn.method == best_k[h])].J.mean())
        tuned[B] = {"k_per_heuristic": best_k, "best_tuned_heuristic": best_k[best_h]}
    E = R[R.split == "eval"].copy()
    E.loc[E.method.str.startswith("DH_s"), "family"] = "DH (STOP)"
    E.loc[E.method.str.startswith("DH-fill_s"), "family"] = "DH-fill"
    E.loc[E.method == "C3_head", "family"] = "C3 head (fill B)"
    E.loc[E.method == "greedy_oracle", "family"] = "greedy oracle"
    E.loc[E.method == "random", "family"] = "random"
    for B in (8, 16):
        for h in HEURS:
            E.loc[(E.B == B) & (E.method == f"{h}_k{B}"), "family"] = f"{h} (B)"
            E.loc[(E.B == B) & (E.method == tuned[B]["k_per_heuristic"][h]), "family"] = f"{h} (tuned k)"
        E.loc[(E.B == B) & (E.method == tuned[B]["best_tuned_heuristic"]), "family2"] = "best tuned heuristic"
    E2 = pd.concat([E.dropna(subset=["family"]), E.dropna(subset=["family2"]).assign(family=lambda x: x.family2)])
    per = E2.groupby(["board", "B", "family"]).agg(J=("J", "mean"), size=("size", "mean")).reset_index()
    summ = per.groupby(["B", "family"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                            fail_rate=("J", lambda v: float((v <= -60).mean())),
                                            size=("size", "mean")).round(3).reset_index()
    W = per.pivot_table(index=["board"], columns="family", values="J", aggfunc="mean")  # mean over B=8,16
    res = {}
    for comp in ("C3 head (fill B)", "best tuned heuristic", "DH-fill"):
        dlt = (W["DH (STOP)"] - W[comp]).to_numpy()
        m_, lo, hi = paired_bootstrap_mean_ci(dlt)
        res[comp] = {"dJ": m_, "ci": [lo, hi]}
    verdict = {"tuning": tuned, "contrasts_DH_minus": res,
               "PASS": bool(all(res[c]["ci"][0] > 0 for c in ("C3 head (fill B)", "best tuned heuristic")))}
    summ.to_csv(out / "step0a_returns_summary.csv", index=False)
    (out / "step0a_returns_verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(json.dumps(verdict, indent=1, default=str))


if __name__ == "__main__":
    main()
