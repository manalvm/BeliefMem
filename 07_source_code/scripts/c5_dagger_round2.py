"""C5 EXPLORATORY: second on-policy DAgger round (run despite the failed step-0a+ gate).
Same boards and protocol as c5_dagger.py (C3 training boards: 0..199 train, 200..299 k_min tuning, 300..399 eval).
Round 2 = retrained from scratch (same seed, 3000 steps) on expert states + round-0 on-policy states + states visited
by the round-1 manager, all labelled by the exact one-step expert (eps = 0.05).
Usage: python scripts/c5_dagger_round2.py --c3 results/kaggle_c3/results_boardmem_full/c3
"""
import argparse
import importlib.util
import json
import time
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dg", HERE / "c5_dagger.py"); dg = importlib.util.module_from_spec(spec); spec.loader.exec_module(dg)
s0a = dg.s0a
SEEDS, KMIN_GRID = dg.SEEDS, dg.KMIN_GRID


def main():
    from boardmem.c3 import agent_for, build_instance
    from boardmem.oracle import SubsetEvaluator
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--s0a", default=str(_common.ROOT / "results" / "c5_step0a"))
    ap.add_argument("--d1", default=str(_common.ROOT / "results" / "c5_dagger"))
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_dagger_r2"))
    args = ap.parse_args()
    C3, S0A, D1DIR, out = Path(args.c3), Path(args.s0a), Path(args.d1), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    cfg.update(backbone_path=str(_common.ROOT / cfg["backbone"]), device="cpu")
    torch.set_num_threads(4)
    agent = agent_for(cfg["backbone_path"], "cpu")
    t0 = time.time()

    def inst_ev(d):
        inst = build_instance({"split": "train", "board": d["board"], "setting": d["setting"], "p": d["p"]}, cfg)
        return SubsetEvaluator(agent, inst["mem"], inst["current"].P, 4 * cfg["n"])

    trB = s0a.load_boards(C3, range(0, 200), cfg)
    tuB = s0a.load_boards(C3, range(200, 300), cfg)
    evB = s0a.load_boards(C3, range(300, 400), cfg)
    d_in = trB[0]["X"].shape[1]
    exp_tr = dg.expert_records(trB)
    D2 = {}
    for s in SEEDS:
        d1 = s0a.DecisionHead(d_in, s); d1.load_state_dict(torch.load(D1DIR / f"dagger1_s{s}.pt")); d1.eval()
        onp0 = pd.read_pickle(D1DIR / f"dagger1_onpolicy_states_s{s}.pkl")
        onp1 = [dg.onpolicy_record(d1, d, inst_ev(d)) for d in trB]
        pd.to_pickle(onp1, out / f"dagger2_onpolicy_states_s{s}.pkl")
        net, loss = s0a.train(s, dg.records_to_states(exp_tr + onp0 + onp1), steps=3000)
        torch.save(net.state_dict(), out / f"dagger2_s{s}.pt"); D2[s] = net
        print(f"[dagger2] seed {s}: retrained (loss {loss:.3f}) {time.time() - t0:.0f}s", flush=True)
    rows, acc_rows = [], []
    for split, boards in (("tune", tuB), ("eval", evB)):
        for d in boards:
            ev = inst_ev(d)
            base = {"split": split, "board": d["board"], "setting": d["setting"], "p": d["p"]}
            for B in (8, 16):
                sels = {}
                for s, net in D2.items():
                    sels[("D2", "stop", None, s)] = dg.decode(net, d["X"], B, "stop")
                    sels[("D2", "fill", None, s)] = dg.decode(net, d["X"], B, "fill")
                    for km in [k for k in KMIN_GRID if 0 < k < B]:
                        sels[("D2", "safe", km, s)] = dg.decode(net, d["X"], B, "safe", km)
                for (key, sel), J in zip(sels.items(), ev.values([tuple(v) for v in sels.values()])):
                    rows.append({**base, "B": B, "model": key[0], "rule": key[1], "k_min": key[2], "seed": key[3],
                                 "J": J, "size": len(sel)})
            if split == "eval":
                for s, net in D2.items():
                    acc_rows.append({**base, "model": "D2", "seed": s, "states": "own",
                                     **dg.accuracy(net, dg.records_to_states([dg.onpolicy_record(net, d, ev)]))})
                    acc_rows.append({**base, "model": "D2", "seed": s, "states": "expert",
                                     **dg.accuracy(net, dg.records_to_states(dg.expert_records([d])))})
        print(f"[dagger2] {split} evaluated {time.time() - t0:.0f}s", flush=True)
    R = pd.concat([pd.read_csv(D1DIR / "dagger_rows.csv.gz"), pd.DataFrame(rows)], ignore_index=True)
    A = pd.concat([pd.read_csv(D1DIR / "dagger_accuracy_rows.csv"), pd.DataFrame(acc_rows)], ignore_index=True)
    pd.DataFrame(rows).to_csv(out / "dagger2_rows.csv.gz", index=False); pd.DataFrame(acc_rows).to_csv(out / "dagger2_accuracy_rows.csv", index=False)
    kmin = {}
    for tag in ("R0", "D1", "D2"):
        for B in (8, 16):
            sub = R[(R.split == "tune") & (R.model == tag) & (R.B == B)]
            cand = {0: sub[sub.rule == "stop"].J.mean(), B: sub[sub.rule == "fill"].J.mean()}
            cand.update({k: sub[(sub.rule == "safe") & (sub.k_min == k)].J.mean() for k in KMIN_GRID if 0 < k < B})
            kmin[(tag, B)] = max(cand, key=lambda k: (round(cand[k], 9), -k))
    E = R[R.split == "eval"]
    fam = []
    for tag in ("R0", "D1", "D2"):
        for B in (8, 16):
            e = E[(E.model == tag) & (E.B == B)]
            k = kmin[(tag, B)]
            safe = e[e.rule == "stop"] if k == 0 else e[e.rule == "fill"] if k == B else e[(e.rule == "safe") & (e.k_min == k)]
            for name, label, sub in ((f"{tag} STOP", f"{tag} STOP", e[e.rule == "stop"]), (f"{tag} fill-B", f"{tag} fill-B", e[e.rule == "fill"]),
                                     (f"{tag} safeguard", f"{tag} safeguard (k_min={k})", safe)):
                g = sub.groupby("board").agg(J=("J", "mean"), size=("size", "mean")).reset_index()
                fam += [{"board": r.board, "B": B, "family": name, "label": label, "J": r.J, "size": r.size} for r in g.itertuples()]
    b0 = pd.read_csv(S0A / "step0a_returns_rows.csv.gz"); b0 = b0[b0.split == "eval"]
    v0 = json.loads((S0A / "step0a_returns_verdict.json").read_text())
    for B in (8, 16):
        bt = v0["tuning"][str(B)]["best_tuned_heuristic"]
        for name, label, meth in (("C3 head (fill B)", "C3 head (fill B)", "C3_head"), ("jump_priority (B)", "jump_priority (B)", f"jump_priority_k{B}"),
                                  ("best tuned-k rule", f"best tuned-k rule ({bt})", bt), ("greedy oracle", "greedy oracle", "greedy_oracle"),
                                  ("random", "random", "random")):
            sub = b0[(b0.B == B) & (b0.method == meth)]
            fam += [{"board": r.board, "B": B, "family": name, "label": label, "J": r.J, "size": r.size} for r in sub.itertuples()]
    F = pd.DataFrame(fam)
    summ = (F.groupby(["B", "label"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                          fail_rate=("J", lambda v: float((v <= -60).mean())), size=("size", "mean"))
            .round(3).reset_index().sort_values(["B", "J_mean"], ascending=[True, False]))
    W = F.pivot_table(index="board", columns="family", values="J", aggfunc="mean")
    contrasts = {}
    for a, b in [("D2 STOP", "D1 STOP"), ("D2 fill-B", "D1 fill-B"), ("D2 safeguard", "D1 safeguard"),
                 ("D2 STOP", "best tuned-k rule"), ("D2 safeguard", "best tuned-k rule"), ("D2 fill-B", "best tuned-k rule"),
                 ("D2 STOP", "jump_priority (B)"), ("D2 safeguard", "jump_priority (B)"), ("D2 STOP", "C3 head (fill B)"),
                 ("D2 safeguard", "C3 head (fill B)"), ("D2 STOP", "R0 STOP")]:
        m_, lo, hi = paired_bootstrap_mean_ci((W[a] - W[b]).to_numpy())
        contrasts[f"{a} - {b}"] = {"dJ": round(m_, 3), "ci": [round(lo, 3), round(hi, 3)]}
    acc = A.groupby(["model", "states"])[["acc_all", "acc_decisive", "premature_stop_rate"]].mean().round(3)
    report = {"label": "EXPLORATORY - DAgger round 2, run despite the failed step-0a+ gate; C3 training boards only",
              "k_min_tuned_on_boards_200_299": {f"{t}_B{B}": k for (t, B), k in kmin.items()}, "contrasts_pooled_B8_B16": contrasts}
    summ.to_csv(out / "dagger2_summary.csv", index=False); acc.to_csv(out / "dagger2_decision_accuracy.csv")
    (out / "dagger2_report.json").write_text(json.dumps(report, indent=2))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(acc); print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
