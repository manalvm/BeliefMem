"""C5 EXPLORATORY (run despite the failed step-0a+ gate): one on-policy DAgger round for the decision head.

Only C3 TRAINING boards: 0..199 DAgger training, 200..299 tuning (k_min safeguard), 300..399 evaluation
(same as step 0a+). No validation / test boards. Frozen DPT, exact J.
Round 0  = step-0a decision heads (seeds 0,1,2; trained on expert/greedy states of boards 0..199).
Round 1  = retrained from scratch (same seed, 3000 steps) on expert states + states visited by the round-0 head
           (its own picks, continued past STOP up to 16), each labelled by the exact one-step expert:
           A*(S) = {e : g(e|S) >= max g - eps} U {STOP if max g <= eps}, eps = 0.05.
Decoding : 'stop' (STOP allowed), 'fill' (never stop), 'safe' (STOP only after k_min items; k_min per B tuned on
           boards 200..299 from {0,1,2,3,4,6,8,12,16} <= B, seed-averaged mean J).
Usage: python scripts/c5_dagger.py --c3 results/kaggle_c3/results_boardmem_full/c3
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
spec = importlib.util.spec_from_file_location("s0a", HERE / "c5_step0a.py"); s0a = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0a)
EPS, SEEDS, KMAX = s0a.EPS, (0, 1, 2), 16
KMIN_GRID = [0, 1, 2, 3, 4, 6, 8, 12, 16]


def decode(net, X, B, rule="stop", k_min=0):
    m = X.shape[0]
    chosen = []
    with torch.no_grad():
        for _ in range(min(B, m)):
            pre = np.zeros((1, 1, m), np.float32); pre[0, 0, chosen] = 1
            lg = net(torch.as_tensor(X[None]), torch.as_tensor(pre))[0, 0].numpy().astype(np.float64)
            lg[chosen] = -np.inf
            if rule == "fill" or (rule == "safe" and len(chosen) < k_min):
                lg[m] = -np.inf
            a = int(np.argmax(lg))
            if a == m:
                break
            chosen.append(a)
    return chosen


def expert_gains(ev, S, m):
    rem = [e for e in range(m) if e not in S]
    base = ev.value(tuple(S))
    vals = ev.values([tuple(S) + (e,) for e in rem])
    g = np.full(m, np.nan)
    g[rem] = np.array(vals) - base
    return g


def records_to_states(recs):
    """recs: list of dicts X (m,F), prefixes (K,m) float, gains (K,m) with NaN = unavailable."""
    X = np.stack([r["X"] for r in recs]).astype(np.float32)
    prefix = np.stack([r["prefixes"] for r in recs]).astype(np.float32)
    G = np.stack([r["gains"] for r in recs])
    avail = ~np.isnan(G)
    gmax = np.where(avail, G, -np.inf).max(-1)
    nearopt = avail & (np.nan_to_num(G, nan=-np.inf) >= gmax[..., None] - EPS)
    return X, prefix, avail, nearopt, gmax <= EPS


def expert_records(boards):
    out = []
    for d in boards:
        m = d["X"].shape[0]; ch = list(d["greedy_chosen"])
        pre = np.zeros((KMAX, m), np.float32)
        for k in range(KMAX):
            pre[k, ch[:k]] = 1
        out.append({"X": d["X"], "prefixes": pre, "gains": d["greedy_gains"].astype(np.float64)})
    return out


def onpolicy_record(net, d, ev):
    """States visited by `net` (its own picks, continued past STOP) + exact expert gains at each."""
    m = d["X"].shape[0]
    traj = decode(net, d["X"], KMAX, rule="fill")
    pre = np.zeros((KMAX, m), np.float32); G = np.full((KMAX, m), np.nan)
    for k in range(KMAX):
        pre[k, traj[:k]] = 1
        G[k] = expert_gains(ev, traj[:k], m)
    return {"X": d["X"], "prefixes": pre, "gains": G}


def accuracy(net, st):
    X, prefix, avail, nearopt, stop_ok = st
    with torch.no_grad():
        lg = net(torch.as_tensor(X), torch.as_tensor(prefix)).numpy()
    allowed = np.concatenate([avail, np.ones(stop_ok.shape + (1,), bool)], -1)
    choice = np.where(allowed, lg, -np.inf).argmax(-1)
    tgt = np.concatenate([nearopt, stop_ok[..., None]], -1)
    ok = np.take_along_axis(tgt, choice[..., None], -1)[..., 0]
    n_ok = nearopt.sum(-1) + stop_ok; n_act = avail.sum(-1) + 1
    dec = n_ok <= 0.25 * n_act
    wrong_stop = (choice == X.shape[1]) & ~stop_ok   # stops although the expert says "keep adding"
    return {"acc_all": float(ok.mean()), "acc_decisive": float(ok[dec].mean()) if dec.any() else np.nan,
            "premature_stop_rate": float(wrong_stop[~stop_ok].mean()) if (~stop_ok).any() else np.nan,
            "n_states": int(ok.size)}


def main():
    from boardmem.c3 import agent_for, build_instance
    from boardmem.manager import load_manager
    from boardmem.oracle import SubsetEvaluator
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--s0a", default=str(_common.ROOT / "results" / "c5_step0a"))
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_dagger"))
    args = ap.parse_args()
    C3, S0A, out = Path(args.c3), Path(args.s0a), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    cfg.update(backbone_path=str(_common.ROOT / cfg["backbone"]), device="cpu")
    torch.set_num_threads(4)
    T = 4 * cfg["n"]
    agent = agent_for(cfg["backbone_path"], "cpu")
    t0 = time.time()

    def inst_ev(d):
        inst = build_instance({"split": "train", "board": d["board"], "setting": d["setting"], "p": d["p"]}, cfg)
        return SubsetEvaluator(agent, inst["mem"], inst["current"].P, T)

    trB = s0a.load_boards(C3, range(0, 200), cfg)
    tuB = s0a.load_boards(C3, range(200, 300), cfg)
    evB = s0a.load_boards(C3, range(300, 400), cfg)
    d_in = trB[0]["X"].shape[1]
    R0 = {}
    for s in SEEDS:
        net = s0a.DecisionHead(d_in, s); net.load_state_dict(torch.load(S0A / f"decision_head_s{s}.pt")); net.eval(); R0[s] = net
    # ---------------- DAgger round 1 (training boards only)
    exp_tr = expert_records(trB)
    D1 = {}
    for s in SEEDS:
        f = out / f"dagger1_s{s}.pt"
        onp = [onpolicy_record(R0[s], d, inst_ev(d)) for d in trB]
        pd.to_pickle(onp, out / f"dagger1_onpolicy_states_s{s}.pkl")
        net, loss = s0a.train(s, records_to_states(exp_tr + onp), steps=3000)
        torch.save(net.state_dict(), f); D1[s] = net
        print(f"[dagger] seed {s}: on-policy states collected + retrained (loss {loss:.3f}) {time.time() - t0:.0f}s", flush=True)
    # ---------------- evaluation rows (tune + eval boards)
    c3man = load_manager(C3 / "models" / "U_n200_s0.pt")
    rows, acc_rows = [], []
    for split, boards in (("tune", tuB), ("eval", evB)):
        for d in boards:
            ev = inst_ev(d)
            base = {"split": split, "board": d["board"], "setting": d["setting"], "p": d["p"]}
            for B in (8, 16):
                sels = {}
                for tag, nets in (("R0", R0), ("D1", D1)):
                    for s, net in nets.items():
                        sels[(tag, "stop", None, s)] = decode(net, d["X"], B, "stop")
                        sels[(tag, "fill", None, s)] = decode(net, d["X"], B, "fill")
                        for km in [k for k in KMIN_GRID if 0 < k < B]:
                            sels[(tag, "safe", km, s)] = decode(net, d["X"], B, "safe", km)
                Js = ev.values([tuple(v) for v in sels.values()])
                for (key, sel), J in zip(sels.items(), Js):
                    rows.append({**base, "B": B, "model": key[0], "rule": key[1], "k_min": key[2], "seed": key[3],
                                 "J": J, "size": len(sel)})
            if split == "eval":  # decision accuracy on the manager's OWN states (exact expert labels)
                for tag, nets in (("R0", R0), ("D1", D1)):
                    for s, net in nets.items():
                        for tag2, src in (("R0", R0[s]), ("D1", D1[s])):
                            if tag2 != tag:
                                continue
                            st = records_to_states([onpolicy_record(src, d, ev)])
                            acc_rows.append({**base, "model": tag, "seed": s, "states": "own", **accuracy(net, st)})
                        st = records_to_states(expert_records([d]))
                        acc_rows.append({**base, "model": tag, "seed": s, "states": "expert", **accuracy(net, st)})
        print(f"[dagger] {split} evaluated {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows); A = pd.DataFrame(acc_rows)
    R.to_csv(out / "dagger_rows.csv.gz", index=False); A.to_csv(out / "dagger_accuracy_rows.csv", index=False)

    # ---------------- k_min tuning on boards 200..299 (seed-averaged mean J)
    kmin = {}
    for tag in ("R0", "D1"):
        for B in (8, 16):
            sub = R[(R.split == "tune") & (R.model == tag) & (R.B == B)]
            cand = {0: sub[sub.rule == "stop"].J.mean(), B: sub[sub.rule == "fill"].J.mean()}
            cand.update({k: sub[(sub.rule == "safe") & (sub.k_min == k)].J.mean() for k in KMIN_GRID if 0 < k < B})
            kmin[(tag, B)] = max(cand, key=lambda k: (round(cand[k], 9), -k))
    # ---------------- assemble evaluation table (boards 300..399)
    E = R[R.split == "eval"]
    fam_rows = []
    for tag in ("R0", "D1"):
        for B in (8, 16):
            e = E[(E.model == tag) & (E.B == B)]
            k = kmin[(tag, B)]
            safe = e[e.rule == "stop"] if k == 0 else e[e.rule == "fill"] if k == B else e[(e.rule == "safe") & (e.k_min == k)]
            for fam, sub in ((f"{tag} STOP", e[e.rule == "stop"]), (f"{tag} fill-B", e[e.rule == "fill"]),
                             (f"{tag} safeguard (k_min={k})", safe)):
                g = sub.groupby("board").agg(J=("J", "mean"), size=("size", "mean")).reset_index()
                fam_rows += [{"board": r.board, "B": B, "family": fam.split(" (")[0] if "safeguard" in fam else fam,
                              "label": fam, "J": r.J, "size": r.size} for r in g.itertuples()]
    base0 = pd.read_csv(S0A / "step0a_returns_rows.csv.gz")
    v0 = json.loads((S0A / "step0a_returns_verdict.json").read_text())
    b0 = base0[base0.split == "eval"]
    for B in (8, 16):
        bt = v0["tuning"][str(B)]["best_tuned_heuristic"]
        for fam, meth in (("C3 head (fill B)", "C3_head"), ("jump_priority (B)", f"jump_priority_k{B}"),
                          (f"best tuned-k rule ({bt})", bt), ("greedy oracle", "greedy_oracle"), ("random", "random")):
            sub = b0[(b0.B == B) & (b0.method == meth)]
            fam_rows += [{"board": r.board, "B": B, "family": fam.split(" (")[0] if fam.startswith("best") else fam,
                          "label": fam, "J": r.J, "size": r.size} for r in sub.itertuples()]
    F = pd.DataFrame(fam_rows)
    summ = (F.groupby(["B", "label"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                          fail_rate=("J", lambda v: float((v <= -60).mean())), size=("size", "mean"))
            .round(3).reset_index().sort_values(["B", "J_mean"], ascending=[True, False]))
    W = F.pivot_table(index="board", columns="family", values="J", aggfunc="mean")  # pooled over B = 8, 16
    contrasts = {}
    for a, b in [("D1 safeguard", "best tuned-k rule"), ("D1 safeguard", "jump_priority (B)"),
                 ("D1 safeguard", "C3 head (fill B)"), ("D1 safeguard", "R0 safeguard"), ("D1 STOP", "R0 STOP"),
                 ("D1 fill-B", "R0 fill-B"), ("D1 fill-B", "best tuned-k rule"), ("D1 STOP", "best tuned-k rule")]:
        m_, lo, hi = paired_bootstrap_mean_ci((W[a] - W[b]).to_numpy())
        contrasts[f"{a} - {b}"] = {"dJ": round(m_, 3), "ci": [round(lo, 3), round(hi, 3)]}
    acc = A.groupby(["model", "states"])[["acc_all", "acc_decisive", "premature_stop_rate"]].mean().round(3)
    report = {"label": "EXPLORATORY - run despite the failed step-0a+ gate; C3 training boards only",
              "k_min_tuned_on_boards_200_299": {f"{t}_B{B}": k for (t, B), k in kmin.items()}, "contrasts_pooled_B8_B16": contrasts}
    summ.to_csv(out / "dagger_summary.csv", index=False); acc.to_csv(out / "dagger_decision_accuracy.csv")
    (out / "dagger_report.json").write_text(json.dumps(report, indent=2))
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(summ.to_string(index=False)); print(acc); print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
