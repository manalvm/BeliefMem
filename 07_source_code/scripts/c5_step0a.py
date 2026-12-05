"""C5 step 0a: is the DECISION target (near-optimal action incl. STOP at a given set S) learnable, where C3's
utility/ranking targets were not?  Offline: uses only the saved C3 Kaggle training shards (greedy traces with
EXACT marginal gains); no new simulation, no validation/test boards.

Pre-stated (before running):
  states   : greedy-oracle prefixes S_k, k = 0..15, of C3 TRAINING boards; train 0..199, held-out eval 300..399
  A*(S)    : {e available : g(e|S) >= max_e' g(e'|S) - eps} U {STOP if max g <= eps}, eps = 0.05 moves
  loss     : -log P(A*) (total probability of the near-optimal set) over {available memories, STOP}
  metric   : top-1 near-optimal rate on held-out states, overall and on DECISIVE states (|A*| <= 25% of actions)
  compare  : C3 marginal head (U_n200_s0, same training boards), next pick of fifo / dedup_latest / jump_priority, chance
  pass     : new head - max(C3 head, best heuristic) >= 0.10 on decisive states, board-bootstrap 95% CI > 0 (3 seeds avg)
Usage: python scripts/c5_step0a.py --c3 results/kaggle_c3/results_boardmem_full/c3
"""
import argparse
import json
import _common  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

EPS = 0.05


def load_boards(C3: Path, boards, cfg):
    cs = [(st, p) for st in cfg["settings"] for p in cfg["slip_p"]]
    out = []
    for b in boards:
        st, p = cs[b % len(cs)]
        d = pd.read_pickle(C3 / "data" / f"train_{st}_{p}_{b}.pkl")
        d["setting"], d["p"], d["board"] = st, p, b
        out.append(d)
    return out


def states(boards):
    """Arrays over boards: X (n,m,F), prefix (n,K,m), avail (n,K,m), nearopt (n,K,m), stop_ok (n,K)."""
    X = np.stack([d["X"] for d in boards]).astype(np.float32)
    n, m = X.shape[:2]
    K = boards[0]["greedy_gains"].shape[0]
    prefix = np.zeros((n, K, m), np.float32)
    G = np.stack([d["greedy_gains"] for d in boards]).astype(np.float64)
    for i, d in enumerate(boards):
        ch = list(d["greedy_chosen"])
        for k in range(K):
            prefix[i, k, ch[:k]] = 1
    avail = ~np.isnan(G)
    gmax = np.where(avail, G, -np.inf).max(-1)
    nearopt = avail & (np.nan_to_num(G, nan=-np.inf) >= gmax[..., None] - EPS)
    stop_ok = gmax <= EPS
    return X, prefix, avail, nearopt, stop_ok


class DecisionHead(nn.Module):
    """C3 manager network (shared encoder + set-conditioned marginal head) plus a STOP logit."""

    def __init__(self, d_in, seed):
        super().__init__()
        from boardmem.manager import ManagerConfig, build_manager
        torch.manual_seed(seed)
        self.cfg = ManagerConfig(seed=seed)
        self.base = build_manager(d_in, self.cfg)
        d = self.cfg.d
        self.stop = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, X, prefix):
        z, h = self.base.encode(X)
        item = self.base.marginal(z, h, prefix)                                   # (n,K,m)
        cnt = prefix.sum(-1, keepdim=True)
        c = (prefix @ z) / cnt.clamp(min=1)
        stop = self.stop(torch.cat([h[:, None].expand_as(c), c, cnt / 16.0], -1))  # (n,K,1)
        return torch.cat([item, stop], -1)                                        # (n,K,m+1)


def train(seed, tr, steps=2000, batch=32):
    X, prefix, avail, nearopt, stop_ok = tr
    rng = np.random.default_rng(seed)
    net = DecisionHead(X.shape[-1], seed)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    allowed = np.concatenate([avail, np.ones(stop_ok.shape + (1,), bool)], -1)
    target = np.concatenate([nearopt, stop_ok[..., None]], -1)
    T = torch.as_tensor
    for _ in range(steps):
        bi = rng.choice(len(X), size=min(batch, len(X)), replace=False)
        lg = net(T(X[bi]), T(prefix[bi]))
        lg = lg.masked_fill(~T(allowed[bi]), -1e9)
        lse_all = torch.logsumexp(lg, -1)
        lse_tgt = torch.logsumexp(lg.masked_fill(~T(target[bi]), -1e9), -1)
        loss = (lse_all - lse_tgt).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, float(loss.detach())


def evaluate_choice(choice, ev):
    """choice (n,K) index in 0..m (m = STOP) -> correct (n,K) bool."""
    X, prefix, avail, nearopt, stop_ok = ev
    m = X.shape[1]
    tgt = np.concatenate([nearopt, stop_ok[..., None]], -1)
    return np.take_along_axis(tgt, choice[..., None], -1)[..., 0]


def main():
    from boardmem.heuristics import HEURISTICS
    from boardmem.manager import load_manager
    from boardmem.stats import paired_bootstrap_mean_ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3", required=True)
    ap.add_argument("--out", default=str(_common.ROOT / "results" / "c5_step0a"))
    args = ap.parse_args()
    C3, out = Path(args.c3), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(C3 / "c3_config_used.json"))
    torch.set_num_threads(4)
    trB, evB = load_boards(C3, range(0, 200), cfg), load_boards(C3, range(300, 400), cfg)
    tr, ev = states(trB), states(evB)
    X, prefix, avail, nearopt, stop_ok = ev
    n, K, m = avail.shape
    n_ok = nearopt.sum(-1) + stop_ok
    n_act = avail.sum(-1) + 1
    decisive = n_ok <= 0.25 * n_act
    res = {}
    # chance: expected near-optimal rate of a uniformly random allowed action
    res["chance"] = n_ok / n_act
    # new decision head, 3 seeds
    for s in (0, 1, 2):
        net, fl = train(s, tr)
        with torch.no_grad():
            lg = net(torch.as_tensor(X), torch.as_tensor(prefix)).numpy()
        allowed = np.concatenate([avail, np.ones((n, K, 1), bool)], -1)
        res[f"decision_head_s{s}"] = evaluate_choice(np.where(allowed, lg, -np.inf).argmax(-1), ev).astype(float)
        print(f"[0a] seed {s} final train loss {fl:.3f}", flush=True)
    res["decision_head"] = np.mean([res[f"decision_head_s{s}"] for s in (0, 1, 2)], 0)
    # C3 marginal head (trained on the same boards 0..199), no STOP
    man = load_manager(C3 / "models" / "U_n200_s0.pt")
    with torch.no_grad():
        z, h = man.model.encode(torch.as_tensor(X))
        sc = man.model.marginal(z, h, torch.as_tensor(prefix)).numpy()
    res["C3_marginal_head"] = evaluate_choice(np.where(avail, sc, -np.inf).argmax(-1), ev).astype(float)
    # heuristics: their next pick given the expert prefix S_k
    for hn in ("fifo", "dedup_latest", "jump_priority"):
        ch = np.zeros((n, K), int)
        for i, d in enumerate(evB):
            mem = {k: d[k] for k in ("t",)}
            # rebuild public arrays from the C3 features is not possible -> rebuild the history
            from boardmem.c3 import build_instance
            inst = build_instance({"split": "train", "board": d["board"], "setting": d["setting"], "p": d["p"]}, cfg)
            mem = inst["mem"]
            order = HEURISTICS[hn](mem, list(range(m)), m, n=cfg["n"], p=d["p"])
            for k in range(K):
                S = set(np.flatnonzero(prefix[i, k]).tolist())
                ch[i, k] = next(e for e in order if e not in S)
        res[hn] = evaluate_choice(ch, ev).astype(float)
    rows = []
    for name, v in res.items():
        if name.startswith("decision_head_s"):
            continue
        for sub, mask in (("all states", np.ones_like(decisive)), ("decisive states", decisive)):
            per_board = np.array([v[i][mask[i]].mean() if mask[i].any() else np.nan for i in range(n)])
            rows.append({"method": name, "subset": sub, "top1_near_optimal": float(np.nanmean(per_board)),
                         "n_states": int(mask.sum())})
    R = pd.DataFrame(rows)
    # pre-stated pass criterion on decisive states
    pb = lambda v: np.array([v[i][decisive[i]].mean() if decisive[i].any() else np.nan for i in range(n)])
    dh = pb(res["decision_head"])
    best_other = max(("C3_marginal_head", "fifo", "dedup_latest", "jump_priority"), key=lambda k: np.nanmean(pb(res[k])))
    diff = dh - pb(res[best_other]); ok = ~np.isnan(diff)
    d, lo, hi = paired_bootstrap_mean_ci(diff[ok])
    seeds = {s: float(np.nanmean(pb(res[f"decision_head_s{s}"]))) for s in (0, 1, 2)}
    verdict = {"eps": EPS, "best_comparator": best_other, "diff_decisive": d, "ci": [lo, hi],
               "per_seed_decision_head_decisive": seeds, "share_decisive_states": float(decisive.mean()),
               "share_states_stop_near_optimal": float(stop_ok.mean()),
               "PASS": bool(d >= 0.10 and lo > 0)}
    R.to_csv(out / "step0a_top1_near_optimal.csv", index=False)
    (out / "step0a_verdict.json").write_text(json.dumps(verdict, indent=2))
    pd.set_option("display.width", 200)
    print(R.pivot_table(index="method", columns="subset", values="top1_near_optimal").round(3))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
