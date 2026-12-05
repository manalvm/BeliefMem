"""Experiment C Stage 3: Direct Learned Memory Manager (DLMM). Design: C_DLMM_STAGE3_DESIGN.md; protocol: C_DLMM_STAGE3.md.

Phases (each resumable; `all` runs every unfinished phase in order):
  teacher  T1  traced T-L-fact teacher on training boards (features + every evaluated set)
  train0       main grid (encoder x tau) + ablations, 3 seeds each
  val0         validation: comparators, teacher, T-L-fact-lite, every round-0 student variant (true returns)
  select0      choose (config, decoding, kappa) on validation
  dagger1/2    on-policy states of the selected ensemble labelled by the imagined teacher, retrain; val1/val2
  select       choose DAgger rounds; validation GATE (student > point IMAGINE and retained gain >= 0.5)
  test         test boards, DPT seeds 0 (primary), 1, 2: comparators, teacher, lite, student, greedy oracle, timings
  analyse      pre-registered decision P1-P4, secondary, descriptive
Usage: python scripts/c_dlmm_stage3.py --mode full|dev|quick --phase all --workers 4
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import _common  # noqa: F401
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

N, FAIL, NET_SHA = 30, -60.0, "07ec22a48822e73a7b935b205de96b31328d989ce9a3f204ab82ad3495487058"
NET = "checkpoints/c_belief_net_pure.pt"
SETTINGS = ["S1", "S1-NS", "S1-REC", "S1-NS-short", "S1-REC-short"]
PS = [0.0, 0.1, 0.2]
CELLS = list(product(SETTINGS, PS))
SHORT = {"S1-NS-short", "S1-REC-short"}
MODES = {   # seed ranges (layouts use seed and seed + 50,000) and sizes
    "full": dict(train_off=5_000_000, n_train=3000, val_off=5_100_000, n_val=100, test_off=5_200_000, n_test=100,
                 dpt_test=(0, 1, 2), steps=6000, seeds=(0, 1, 2), dagger_n=1500, dagger_rounds=2, ablations=True),
    "dev": dict(train_off=5_300_000, n_train=480, val_off=5_301_000, n_val=20, test_off=None, n_test=0,
                dpt_test=(), steps=3000, seeds=(0,), dagger_n=240, dagger_rounds=1, ablations=False),
    "quick": dict(train_off=9_500_000, n_train=40, val_off=9_510_000, n_val=2, test_off=9_520_000, n_test=2,
                  dpt_test=(0,), steps=60, seeds=(0, 1, 2), dagger_n=8, dagger_rounds=2, ablations=True),
}
TAUS, KAPPAS, DECODES = (0.5, 1.0, 2.0), (0.0, 5.0, 20.0), ("truncate", "stop")
MAIN = [{"name": f"{e}_tau{t:g}", "encoder": e, "tau": t} for e in ("transformer", "gnn") for t in TAUS]
BASE = {"encoder": "gnn", "tau": 1.0}          # ablation base = GNN, tau 1 (best in the development pilot)
ABL = [{**BASE, "name": "abl_nobelief", "use_belief": False}, {**BASE, "name": "abl_nolistwise", "listwise": False},
       {**BASE, "name": "abl_norisk", "risk": False}, {**BASE, "name": "abl_novisit", "use_visit": False},
       {**BASE, "name": "abl_pointwise", "pointwise": True},
       {"encoder": "transformer", "tau": 1.0, "name": "abl_nograph", "graph_bias": False}]   # vs transformer_tau1
_C = {}


# ------------------------------------------------------------------------------------------------ shared helpers
def ctx(dpt_seed=0):
    import torch
    torch.set_num_threads(1)
    from boardmem.belief import build_belief_net
    from boardmem.c3 import agent_for
    root = _common.ROOT
    if "net" not in _C:
        net = build_belief_net(N); net.load_state_dict(torch.load(root / NET)); net.eval(); _C["net"] = net
        _C["cfg"] = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
    return _C["net"], agent_for(str(root / _C["cfg"]["checkpoints"][dpt_seed]), "cpu"), _C["cfg"]


def instance(seed, st, p):
    from boardmem import c5confirm as A
    bank, cur, nj = A.build_instance(seed, st, p)
    return bank.public(), cur, nj, A.SETTINGS.index(st)


def teacher_run(net, ag, mem, seed, p, sidx, width=4, n_samp=None, trace=False):
    from boardmem.itmm_teacher import ImaginedEvaluator, imagined_beam
    from boardmem.teacher_trace import stage2_teacher_inputs, traced_beam
    t0 = time.perf_counter()
    M, p_hat, K = stage2_teacher_inputs(net, ag, mem, N, seed, p, sidx)
    if n_samp:
        K = K[:n_samp]
    ev = ImaginedEvaluator(ag, mem, K, 4 * N)
    if trace:
        res, table, groups = traced_beam(ev, list(range(len(mem["s"]))), (8, 16), width)
    else:
        res = imagined_beam(ev, list(range(len(mem["s"]))), (8, 16), lambda x: float(x.mean()), width); table = groups = None
    return res, table, groups, time.perf_counter() - t0, (M, p_hat, ev)


def nets_for(path_list, cfg):
    import torch
    from boardmem.dlmm import load_nets
    key = tuple(path_list)
    if key not in _C:
        _C[key] = load_nets(cfg, [torch.load(p) for p in path_list])
    return _C[key]


def comparators(spec, fp, cfgy, dpt_seed):
    from boardmem import c5confirm as A
    klist = {B: {r: sorted({B, fp["tuned_k"][B][r]}) for r in A.RULES} for B in (8, 16)}
    _, rows = A.job({"seed": spec["seed"], "board": spec["board"], "setting": spec["setting"], "p": spec["p"], "dpt_seed": dpt_seed,
                     "klist": klist, "fp": fp, "bayes_tau": fp["bayes_tau"], "n_samples": cfgy["n_posterior_samples"],
                     "ckpt": str(_common.ROOT / cfgy["checkpoints"][dpt_seed])})
    sel = A.select(pd.DataFrame(rows), fp)
    out = {}
    for B in (8, 16):
        for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
            r = sel[(sel.B == B) & (sel.method == m)].iloc[0]; out[(B, m)] = (float(r.J), int(r.chosen.rsplit("_k", 1)[1]))
    return out


def pool_run(fn, specs, out_dir: Path, name, workers, log):
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if not (out_dir / name(s)).exists()]
    log(f"[{out_dir.name}] {len(specs) - len(todo)} done; running {len(todo)}")
    t0 = time.time(); done = 0
    if todo:
        with mp.get_context("spawn").Pool(workers) as pool:
            for s, res in pool.imap_unordered(fn, todo, chunksize=1):
                tmp = out_dir / (name(s) + ".tmp"); pd.to_pickle(res, tmp); os.replace(tmp, out_dir / name(s)); done += 1
                if done % 50 == 0:
                    log(f"[{out_dir.name}] {done}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    return [pd.read_pickle(out_dir / name(s)) for s in specs]


# ------------------------------------------------------------------------------------------------ jobs
def job_teacher(spec):
    from boardmem.dlmm import features, instance_from_trace
    net, ag, _ = ctx(0)
    mem, cur, nj, sidx = instance(spec["seed"], spec["setting"], spec["p"])
    res, table, groups, secs, (M, p_hat, _) = teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx, trace=True)
    rec = instance_from_trace(features(mem, N, net, ag, p_hat, M), table, groups, res)
    rec.update({"spec": spec, "teacher_sets": res, "secs": secs})
    return spec, rec


def job_dagger(spec):
    """Label every expansion of the student's own greedy states with the imagined teacher (same 32 belief samples)."""
    from boardmem.dlmm import rollout_states
    from boardmem.itmm_teacher import ImaginedEvaluator
    from boardmem.teacher_trace import FAIL as TF, stage2_teacher_inputs
    net, ag, _ = ctx(0)
    mem, cur, nj, sidx = instance(spec["seed"], spec["setting"], spec["p"])
    rec = pd.read_pickle(spec["rec_path"])
    nets = nets_for(spec["model_paths"], spec["cfg"])
    states = rollout_states(nets, rec["feat"], 16, spec["kappa"])
    M, p_hat, K = stage2_teacher_inputs(net, ag, mem, N, spec["seed"], spec["p"], sidx)
    ev = ImaginedEvaluator(ag, mem, K, 4 * N)
    groups, table = [], {}
    for S in states:
        ch = [tuple(sorted(S + (c,))) for c in range(len(mem["s"])) if c not in S]
        for c_, x in zip(ch, ev.samples(ch)):
            table[c_] = (float(x.mean()), float((x <= TF).mean()))
        groups.append((S, ch))
    return spec, {"table": table, "groups": groups}


def student_sets(feat, variants):
    """variants: list of (label, cfg, model_paths, mode, kappa, pointwise) -> {(label, B): set}."""
    from boardmem.dlmm import decode
    out = {}
    for label, cfg, paths, mode, kappa, pw in variants:
        nets = nets_for(paths, cfg)
        for B in (8, 16):
            out[(label, B)] = decode(nets, feat, B, kappa, mode, pointwise=pw)
    return out


def job_val(spec):
    """Validation instance. First call (no shard): comparators, teacher, lite, features; every call: student variants."""
    from boardmem.dlmm import features
    from boardmem.oracle import SubsetEvaluator
    net, ag, cfgy = ctx(0)
    mem, cur, nj, sidx = instance(spec["seed"], spec["setting"], spec["p"])
    ev = SubsetEvaluator(ag, mem, cur.P, 4 * N)
    base = spec.get("base")
    if base is None:
        comp = comparators(spec, spec["fp"], cfgy, 0)
        res, _, _, tsec, (M, p_hat, _) = teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx)
        lite, _, _, lsec, _ = teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx, width=1, n_samp=8)
        feat = features(mem, N, net, ag, p_hat, M)
        rows = []
        for B in (8, 16):
            for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
                rows.append({"method": m, "B": B, "J": comp[(B, m)][0], "size": comp[(B, m)][1]})
            for m, S in (("teacher T-L-fact", res[B]), ("T-L-fact-lite", lite[B])):
                rows.append({"method": m, "B": B, "J": ev.value(S), "size": len(S)})
        base = {"feat": feat, "rows": rows}
    rows = list(base["rows"]) if spec.get("include_base", True) else []
    for (label, B), S in student_sets(base["feat"], spec["variants"]).items():
        rows.append({"method": label, "B": B, "J": ev.value(S), "size": len(S)})
    meta = {k: spec[k] for k in ("board", "setting", "p", "seed")}
    return spec, {"base": base, "rows": [{**meta, **r} for r in rows]}


def job_test(spec):
    import torch
    from boardmem.dlmm import decode, features
    from boardmem.belief import learned_marginals
    from boardmem.bayes_imagine import estimate_slip
    from boardmem.oracle import SubsetEvaluator, greedy_oracle
    ds = spec["dpt_seed"]
    net, ag, cfgy = ctx(ds)
    mem, cur, nj, sidx = instance(spec["seed"], spec["setting"], spec["p"])
    ev = SubsetEvaluator(ag, mem, cur.P, 4 * N)
    comp = comparators(spec, spec["fp"], cfgy, ds)
    res, _, _, tsec, _ = teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx)
    lite, _, _, lsec, _ = teacher_run(net, ag, mem, spec["seed"], spec["p"], sidx, width=1, n_samp=8)
    fin = spec["final"]
    nets = nets_for(fin["model_paths"], fin["cfg"])
    torch.set_num_threads(1)
    t0 = time.perf_counter()                                # student decision time: belief + features + both budgets
    M = learned_marginals(net, mem, N); feat = features(mem, N, net, ag, estimate_slip(mem, N), M)
    stud = {B: decode(nets, feat, B, fin["kappa"], fin["mode"], pointwise=fin.get("pointwise", False)) for B in (8, 16)}
    ssec = time.perf_counter() - t0
    rows = []
    meta = {k: spec[k] for k in ("board", "setting", "p", "seed", "dpt_seed")}
    for B in (8, 16):
        for m in ("best fixed rule", "point IMAGINE", "Bayesian IMAGINE"):
            rows.append({"method": m, "B": B, "J": comp[(B, m)][0], "size": comp[(B, m)][1]})
        for m, S in (("teacher T-L-fact", res[B]), ("T-L-fact-lite", lite[B]), ("student DLMM", stud[B])):
            rows.append({"method": m, "B": B, "J": ev.value(S), "size": len(S), "jaccard_teacher": len(set(S) & set(res[B])) / max(1, len(set(S) | set(res[B])))})
        Jg, Sg, _ = greedy_oracle(ev, list(range(len(mem["s"]))), B)
        rows.append({"method": "privileged greedy oracle", "B": B, "J": Jg, "size": len(Sg)})
    return spec, {"rows": [{**meta, **r, "sec_teacher": tsec, "sec_lite": lsec, "sec_student": ssec} for r in rows]}


# ------------------------------------------------------------------------------------------------ phases
class Stage3:
    def __init__(self, mode, workers, log):
        self.mode, self.m, self.workers, self.log = mode, MODES[mode], workers, log
        root = _common.ROOT
        self.root = root
        self.out = root / "results" / ("c_dlmm_stage3" if mode == "full" else f"c_dlmm_stage3_{mode}")
        self.out.mkdir(parents=True, exist_ok=True)
        from boardmem import c5confirm as A
        assert A.sha256(root / NET) == NET_SHA, "frozen belief network changed"
        self.cfgy = yaml.safe_load(open(root / "configs" / "c5_confirm.yaml"))
        self.fp = A.frozen_params(self.cfgy, root)
        self.check_seeds()

    def check_seeds(self):
        m = self.m
        used = self.cfgy["used_seed_ranges"] + [[2_000_000, 2_001_199], [2_900_000, 2_900_199], [3_000_000, 3_000_059], [4_000_000, 4_019_999],
                                                [4_100_000, 4_100_099], [4_200_000, 4_200_099], [4_300_000, 4_300_059], [4_400_000, 4_400_099],
                                                [9_100_000, 9_100_001], [9_200_000, 9_200_001], [9_300_000, 9_300_001], [9_400_000, 9_420_001]]
        used = used + [[a + 50_000, b + 50_000] for a, b in used if a >= 2_000_000]
        mine = [(m["train_off"], m["train_off"] + m["n_train"] - 1), (m["val_off"], m["val_off"] + m["n_val"] - 1)]
        if m["test_off"]:
            mine.append((m["test_off"], m["test_off"] + m["n_test"] - 1))
        mine += [(a + 50_000, b + 50_000) for a, b in mine]
        for a, b in mine:
            for c, d in used:
                assert b < c or d < a, f"seed overlap {a}-{b} vs {c}-{d}"
        for i, (a, b) in enumerate(mine):
            for j, (c, d) in enumerate(mine):
                if i < j:
                    assert b < c or d < a, "train/val/test overlap"

    # ---- specs
    def train_specs(self):
        m = self.m
        return [{"seed": m["train_off"] + b, "board": b, "setting": CELLS[b % 15][0], "p": CELLS[b % 15][1]} for b in range(m["n_train"])]

    def val_specs(self):
        m = self.m
        return [{"seed": m["val_off"] + b, "board": b, "setting": st, "p": p, "fp": self.fp} for b in range(m["n_val"]) for st, p in CELLS]

    @staticmethod
    def nm(s):
        return f"{s['setting']}_{s['p']}_{s['board']}" + (f"_d{s['dpt_seed']}" if "dpt_seed" in s else "") + ".pkl"

    def done(self, tag):
        return (self.out / f"DONE_{tag}").exists()

    def mark(self, tag, info=None):
        (self.out / f"DONE_{tag}").write_text(json.dumps(info or {}, default=str))

    # ---- T1
    def teacher(self):
        recs = pool_run(job_teacher, self.train_specs(), self.out / "train_traces", self.nm, self.workers, self.log)
        self.log(f"[teacher] {len(recs)} instances; mean teacher seconds {np.mean([r['secs'] for r in recs]):.1f}; "
                 f"mean traced sets {np.mean([len(r['J']) for r in recs]):.0f}")
        self.mark("teacher")

    def load_recs(self, rounds=0):
        specs = self.train_specs()
        recs = [pd.read_pickle(self.out / "train_traces" / self.nm(s)) for s in specs]
        if rounds:
            from boardmem.dlmm import add_dagger_states
            for r in range(1, rounds + 1):
                d = self.out / f"dagger{r}"
                for i, s in enumerate(specs):
                    if (d / self.nm(s)).exists():
                        x = pd.read_pickle(d / self.nm(s)); recs[i] = add_dagger_states(recs[i], x["table"], x["groups"])
        n_hold = max(2, len(recs) // 10)
        return recs[:-n_hold], recs[-n_hold:]

    def train_cfgs(self, cfgs, rounds=0, suffix=""):
        import torch
        from boardmem.dlmm import train_dlmm
        torch.set_num_threads(self.workers)
        md = self.out / "models"; md.mkdir(exist_ok=True)
        tr, ho = None, None
        for cfg in cfgs:
            for seed in self.m["seeds"]:
                p = md / f"{cfg['name']}{suffix}_s{seed}.pt"
                if p.exists():
                    continue
                if tr is None:
                    tr, ho = self.load_recs(rounds)
                t0 = time.time()
                sd, hist, step = train_dlmm(cfg, tr, ho, seed, steps=self.m["steps"], log=self.log)
                torch.save(sd, p)
                (md / f"{p.stem}.json").write_text(json.dumps({"cfg": cfg, "best_step": step, "hist": hist, "minutes": round((time.time() - t0) / 60, 2)}))

    def paths(self, name, suffix=""):
        return [str(self.out / "models" / f"{name}{suffix}_s{s}.pt") for s in self.m["seeds"]]

    def train0(self):
        self.train_cfgs(MAIN + (ABL if self.m["ablations"] else []))
        self.mark("train0")

    def variants0(self):
        v = []
        for cfg in MAIN:
            for mode in DECODES:
                for k in KAPPAS:
                    v.append((f"{cfg['name']}|{mode}|k{k:g}", cfg, self.paths(cfg["name"]), mode, k, False))
        if self.m["ablations"]:
            for cfg in ABL:
                v.append((f"{cfg['name']}|truncate|k0", cfg, self.paths(cfg["name"]), "truncate", 0.0, bool(cfg.get("pointwise"))))

        return v

    def val(self, tag, variants, base_dir=None):
        specs = []
        for s in self.val_specs():
            sp = {**s, "variants": variants}
            if base_dir is not None:
                sp["base"] = pd.read_pickle(base_dir / self.nm(s))["base"]; sp["include_base"] = False
            specs.append(sp)
        res = pool_run(job_val, specs, self.out / f"val_{tag}", self.nm, self.workers, self.log)
        rows = pd.DataFrame([r for x in res for r in x["rows"]])
        rows.to_csv(self.out / f"val_{tag}_rows.csv.gz", index=False)
        self.mark(f"val_{tag}")
        return rows

    def val_rows(self):
        fs = sorted(self.out.glob("val_*_rows.csv.gz"))
        return pd.concat([pd.read_csv(f) for f in fs]) if fs else None

    @staticmethod
    def board_means(rows):
        W = rows.groupby(["board", "method"]).J.mean().unstack()
        return W

    def select0(self):
        R = self.val_rows(); W = self.board_means(R)
        fr = R.assign(f=R.J <= FAIL).groupby("method").f.mean(); sz = R.groupby("method")["size"].mean()
        cand = [c for c in W.columns if any(c.startswith(x["name"] + "|") for x in MAIN)]
        key = lambda c: (-W[c].mean(), fr[c], sz[c])
        best = sorted(cand, key=key)[0]
        name, mode, k = best.split("|")
        sel = {"config": name, "mode": mode, "kappa": float(k[1:]), "val_mean_J": float(W[best].mean()),
               "ranking": [(c, float(W[c].mean())) for c in sorted(cand, key=key)]}
        (self.out / "selection0.json").write_text(json.dumps(sel, indent=1))
        self.log(f"[select0] {best}: val mean J {W[best].mean():.3f}")
        self.mark("select0", sel)
        return sel

    def sel_cfg(self):
        sel = json.loads((self.out / "selection0.json").read_text())
        cfg = next(c for c in MAIN if c["name"] == sel["config"])
        return sel, cfg

    def dagger(self, r):
        sel, cfg = self.sel_cfg()
        prev = "" if r == 1 else f"_r{r - 1}"
        specs = self.train_specs()[: self.m["dagger_n"]]
        js = [{**s, "rec_path": str(self.out / "train_traces" / self.nm(s)), "model_paths": self.paths(cfg["name"], prev),
               "cfg": cfg, "kappa": sel["kappa"]} for s in specs]
        pool_run(job_dagger, js, self.out / f"dagger{r}", self.nm, self.workers, self.log)
        self.train_cfgs([cfg], rounds=r, suffix=f"_r{r}")
        v = [(f"{cfg['name']}_r{r}|{sel['mode']}|k{sel['kappa']:g}", cfg, self.paths(cfg["name"], f"_r{r}"), sel["mode"], sel["kappa"], False)]
        self.val(f"r{r}", v, base_dir=self.out / "val_r0")
        self.mark(f"dagger{r}")

    def select(self):
        sel, cfg = self.sel_cfg()
        R = self.val_rows(); W = self.board_means(R)
        fr = R.assign(f=R.J <= FAIL).groupby("method").f.mean()
        opts = {0: f"{cfg['name']}|{sel['mode']}|k{sel['kappa']:g}"}
        for r in range(1, self.m["dagger_rounds"] + 1):
            opts[r] = f"{cfg['name']}_r{r}|{sel['mode']}|k{sel['kappa']:g}"
        rounds = sorted(opts, key=lambda r: (-W[opts[r]].mean(), fr[opts[r]], r))[0]
        col = opts[rounds]
        d_point = float((W[col] - W["point IMAGINE"]).mean())
        retained = d_point / float((W["teacher T-L-fact"] - W["point IMAGINE"]).mean())
        gate = bool(d_point > 0 and retained >= 0.5)
        suffix = "" if rounds == 0 else f"_r{rounds}"
        from boardmem import c5confirm as A
        final = {"config": cfg["name"], "cfg": cfg, "rounds": rounds, "mode": sel["mode"], "kappa": sel["kappa"],
                 "model_paths": self.paths(cfg["name"], suffix), "model_sha256": [A.sha256(Path(p)) for p in self.paths(cfg["name"], suffix)],
                 "val": {"student": float(W[col].mean()), "teacher": float(W["teacher T-L-fact"].mean()), "point": float(W["point IMAGINE"].mean()),
                         "student_minus_point": d_point, "retained_gain": retained, "rounds_J": {r: float(W[c].mean()) for r, c in opts.items()}},
                 "GATE_PASSED": gate}
        (self.out / "final_selection.json").write_text(json.dumps(final, indent=1))
        self.log(f"[select] rounds={rounds}; val student {W[col].mean():.3f} teacher {W['teacher T-L-fact'].mean():.3f} "
                 f"point {W['point IMAGINE'].mean():.3f}; retained {retained:.2f}; GATE {'PASSED' if gate else 'FAILED'}")
        self.mark("select", final)
        return final

    def test(self):
        final = json.loads((self.out / "final_selection.json").read_text())
        if not final["GATE_PASSED"] and self.mode != "quick":
            self.log("[test] validation gate FAILED - test boards are not evaluated (pre-registered)."); return
        from boardmem import c5confirm as A
        assert [A.sha256(Path(p)) for p in final["model_paths"]] == final["model_sha256"], "final models changed"
        m = self.m
        specs = [{"seed": m["test_off"] + b, "board": b, "setting": st, "p": p, "dpt_seed": d, "fp": self.fp, "final": final}
                 for d in m["dpt_test"] for b in range(m["n_test"]) for st, p in CELLS]
        res = pool_run(job_test, specs, self.out / "test", self.nm, self.workers, self.log)
        pd.DataFrame([r for x in res for r in x["rows"]]).to_csv(self.out / "test_rows.csv.gz", index=False)
        self.mark("test")

    def analyse(self):
        from boardmem import c5confirm as A
        f = self.out / "test_rows.csv.gz"
        final = json.loads((self.out / "final_selection.json").read_text())
        rep = {"label": "Experiment C Stage 3 - direct learned memory manager (pre-registered: C_DLMM_STAGE3.md)", "mode": self.mode,
               "selection": json.loads((self.out / "selection0.json").read_text()), "final": final}
        V = self.val_rows()
        if V is not None:
            Wv = self.board_means(V); frv = V.assign(f=V.J <= FAIL).groupby("method").f.mean()
            rep["validation_summary"] = {c: {"J_mean": float(Wv[c].mean()), "fail": float(frv[c])} for c in Wv.columns}
        if not f.exists():
            rep["VERDICT"] = "NOT RUN (validation gate failed)" if not final["GATE_PASSED"] else "INCOMPLETE"
            (self.out / "report.json").write_text(json.dumps(rep, indent=1, default=float)); self.log(json.dumps(rep["final"], indent=1, default=float)); return rep
        R = pd.read_csv(f); R["fail"] = (R.J <= FAIL).astype(float)
        def c(T, a, b, col="J"):
            w = T.groupby(["board", "method"])[col].mean().unstack(); m_, lo, hi, p = A.boot((w[a] - w[b]).dropna().to_numpy())
            return {"d": m_, "ci95": [lo, hi], "p_two": p}
        S, T_, P_ = "student DLMM", "teacher T-L-fact", "point IMAGINE"
        out = {}
        for d in sorted(R.dpt_seed.unique()):
            Rd = R[R.dpt_seed == d]
            inst = Rd.drop_duplicates(["board", "setting", "p"])
            speed = float(inst.sec_teacher.median() / inst.sec_student.median())
            p1, p2, p3 = c(Rd, S, P_), c(Rd, S, T_), c(Rd, S, T_, "fail")
            out[int(d)] = {"P1 student - point IMAGINE": p1, "P2 student - teacher": p2, "P3 failure student - teacher": p3,
                           "P4 speed-up (median teacher s / median student s)": speed,
                           "median seconds": {"teacher": float(inst.sec_teacher.median()), "student": float(inst.sec_student.median()), "lite": float(inst.sec_lite.median())},
                           "P1_ok": p1["ci95"][0] > 0, "P2_ok": p2["ci95"][0] > -1.0, "P3_ok": p3["ci95"][1] <= 0.01, "P4_ok": speed >= 50}
        prim = out.get(0)
        if prim is not None:
            prim["CONFIRMED"] = bool(prim["P1_ok"] and prim["P2_ok"] and prim["P3_ok"] and prim["P4_ok"])
            R0 = R[R.dpt_seed == 0]
            fam = {"student - best fixed rule": c(R0, S, "best fixed rule"), "student - Bayesian IMAGINE": c(R0, S, "Bayesian IMAGINE"),
                   "student - T-L-fact-lite": c(R0, S, "T-L-fact-lite")}
            adj = A.holm({k: v["p_two"] for k, v in fam.items()})
            for k in fam:
                fam[k]["p_holm"] = adj[k]
            rep["secondary_family_seed0"] = fam
            W0 = R0.groupby(["board", "method"]).J.mean().unstack()
            g = (W0[S] - W0[P_]) ; t = (W0[T_] - W0[P_])
            mg, lo, hi, _ = A.boot(g.to_numpy())
            rep["descriptive"] = {"retained_gain_seed0": float(g.mean() / t.mean()), "share_boards_student_ge_teacher": float(((W0[S] - W0[T_]) >= 0).mean()),
                                  "jaccard_with_teacher": float(R0[R0.method == S].jaccard_teacher.mean()),
                                  "by_group": {grp: c(R0[R0.setting.isin(SHORT) == (grp == "short")], S, T_) for grp in ("original", "short")},
                                  "by_B": {int(B): c(R0[R0.B == B], S, T_) for B in (8, 16)}}
        rep["per_dpt_seed"] = out
        rep["VERDICT"] = ("CONFIRMED" if prim and prim["CONFIRMED"] else "NOT CONFIRMED") if prim else "INCOMPLETE"
        agg = dict(J_mean=("J", "mean"), J_median=("J", "median"), fail_rate=("fail", "mean"), size=("size", "mean"))
        R.groupby(["dpt_seed", "method"]).agg(**agg).round(3).reset_index().to_csv(self.out / "summary.csv", index=False)
        R.assign(group=np.where(R.setting.isin(SHORT), "short", "original")).groupby(["dpt_seed", "group", "B", "method"]).agg(**agg).round(3).reset_index().to_csv(self.out / "summary_by_group_B.csv", index=False)
        (self.out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
        self.log(json.dumps({"VERDICT": rep["VERDICT"], "seed0": out.get(0)}, indent=1, default=float))
        return rep

    def run(self, phase):
        steps = [("teacher", self.teacher), ("train0", self.train0), ("val_r0", lambda: self.val("r0", self.variants0())), ("select0", self.select0)]
        steps += [(f"dagger{r}", (lambda r=r: self.dagger(r))) for r in range(1, self.m["dagger_rounds"] + 1)]
        steps += [("select", self.select), ("test", self.test), ("analyse", self.analyse)]
        for tag, fn in steps:
            if phase not in ("all", tag):
                continue
            if tag != "analyse" and self.done(tag) and phase == "all":
                continue
            if tag == "test" and self.m["n_test"] == 0:
                continue
            t0 = time.time(); self.log(f"===== phase {tag} ====="); fn(); self.log(f"===== phase {tag} done ({(time.time() - t0) / 60:.1f} min) =====")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=sorted(MODES))
    ap.add_argument("--phase", default="all")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    st = Stage3(a.mode, a.workers, lambda s: print(s, flush=True))
    with open(st.out / "log.txt", "a") as lf:
        st.log = lambda s: (print(s, flush=True), lf.write(s + "\n"), lf.flush())
        st.run(a.phase)


if __name__ == "__main__":
    main()
