"""Diagnostic only (development boards 5,302,000-5,302,039; never validation/test): why does the student pick catastrophic sets?"""
import sys, json, time, multiprocessing as mp
sys.path.insert(0, "/home/user/boardmem/scripts")
import _common, numpy as np, pandas as pd
import c_dlmm_stage3 as S3
from pathlib import Path
MOD = [f"/home/user/boardmem/results/c_dlmm_stage3_kaggle/models/transformer_tau1_r2_s{s}.pt" for s in range(3)]
CFG = {"name": "transformer_tau1", "encoder": "transformer", "tau": 1.0}

def job(spec):
    import torch
    from boardmem.dlmm import decode, features, to_batch, mask_of
    from boardmem.itmm_teacher import ImaginedEvaluator
    from boardmem.teacher_trace import stage2_teacher_inputs, traced_beam
    from boardmem.oracle import SubsetEvaluator
    net, ag, cfgy = S3.ctx(0)
    mem, cur, nj, sidx = S3.instance(spec["seed"], spec["setting"], spec["p"])
    M, p_hat, K = stage2_teacher_inputs(net, ag, mem, 30, spec["seed"], spec["p"], sidx)
    iev = ImaginedEvaluator(ag, mem, K, 120)
    res, table, groups = traced_beam(iev, list(range(32)), (8, 16), 4)
    feat = features(mem, 30, net, ag, p_hat, M)
    nets = S3.nets_for(MOD, CFG)
    ev = SubsetEvaluator(ag, mem, cur.P, 120)
    out = []
    for B in (8, 16):
        Ss = decode(nets, feat, B, 20.0, "stop"); St = res[B]
        b = to_batch([feat])
        with torch.no_grad():
            Vs, Rs = [], []
            for nt in nets:
                h, _ = nt.encode(b); v, r = nt.set_head(h, b, torch.as_tensor(mask_of([Ss, St]))[None]); Vs.append(v[0].numpy() * 10); Rs.append(torch.sigmoid(r[0]).numpy())
        Vs, Rs = np.mean(Vs, 0), np.mean(Rs, 0)
        si, ti = iev.samples([Ss, St])
        ranks = np.array([v[0] for v in table.values()])
        out.append({**{k: spec[k] for k in ("board", "setting", "p")}, "B": B,
                    "J_s": ev.value(Ss), "J_t": ev.value(St), "size_s": len(Ss), "size_t": len(St),
                    "imag_s": float(si.mean()), "imagfail_s": float((si <= -60).mean()), "imag_t": float(ti.mean()), "imagfail_t": float((ti <= -60).mean()),
                    "predV_s": float(Vs[0]), "predV_t": float(Vs[1]), "predR_s": float(Rs[0]), "predR_t": float(Rs[1]),
                    "in_trace": Ss in table, "imag_pct_rank_s": float((ranks <= si.mean()).mean()),
                    "jacc": len(set(Ss) & set(St)) / max(1, len(set(Ss) | set(St)))})
    return spec, out

if __name__ == "__main__":
    st = S3.Stage3("quick", 1, print)
    specs = [{"seed": 5_302_000 + b, "board": b, "setting": s, "p": p} for b in range(40) for s, p in S3.CELLS]
    out = Path("/tmp/claude-0/-home-user/aa285604-9f95-56f7-860d-d4ab31441a06/scratchpad/diag/shards")
    res = S3.pool_run(job, specs, out, S3.Stage3.nm, 4, print)
    pd.DataFrame([r for x in res for r in x]).to_csv(out.parent / "diag.csv", index=False); print("done")
