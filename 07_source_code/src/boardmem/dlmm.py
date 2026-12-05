"""Experiment C Stage 3: Direct Learned Memory Manager (DLMM). Design: C_DLMM_STAGE3_DESIGN.md.

* `features`  - observable inputs: memory tokens, belief-derived memory features, square tokens (belief, visitation of
                the frozen DPT on the belief-MAP board), memory-square links, square successor graph.
* `DLMMNet`   - encoder (graph-biased transformer or message-passing GNN) + set head: value V(S) (imagined mean return
                /10), risk rho(S) (imagined failure fraction), per-memory inclusion logits (auxiliary / pointwise ablation).
* `decode`    - greedy pointer over expansions S + {c} scored by V - kappa*rho; 'truncate' keeps the best prefix
                (decode-then-truncate), 'stop' stops when no expansion improves the score. No DPT call, no search.
* `losses`    - listwise return-aware distillation over teacher expansion groups + value + risk + set distillation.
"""
from __future__ import annotations

import numpy as np

N_MEM = 32
FAIL = -60.0
VAL_SCALE = 10.0


# ------------------------------------------------------------------------------------------------ features
def features(mem: dict, n: int, net, agent, p_hat: float, M: np.ndarray | None = None) -> dict:
    """All student inputs for one decision. Uses only the public history, the frozen belief network, the frozen DPT
    and the history-estimated slip (enforced: belief functions reject non-public memory fields)."""
    from .belief import _arrays, learned_marginals, memory_tokens
    from .env import DELTAS, kernel_from_successors, slip_weights, successor_table_from_jumps
    s, a, s2, t = _arrays(mem)
    m = len(s)
    if M is None:
        M = learned_marginals(net, mem, n)
    nsq = n - 2
    Q = M[2:n, 2:n]                                              # (28, 28) row x: P(dest = y)
    ent = -(Q * np.log(np.maximum(Q, 1e-12))).sum(1)
    pjump = 1.0 - np.diag(Q)
    b_map = np.arange(n + 1); b_map[2:n] = 2 + Q.argmax(1)
    F = successor_table_from_jumps(n, {x: int(b_map[x]) for x in range(2, n) if b_map[x] != x})
    P = kernel_from_successors(F, p_hat)
    pi = agent.policies(mem, [list(range(m))])[0]
    Ppi = np.zeros((n + 1, n + 1)); idx = np.arange(1, n); Ppi[idx] = P[idx, pi[idx], :]; Ppi[n, n] = 1.0
    d = np.zeros(n + 1); d[1] = 1.0; visits = np.zeros(n + 1)
    for _ in range(4 * n):
        visits += d; d = d @ Ppi
    vis = np.log1p(visits)                                       # expected visits of the DPT on the MAP board
    # memory: belief likelihood that its observed outcome is still current, slip-weighted
    W = slip_weights(p_hat)
    pc = np.zeros(m)
    for k, dl in enumerate(DELTAS):
        xk = s + a + dl
        w = W[a - 1, k]
        inner = (xk >= 2) & (xk <= n - 1) & (s2 >= 2) & (s2 <= n - 1)
        hit = np.where(xk > n, (s2 == s).astype(float), np.where(xk == n, (s2 == n).astype(float), 0.0))
        hit[inner] = Q[xk[inner] - 2, s2[inner] - 2]
        pc += w * hit
    x = s + a
    xin = (x >= 2) & (x <= n - 1)
    ent_x = np.where(xin, ent[np.clip(x - 2, 0, nsq - 1)], 0.0)
    pj_x = np.where(xin, pjump[np.clip(x - 2, 0, nsq - 1)], 0.0)
    mem_extra = np.stack([pc, np.log(pc + 1e-4), ent_x, pj_x, vis[s], vis[np.clip(x, 0, n)]], 1).astype(np.float32)
    links = np.full((m, 3), -1, np.int64)                        # linked squares (s, x, s') as 0..27 or -1
    for j, v in enumerate((s, x, s2)):
        ok = (v >= 2) & (v <= n - 1); links[ok, j] = v[ok] - 2
    L = np.zeros((m, nsq), np.float32)
    for j in range(3):
        ok = links[:, j] >= 0; L[np.arange(m)[ok], links[ok, j]] = 1.0
    nmem_sq = L.sum(0)
    sq = np.concatenate([Q, np.stack([ent, pjump, vis[2:n], np.log1p(nmem_sq), (b_map[2:n] - np.arange(2, n)) / n], 1)], 1).astype(np.float32)
    A = np.zeros((nsq, nsq), np.float32)                         # successor graph of the MAP board (interior squares)
    for xx in range(2, n):
        for aa in range(1, 7):
            y = F[xx, aa]
            if 2 <= y <= n - 1 and y != xx:
                A[xx - 2, y - 2] = 1.0
    return {"mem_tok": memory_tokens(mem, n), "mem_extra": mem_extra, "sq": sq, "links": links, "L": L, "A": A,
            "visit": vis[2:n].astype(np.float32), "pjump": pjump.astype(np.float32)}


def mask_of(sets, m: int = N_MEM) -> np.ndarray:
    out = np.zeros((len(sets), m), np.float32)
    for i, S in enumerate(sets):
        out[i, list(S)] = 1.0
    return out


# ------------------------------------------------------------------------------------------------ model
def build_dlmm(cfg: dict):
    import torch
    import torch.nn as nn

    d, heads = cfg.get("d", 64), 4
    n = cfg.get("n", 30); nsq = n - 2
    f_mem = (n + 1) + 6 + (n + 1) + (n + 2) + 5 + 6
    f_sq = nsq + 5
    enc = cfg.get("encoder", "transformer")            # transformer | gnn
    use_belief, use_visit, graph_bias = cfg.get("use_belief", True), cfg.get("use_visit", True), cfg.get("graph_bias", True)

    def mlp(i, o, h=None):
        h = h or d
        return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))

    class DLMMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.mem_in = nn.Linear(f_mem, d)
            self.sq_in = nn.Linear(f_sq, d)
            self.sq_id = nn.Parameter(torch.randn(nsq, d) * 0.1)
            if enc == "transformer":
                self.self_mem = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, batch_first=True), 2)
                self.x_mg = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(2)])
                self.x_gm = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(2)])
                self.ff_m = nn.ModuleList([mlp(d, d, 2 * d) for _ in range(2)])
                self.ff_g = nn.ModuleList([mlp(d, d, 2 * d) for _ in range(2)])
                self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(8)])
                self.link_bias = nn.Parameter(torch.tensor([2.0, 2.0, 2.0]))
            else:
                self.g_upd = nn.ModuleList([mlp(4 * d, d) for _ in range(3)])
                self.m_upd = nn.ModuleList([mlp(2 * d, d) for _ in range(3)])
                self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(6)])
            self.phi = mlp(d, d)
            self.trunk = mlp(2 * d + 3, d)
            self.v_out = nn.Linear(d, 1)
            self.r_out = nn.Linear(d, 1)
            self.incl = mlp(d + 2, 1)

        def _inputs(self, b):
            mx = b["mem_extra"]
            if not use_belief:
                mx = mx * 0.0
            elif not use_visit:
                mx = torch.cat([mx[..., :4], mx[..., 4:] * 0.0], -1)
            sq = b["sq"]
            if not use_belief:
                sq = sq * 0.0
            elif not use_visit:
                sq = torch.cat([sq[..., :nsq + 2], sq[..., nsq + 2:nsq + 3] * 0.0, sq[..., nsq + 3:]], -1)
            return torch.cat([b["mem_tok"], mx], -1), sq

        def encode(self, b):
            mi, si = self._inputs(b)
            h = self.mem_in(mi); g = self.sq_in(si) + self.sq_id[None]
            L = b["L"]                                                   # (Bt, 32, 28)
            if enc == "transformer":
                h = self.self_mem(h)
                if graph_bias:
                    bias = sum(self.link_bias[j] * b["Lj"][:, j] for j in range(3))   # (Bt, 32, 28)
                else:
                    bias = torch.zeros_like(L)
                bm = bias.repeat_interleave(heads, 0); bg = bias.transpose(1, 2).repeat_interleave(heads, 0)
                for i in range(2):
                    h = self.ln[4 * i](h + self.x_mg[i](h, g, g, attn_mask=bm, need_weights=False)[0]); h = self.ln[4 * i + 1](h + self.ff_m[i](h))
                    g = self.ln[4 * i + 2](g + self.x_gm[i](g, h, h, attn_mask=bg, need_weights=False)[0]); g = self.ln[4 * i + 3](g + self.ff_g[i](g))
            else:
                Ln = L / L.sum(1, keepdim=True).clamp(min=1)           # memory -> square mean
                Lm = L / L.sum(2, keepdim=True).clamp(min=1)           # square -> memory mean
                Af = b["A"]; Ab = Af.transpose(1, 2)
                Afn = Af / Af.sum(2, keepdim=True).clamp(min=1); Abn = Ab / Ab.sum(2, keepdim=True).clamp(min=1)
                for i in range(3):
                    msg = Ln.transpose(1, 2) @ h
                    g = self.ln[2 * i](g + self.g_upd[i](torch.cat([g, msg, Afn @ g, Abn @ g], -1)))
                    h = self.ln[2 * i + 1](h + self.m_upd[i](torch.cat([h, Lm @ g], -1)))
            return h, g

        def set_head(self, h, b, masks):
            """masks: (Bt, K, 32) -> V (Bt, K) in imagined-return/10 units, risk logit (Bt, K)."""
            ph = self.phi(h)                                            # (Bt, 32, d)
            cnt = masks.sum(-1, keepdim=True)
            mean = (masks @ ph) / cnt.clamp(min=1)
            mx = (ph[:, None] + (masks[..., None] - 1.0) * 1e4).amax(2)
            mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
            cov = ((masks @ b["L"]) > 0).float()                        # (Bt, K, 28) covered squares
            cv = (cov * b["visit"][:, None]).sum(-1, keepdim=True) / 10.0
            cj = (cov * (b["visit"] * b["pjump"])[:, None]).sum(-1, keepdim=True)
            if not use_visit:
                cv = cv * 0.0; cj = (cov * b["pjump"][:, None]).sum(-1, keepdim=True)
            if not use_belief:
                cv, cj = cv * 0.0, cj * 0.0
            z = self.trunk(torch.cat([mean, mx, cnt / 16.0, cv, cj], -1))
            return self.v_out(z)[..., 0], self.r_out(z)[..., 0]

        def inclusion(self, h, B):
            Bf = torch.full(h.shape[:2] + (2,), 0.0); Bf[..., 0] = B / 16.0; Bf[..., 1] = float(B == 16)
            return self.incl(torch.cat([h, Bf], -1))[..., 0]

    return DLMMNet()


def to_batch(feats: list[dict]):
    import torch
    b = {k: torch.as_tensor(np.stack([f[k] for f in feats])) for k in ("mem_tok", "mem_extra", "sq", "L", "A", "visit", "pjump")}
    links = np.stack([f["links"] for f in feats])                      # (Bt, 32, 3)
    Lj = np.zeros((len(feats), 3, N_MEM, feats[0]["sq"].shape[0]), np.float32)
    for j in range(3):
        bi, mi = np.nonzero(links[:, :, j] >= 0)
        Lj[bi, j, mi, links[bi, mi, j]] = 1.0
    b["Lj"] = torch.as_tensor(Lj)
    return b


# ------------------------------------------------------------------------------------------------ decoding
def decode(nets, feat: dict, B: int, kappa: float = 0.0, mode: str = "truncate", pointwise: bool = False):
    """Greedy direct selection with an ensemble (V and risk averaged). Returns the chosen set (sorted tuple)."""
    import torch
    b = to_batch([feat])
    with torch.no_grad():
        enc = [nt.encode(b) for nt in nets]
        if pointwise:
            lg = torch.stack([nt.inclusion(h, B) for nt, (h, _) in zip(nets, enc)]).mean(0)[0].numpy()
            order = np.argsort(-lg)
            k = int(min(B, max(1, (lg > 0).sum())))
            return tuple(sorted(int(i) for i in order[:k]))
        S: list[int] = []
        prefix_scores, prefixes = [], []
        cur_score = -np.inf
        for _ in range(B):
            cand = [c for c in range(N_MEM) if c not in S]
            masks = torch.as_tensor(mask_of([S + [c] for c in cand]))[None]
            outs = [nt.set_head(h, b, masks) for nt, (h, _) in zip(nets, enc)]
            V = torch.stack([o[0] for o in outs]).mean(0)[0].numpy()
            R = torch.stack([torch.sigmoid(o[1]) for o in outs]).mean(0)[0].numpy()
            sc = VAL_SCALE * V - kappa * R
            j = int(np.argmax(sc))
            if mode == "stop" and S and sc[j] <= cur_score:
                break
            S.append(cand[j]); cur_score = float(sc[j])
            prefixes.append(tuple(sorted(S))); prefix_scores.append(cur_score)
        if mode == "stop":
            return tuple(sorted(S))
        return prefixes[int(np.argmax(prefix_scores))]


def rollout_states(nets, feat: dict, Bmax: int = 16, kappa: float = 0.0) -> list[tuple]:
    """The student's own greedy states S_0 = () ... S_{Bmax-1} (for DAgger labelling)."""
    import torch
    b = to_batch([feat]); S: list[int] = []; states = [()]
    with torch.no_grad():
        enc = [nt.encode(b) for nt in nets]
        for _ in range(Bmax - 1):
            cand = [c for c in range(N_MEM) if c not in S]
            masks = torch.as_tensor(mask_of([S + [c] for c in cand]))[None]
            outs = [nt.set_head(h, b, masks) for nt, (h, _) in zip(nets, enc)]
            sc = VAL_SCALE * torch.stack([o[0] for o in outs]).mean(0)[0].numpy() - kappa * torch.stack([torch.sigmoid(o[1]) for o in outs]).mean(0)[0].numpy()
            S.append(cand[int(np.argmax(sc))]); states.append(tuple(sorted(S)))
    return states


# ------------------------------------------------------------------------------------------------ training data
def instance_from_trace(feat, table, groups, teacher_sets) -> dict:
    """Compact training record: sets as (K, 32) masks + imagined mean / failure fraction; listwise groups as index lists."""
    keys = list(table)
    pos = {k: i for i, k in enumerate(keys)}
    vals = np.array([table[k][0] for k in keys], np.float32)
    fails = np.array([table[k][1] for k in keys], np.float32)
    masks = mask_of(keys).astype(bool)
    grp = [np.array([pos[c] for c in ch], np.int64) for _, ch in groups if len(ch) > 1]
    incl = {B: mask_of([teacher_sets[B]])[0] for B in teacher_sets}
    return {"feat": feat, "masks": masks, "J": vals, "fail": fails, "groups": grp, "incl": incl}


def add_dagger_states(rec: dict, new_table: dict, new_groups: list) -> dict:
    keys = [tuple(sorted(np.nonzero(r)[0].tolist())) for r in rec["masks"]]
    pos = {k: i for i, k in enumerate(keys)}
    J, Fl, Mk = list(rec["J"]), list(rec["fail"]), list(rec["masks"])
    for k, (v, f) in new_table.items():
        if k not in pos:
            pos[k] = len(keys); keys.append(k); J.append(v); Fl.append(f); Mk.append(mask_of([k])[0].astype(bool))
    grp = list(rec["groups"]) + [np.array([pos[c] for c in ch], np.int64) for _, ch in new_groups if len(ch) > 1]
    return {**rec, "masks": np.array(Mk), "J": np.array(J, np.float32), "fail": np.array(Fl, np.float32), "groups": grp}


def train_dlmm(cfg: dict, recs: list[dict], heldout: list[dict], seed: int, steps: int = 6000, bt: int = 16,
               n_sets: int = 64, n_groups: int = 2, log=print):
    """Returns (state_dict of the best checkpoint by held-out loss, history). Losses: listwise KD (tau in moves) +
    0.5 * (set distillation + value Huber + risk BCE); 'listwise': False / 'risk': False switch terms off (ablations)."""
    import torch
    import torch.nn.functional as Fn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = build_dlmm(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    tau = cfg.get("tau", 1.0)

    def batch_loss(rs, rg):
        b = to_batch([r["feat"] for r in rs])
        h, _ = net.encode(b)
        lr_ = ll = torch.tensor(0.0)
        # one set-head call per batch: n_sets random sets + n_groups listwise groups padded to 32 children
        M_all, y_all, f_all, gmask = [], [], [], []
        for r in rs:
            i = rg.choice(len(r["J"]), size=n_sets, replace=len(r["J"]) < n_sets)
            gi, gm = [], []
            for _ in range(n_groups):
                g = r["groups"][rg.integers(len(r["groups"]))]
                pad = np.concatenate([g, np.repeat(g[:1], N_MEM - len(g))])
                gi.append(pad); gm.append(np.arange(N_MEM) < len(g))
            sel = np.concatenate([i] + gi)
            M_all.append(r["masks"][sel]); y_all.append(r["J"][sel]); f_all.append(r["fail"][sel]); gmask.append(np.concatenate(gm))
        masks = torch.as_tensor(np.stack(M_all).astype(np.float32))
        V, R = net.set_head(h, b, masks)
        y = torch.as_tensor(np.stack(y_all)); f = torch.as_tensor(np.stack(f_all))
        lv = Fn.huber_loss(V[:, :n_sets], y[:, :n_sets] / VAL_SCALE)
        if cfg.get("risk", True):
            lr_ = Fn.binary_cross_entropy_with_logits(R[:, :n_sets], f[:, :n_sets])
        if cfg.get("listwise", True):
            Vg = (VAL_SCALE * V[:, n_sets:] / tau).reshape(len(rs), n_groups, N_MEM)
            yg = (y[:, n_sets:] / tau).reshape(len(rs), n_groups, N_MEM)
            ok = torch.as_tensor(np.stack(gmask)).reshape(len(rs), n_groups, N_MEM)
            neg = torch.tensor(-1e9)
            tgt = torch.softmax(torch.where(ok, yg, neg), -1)
            ll = -(tgt * torch.log_softmax(torch.where(ok, Vg, neg), -1)).sum(-1).mean()
        ls = torch.tensor(0.0)
        for B in (8, 16):
            lg = net.inclusion(h, B)
            tg = torch.as_tensor(np.stack([r["incl"][B] for r in rs]))
            ls = ls + Fn.binary_cross_entropy_with_logits(lg, tg) / 2
        if cfg.get("pointwise"):
            return ls
        return ll + 0.5 * (ls + lv + lr_) if cfg.get("listwise", True) else ls + lv + lr_

    best, hist = (np.inf, None, 0), []
    for step in range(1, steps + 1):
        net.train()
        rs = [recs[i] for i in rng.choice(len(recs), bt, replace=False)]
        loss = batch_loss(rs, rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if step % 1000 == 0 or step == steps:
            net.eval(); hr = np.random.default_rng(12345)
            with torch.no_grad():
                hl = float(np.mean([float(batch_loss(heldout[i:i + bt], hr)) for i in range(0, len(heldout), bt)]))
            hist.append({"step": step, "train_loss": float(loss.detach()), "heldout_loss": hl})
            log(f"[train {cfg.get('name')} s{seed}] step {step} train {float(loss.detach()):.4f} heldout {hl:.4f}")
            if hl < best[0]:
                best = (hl, {k: v.clone() for k, v in net.state_dict().items()}, step)
    return best[1], hist, best[2]


def load_nets(cfg: dict, state_dicts: list):
    nets = []
    for sd in state_dicts:
        nt = build_dlmm(cfg); nt.load_state_dict(sd); nt.eval(); nets.append(nt)
    return nets
