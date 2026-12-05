"""G3-BANDIT: learned belief over the CURRENT arm means — the Stage-0 recipe of BoardMem, unchanged except the input
tokens and the output (one predicted current mean per arm, trained with MSE to the true current means; the minimiser is
the posterior mean).

Recipe: transformer encoder over memory tokens (d = 64, 4 heads, 2 layers) + decoder with one learned query per arm
(2 layers) -> one value per arm; variants "pure" and "residual" (adds the change-robust Bayes posterior mean, tau = 16);
AdamW lr 1e-3, weight decay 1e-4, batch 256, 8,000 steps; 60,000 simulated training histories (5 settings);
checkpoint every 1,000 steps on 100 validation histories x 5 settings; variant + checkpoint chosen by validation MSE.
Memory token: one-hot arm, reward, age = (t_max - t) / H, recency rank within the arm / H.
"""
from __future__ import annotations

import numpy as np

from . import bandit_env as E
from .bandit_select import bayes_mean

FIN = E.NA + 3


def tokens(mem: dict) -> np.ndarray:
    a, r, t = mem["a"], mem["r"], mem["t"]
    m = len(a)
    F = np.zeros((m, FIN), np.float32)
    if m == 0:
        return F
    H = max(1, int(t.max()) + 1)
    F[np.arange(m), a] = 1
    F[:, E.NA] = r
    F[:, E.NA + 1] = (t.max() - t) / H
    rank = np.zeros(m)
    for arm in range(E.NA):
        idx = np.flatnonzero(a == arm)
        rank[idx[np.argsort(-t[idx], kind="stable")]] = np.arange(len(idx))
    F[:, E.NA + 2] = rank / H
    return F


def build_net(d: int = 64, heads: int = 4, layers: int = 2, residual: bool = False):
    import torch
    import torch.nn as nn

    class BBelief(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(FIN, d)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.0, batch_first=True), layers)
            self.q = nn.Parameter(torch.randn(E.NA, d) * 0.1)
            self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 2 * d, 0.0, batch_first=True), layers)
            self.out = nn.Linear(d, 1)
            self.residual = residual

        def forward(self, tok, prior=None):
            h = self.enc(self.inp(tok))
            z = self.dec(self.q[None].expand(tok.shape[0], -1, -1), h)
            y = self.out(z)[..., 0]                                     # (B, 5)
            return y + prior if self.residual else y

    return BBelief()


def make_examples(n: int, H: int, seed0: int) -> list[dict]:
    out = []
    for i in range(n):
        st = E.SETTINGS[i % len(E.SETTINGS)]
        mem, mu = E.build_instance(seed0 + i, st, H)
        out.append({"mem": E.public(mem), "mu": mu.astype(np.float32), "setting": st})
    return out


def batch(exs, residual: bool):
    import torch
    tok = torch.as_tensor(np.stack([tokens(e["mem"]) for e in exs]))
    y = torch.as_tensor(np.stack([e["mu"] for e in exs]))
    if residual:
        for e in exs:
            if "prior" not in e:
                e["prior"] = bayes_mean(e["mem"], 16.0).astype(np.float32)
        prior = torch.as_tensor(np.stack([e["prior"] for e in exs]))
    else:
        prior = None
    return tok, y, prior


def train(train_ex, val_ex, residual: bool, steps: int = 8000, bs: int = 256, seed: int = 0, log=print):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_net(residual=residual).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mv = lambda *xs: [x.to(dev) if x is not None else None for x in xs]
    vtok, vy, vprior = mv(*batch(val_ex, residual))
    best, hist = (np.inf, None, 0), []
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_ex), bs)
        tok, y, prior = mv(*batch([train_ex[i] for i in idx], residual))
        loss = ((net(tok, prior) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            net.eval()
            with torch.no_grad():
                vm = float(((net(vtok, vprior) - vy) ** 2).mean())
            net.train()
            hist.append({"residual": residual, "step": step, "train_mse": float(loss.detach()), "val_mse": vm})
            log(f"[belief] residual={residual} step {step} val MSE {vm:.5f}")
            if vm < best[0]:
                best = (vm, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, step)
    return best, hist


def learned_mean(net, mem: dict, residual: bool = False) -> np.ndarray:
    import torch
    dev = next(net.parameters()).device
    tok = torch.as_tensor(tokens(mem))[None].to(dev)
    prior = torch.as_tensor(bayes_mean(mem, 16.0)[None], dtype=torch.float32).to(dev) if residual else None
    with torch.no_grad():
        return net(tok, prior)[0].cpu().numpy().astype(float)
