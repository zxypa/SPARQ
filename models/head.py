from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LEVELS = (0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98)


class ShrinkQuantileHead:
    def __init__(self, n_nodes: int, d: int, levels=LEVELS, l2: float = 1e-6,
                 lam2: float = 0.0, G: np.ndarray | None = None):
        self.N = int(n_nodes)
        self.d = int(d)
        self.levels = np.asarray(levels, dtype=np.float64)
        self.K = len(levels)
        self.l2 = float(l2)
        self.lam2 = float(lam2)
        self.G = None if G is None or self.lam2 == 0.0 else np.asarray(G, dtype=np.float64)
        self.b0 = None      # (N,)
        self.bsp = None     # (N, K-1) softplus 前的原始间距参数
        self.a1 = None      # (d,)
        self.asp = None     # (K-1, d)
        self.pen_trace = []  # 诊断：训练结束时的 tr(A G Aᵀ)/||AΣ^{1/2}||²

    def init_from(self, u_warm: np.ndarray, valid: np.ndarray):
        b0 = np.zeros(self.N)
        bsp = np.zeros((self.N, self.K - 1))
        for i in range(self.N):
            x = u_warm[valid[:, i], i]
            if x.size < 30:
                x = u_warm[:, i]
            qs = np.quantile(x, self.levels)
            b0[i] = qs[0]
            gaps = np.clip(np.diff(qs), 1e-3 * max(float(np.std(x)), 1e-6), 20.0)
            bsp[i] = np.log(np.expm1(gaps))
        self.b0, self.bsp = b0, bsp
        self.a1 = np.zeros(self.d)
        self.asp = np.zeros((self.K - 1, self.d))

def level_weights(levels, gamma: float) -> np.ndarray:

    L = np.asarray(levels, dtype=np.float64)
    K = len(L)
    w = np.full(K, (1.0 - gamma) / K)
    for j, tau in enumerate(L):
        if abs(tau - 0.05) < 1e-12:
            w[j] += gamma / 2.0
        if abs(tau - 0.95) < 1e-12:
            w[j] += gamma / 2.0
    return w / w.sum()


def softplus(x):
    return np.logaddexp(0.0, x)


def head_qgrid(p, Z: np.ndarray, nidx: np.ndarray) -> np.ndarray:
    b0, bsp, a1, asp = p
    base = b0[nidx] + Z @ a1
    sp = np.clip(bsp[nidx] + Z @ asp.T, -20.0, 20.0)
    gap = softplus(sp)
    return base[:, None] + np.concatenate(
        [np.zeros((len(base), 1)), np.cumsum(gap, axis=1)], axis=1)


def quantile_at(levels, qg, tau):
    L = np.asarray(levels)
    tau = float(np.clip(tau, 1e-4, 1 - 1e-4))
    j = int(np.clip(np.searchsorted(L, tau) - 1, 0, len(L) - 2))
    frac = (tau - L[j]) / (L[j + 1] - L[j])
    return qg[..., j] * (1.0 - frac) + qg[..., j + 1] * frac


class TailHead(ShrinkQuantileHead):


    def fit(self, Z, u, node_idx, w=None, max_iter: int = 300,
            max_rows: int = 60000, lw=None, verbose: bool = False):
        Z = np.asarray(Z); u = np.asarray(u); node_idx = np.asarray(node_idx)
        if Z.shape[0] > max_rows:
            sel = np.linspace(0, Z.shape[0] - 1, max_rows).astype(int)
            Z, u, node_idx, w = Z[sel], u[sel], node_idx[sel], None

        Zt = torch.as_tensor(Z, dtype=torch.float64)
        ut = torch.as_tensor(u, dtype=torch.float64)
        ni = torch.as_tensor(node_idx, dtype=torch.long)
        tau = torch.as_tensor(self.levels, dtype=torch.float64)[None, :]
        Lw = None if lw is None else torch.as_tensor(
            np.asarray(lw, dtype=np.float64) * len(self.levels), dtype=torch.float64)[None, :]

        prm = [torch.tensor(self.b0, dtype=torch.float64, requires_grad=True),
               torch.tensor(self.bsp, dtype=torch.float64, requires_grad=True),
               torch.tensor(self.a1, dtype=torch.float64, requires_grad=True),
               torch.tensor(self.asp, dtype=torch.float64, requires_grad=True)]

        def forward():
            b0, bsp, a1, asp = prm
            base = b0[ni] + Zt @ a1
            sp = torch.clamp(bsp[ni] + Zt @ asp.T, -20.0, 20.0)
            return torch.cat([base[:, None],
                              base[:, None] + torch.cumsum(F.softplus(sp), 1)], 1)

        def loss_fn():
            q = forward()
            d = ut[:, None] - q
            loss = (torch.clamp(d, min=0) * tau + torch.clamp(d, max=0) * (tau - 1.0))
            if Lw is not None:
                loss = loss * Lw
            return loss.mean() + self.l2 * ((prm[2] ** 2).sum() + (prm[3] ** 2).sum())

        opt = torch.optim.Adam(prm, lr=0.03)
        for _ in range(max_iter):
            opt.zero_grad()
            loss_fn().backward()
            torch.nn.utils.clip_grad_norm_(prm, 5.0)
            opt.step()
        opt2 = torch.optim.LBFGS(prm, max_iter=60, history_size=20,
                                 line_search_fn="strong_wolfe")
        opt2.step(loss_fn)
        self.b0 = prm[0].detach().numpy().copy()
        self.bsp = prm[1].detach().numpy().copy()
        self.a1 = prm[2].detach().numpy().copy()
        self.asp = prm[3].detach().numpy().copy()
        if verbose:
            print(f"[head] K={self.K} loss={float(loss_fn()):.6f}", flush=True)
        return self
