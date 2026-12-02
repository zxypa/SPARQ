from __future__ import annotations

import numpy as np
from dataclasses import dataclass
import time
from .config import LEVELS13, MODEL, scenario_spec
from .calibration import ACI
from .features import apply_standardizer, node_scale, standardizer, causal_features
from .head import TailHead, head_qgrid, level_weights, quantile_at
from .projection import regularized_cov, sym_powers, tail_density
@dataclass
class Prepared:
    eid: str
    L: int
    lags: tuple
    fit_end: int
    warm: int
    T: int
    N: int
    p: int
    s: np.ndarray
    psi_s: np.ndarray
    Xtr: np.ndarray
    ytr: np.ndarray
    nidx: np.ndarray
    keep: np.ndarray
    u: np.ndarray
    valid: np.ndarray
    feature_sec: float
    n_train: int


def prepare_shared(ctx, eid: str, fit_end: int | None = None, memory=None) -> Prepared:
    t0 = time.perf_counter()
    s = scenario_spec(eid) if memory is None else memory
    L, lags = int(s["L"]), tuple(s["lags"])
    warm = int(ctx.warm)
    fit_end = int(warm if fit_end is None else fit_end)
    r, valid = ctx.r, ctx.valid
    N = int(ctx.N)

    scale = node_scale(r, fit_end)
    psi, _ = causal_features(r, scale, L, lags)
    mu, sd = standardizer(psi, L, fit_end)
    psi_s = apply_standardizer(psi, mu, sd).astype(np.float64)
    p = int(psi_s.shape[-1])
    u = np.clip(r / scale[None, :], -60.0, 60.0).astype(np.float64)

    tr = slice(L, fit_end)
    Xtr = psi_s[tr].reshape(-1, p)
    ytr = u[tr].reshape(-1)
    nidx = np.tile(np.arange(N), fit_end - L)
    keep = valid[tr].reshape(-1) & np.isfinite(ytr)
    Xtr, ytr, nidx = Xtr[keep], ytr[keep], nidx[keep]
    feature_sec = time.perf_counter() - t0
    return Prepared(eid=eid, L=L, lags=lags, fit_end=fit_end, warm=warm,
                    T=int(ctx.T), N=N, p=p, s=scale, psi_s=psi_s,
                    Xtr=Xtr, ytr=ytr, nidx=nidx, keep=keep, u=u,
                    valid=valid, feature_sec=float(feature_sec),
                    n_train=int(len(ytr)))


def _sign_fix(V: np.ndarray) -> np.ndarray:
    V = V.copy()
    for j in range(V.shape[1]):
        k = int(np.argmax(np.abs(V[:, j])))
        if V[k, j] < 0:
            V[:, j] = -V[:, j]
    return V


@dataclass
class FittedState:
    mode: str
    eid: str
    L: int
    lags: tuple
    p: int
    d: int
    s: np.ndarray
    levels: tuple
    qg_all: np.ndarray
    B: np.ndarray | None
    params: dict


def fit_state(prep: Prepared, mode: str, d: int = 9,
              levels=LEVELS13, gamma: float = 0.5, tail_mode: str = "loss",
              ridge: float = 1e-3, l2: float = 1e-6, iters: int = 300,
              max_rows: int = 60000) -> FittedState:
    t_proj = time.perf_counter()
    Xtr, ytr, nidx, keep = prep.Xtr, prep.ytr, prep.nidx, prep.keep
    psi_s, N, T, L, fit_end, p = prep.psi_s, prep.N, prep.T, prep.L, prep.fit_end, prep.p
    lw = level_weights(levels, gamma)

    if mode == "full":
        state_dim = p
        B = None
        Zall = np.clip(psi_s.reshape(-1, p), -8.0, 8.0)
        proj_info = dict(projection="identity", projection_entries=0)
    elif mode == "pca":
        state_dim = min(int(d), p)
        n = max(len(ytr), 1)
        Sigma = (Xtr.T @ Xtr) / n
        w, V = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
        order = np.argsort(-w)
        Vd = _sign_fix(V[:, order][:, :state_dim])
        B = Vd
        cs = (Xtr @ B).std(0)
        cs = np.where(cs > 1e-12, cs, 1.0)
        B = B / cs[None, :]
        Zall = np.clip(psi_s.reshape(-1, p) @ B, -8.0, 8.0)
        proj_info = dict(projection="pca", projection_entries=int(B.size),
                         eig_top=np.round(w[order][:min(10, len(w))], 8).tolist())
    elif mode == "spectral":
        state_dim = min(int(d), p)
        Sigma_eps, eps = regularized_cov(Xtr, float(ridge))
        S12, S12i = sym_powers(Sigma_eps)
        qs = np.quantile(ytr, levels)
        f = np.maximum(tail_density(ytr, levels), 1e-12)
        C = np.stack([(Xtr * ((ytr <= q).astype(np.float64)
                              - (ytr <= q).mean())[:, None]).mean(0) for q in qs])
        Ci = S12i @ C.T
        wt = 1.0 / f
        if tail_mode in ("spec", "both"):
            wt = wt * lw
        M = (Ci * wt[None, :]) @ Ci.T
        M = 0.5 * (M + M.T)
        w, V = np.linalg.eigh(M)
        order = np.argsort(-w)
        U_d = V[:, order][:, :state_dim]
        B = S12i @ U_d
        cs = (Xtr @ B).std(0)
        cs = np.where(cs > 1e-12, cs, 1.0)
        B = B / cs[None, :]
        Zall = np.clip(psi_s.reshape(-1, p) @ B, -8.0, 8.0)
        proj_info = dict(projection="spectral", projection_entries=int(B.size),
                         eps=float(eps),
                         rank_M=int((w > 1e-10 * max(w[0], 1e-30)).sum()),
                         eig_top=np.round(w[order][:min(10, len(w))], 8).tolist(),
                         eig_mass_frac=float(w[order][:state_dim].clip(0).sum()
                                             / max(w.clip(0).sum(), 1e-30)))
    else:
        raise ValueError(mode)

    projection_sec = time.perf_counter() - t_proj
    Ztr = Zall.reshape(T, N, state_dim)[L:fit_end].reshape(-1, state_dim)[keep]

    t_head = time.perf_counter()
    head = TailHead(N, state_dim, levels, l2=float(l2))
    head.init_from(prep.u[:fit_end], prep.valid[:fit_end])
    lw_head = lw if tail_mode in ("loss", "both") else None
    head.fit(Ztr, ytr, nidx, max_iter=int(iters), max_rows=int(max_rows),
             lw=lw_head)
    head_sec = time.perf_counter() - t_head
    theta0 = (head.b0.copy(), head.bsp.copy(), head.a1.copy(), head.asp.copy())
    node_all = np.tile(np.arange(N), T)
    qg_all = head_qgrid(theta0, Zall, node_all).reshape(T, N, len(levels))
    trainable = int(head.b0.size + head.bsp.size + head.a1.size + head.asp.size)
    params = dict(mode=mode, L=int(L), d=int(state_dim), p=int(p),
                  K=len(levels), gamma=float(gamma), tail_mode=tail_mode,
                  fit_end=int(fit_end), n_train=int(len(ytr)),
                  eff_rows=int(min(len(ytr), max_rows)),
                  ridge=float(ridge), l2=float(l2), iters=int(iters),
                  max_rows=int(max_rows), extra_lags=list(prep.lags),
                  trainable_params=trainable,
                  feature_sec=float(prep.feature_sec),
                  projection_sec=float(projection_sec),
                  head_sec=float(head_sec),
                  offline_sec=float(prep.feature_sec + projection_sec + head_sec),
                  **proj_info)
    return FittedState(mode=mode, eid=prep.eid, L=L, lags=prep.lags, p=p,
                       d=state_dim, s=prep.s, levels=tuple(levels),
                       qg_all=qg_all, B=B, params=params)


class Predictor:


    def __init__(self, fitted: FittedState, aci_eta: float = 0.01):
        self.f = fitted
        self.name = fitted.mode
        self.aci_eta = float(aci_eta)

    def setup(self, ctx):
        self.ctx = ctx
        self.aci = ACI(self.aci_eta)

    def predict(self, t):
        b = (1.0 - self.aci.mass()) / 2.0
        qg = self.f.qg_all[t]
        qlo = quantile_at(self.f.levels, qg, b)
        qhi = quantile_at(self.f.levels, qg, 1.0 - b)
        lo = self.ctx.yhat[t] + self.f.s * qlo
        hi = self.ctx.yhat[t] + self.f.s * qhi
        self._last = (lo, hi)
        return lo, hi

    def update(self, t):
        y, v = self.ctx.ytrue[t], self.ctx.valid[t]
        lo, hi = self._last
        cov = float((((lo <= y) & (y <= hi)) & v).sum())
        self.aci.step(cov, float(v.sum()))
