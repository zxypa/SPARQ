from __future__ import annotations

import numpy as np
from .features import node_scale, causal_features
WMULT = 20.0


def eval_window(method, ctx, a: int, b: int) -> dict:

    N = int(ctx.N)
    cov = np.zeros(N); wid = np.zeros(N); win = np.zeros(N); n = np.zeros(N)
    for t in range(a, b):
        lo, hi = method.predict(t)
        y, v = ctx.ytrue[t], ctx.valid[t]
        w = hi - lo
        k = w + WMULT * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
        cov += np.where(v, ((lo <= y) & (y <= hi)), 0.0)
        wid += np.where(v, w, 0.0)
        win += np.where(v, k, 0.0)
        n += v
        method.update(t)
    tot = max(float(n.sum()), 1.0)
    return dict(winkler=float(win.sum() / tot), pi_width=float(wid.sum() / tot),
                coverage=float(cov.sum() / tot), n=int(n.sum()))

KMIN, KMAX = 49, 192
CANDS = (32, 48, 96, 192)


FOLDS = ((0.55, 0.15), (0.70, 0.15), (0.85, 0.15))


def _pick(rows: dict, margin: float, cov_floor: float, default: int = 32) -> tuple[int, str]:

    ok = {k: v for k, v in rows.items() if v.get("status") == "ok"}
    if not ok:
        raise RuntimeError("no feasible L")
    if default not in ok:
        best = min(ok, key=lambda k: ok[k]["winkler"])
        return int(best), "default infeasible → min winkler"
    base = ok[default]
    alt = [k for k in ok if k > default]
    if not alt:
        return int(default), "only default feasible"
    k = min(alt, key=lambda k: ok[k]["winkler"])     # 候选 >2 个时取验证风险最小者
    v = ok[k]
    if v["coverage"] < cov_floor:
        return int(default), f"L={k} 覆盖率 {v['coverage']:.3f} < {cov_floor}"
    gain = 1.0 - v["winkler"] / base["winkler"]
    if gain > margin:
        return int(k), f"L={k} 验证段优于 32 的 {gain*100:.2f}% > {margin*100:.1f}%"
    return int(default), f"L={k} 仅优于 32 的 {gain*100:+.2f}%（未超 margin）"


def select_B(ctx, make_model, cands=CANDS, folds=FOLDS, margin: float = 0.01,
             cov_floor: float = 0.87, min_train: int = 300,
             min_val: int = 80) -> dict:
    warm = int(ctx.warm)
    rows = {}
    for L in cands:
        per, wsum, csum, nsum = {}, 0.0, 0.0, 0.0
        for frac, width in folds:
            a = int(round(frac * warm))
            b = int(min(warm, round((frac + width) * warm)))
            tag = f"{frac:.2f}-{width:.2f}"
            if a - L < min_train or b - a < min_val:
                per[tag] = dict(status="skip")
                continue
            m = make_model(L, a)
            m.setup(ctx)
            r = eval_window(m, ctx, a, b)
            r.update(status="ok", fit_end=a, n_val=b - a)
            per[tag] = r
            wsum += r["winkler"] * r["n"]
            csum += r["coverage"] * r["n"]
            nsum += r["n"]
        used = sum(1 for v in per.values() if v.get("status") == "ok")
        if used < 2:                      # 有效折不足：该候选不可用（统一规则）
            rows[L] = dict(status="skip_folds", n_folds=used, folds=per)
            continue
        rows[L] = dict(status="ok", n_folds=used, folds=per,
                       winkler=wsum / max(nsum, 1e-9),
                       coverage=csum / max(nsum, 1e-9), n=int(nsum))
    chosen, why = _pick(rows, margin, cov_floor)
    return dict(selector="B", chosen=chosen, why=why, margin=margin,
                cov_floor=cov_floor, folds=[list(f) for f in folds],
                candidates={int(k): v for k, v in rows.items()})


MIN_SPP = 12.0          # 每个自由参数对应的有效训练样本数下限（统一常数）


def spp_of(L: int, warm: int, N: int) -> float:

    return (warm - L) * N / float(2 * L + 8)


MAX_LAGS = 2


MIN_GAP = 4


ACF_SIG = 4.0          # 4/sqrt(n)


STAB_MIN = 0.5


R2_MAX = 0.80


def _acf(x: np.ndarray, kmax: int) -> np.ndarray:
    n = x.shape[0]
    var = (x * x).mean(0)
    var = np.where(var > 1e-12, var, 1.0)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(x, nfft, axis=0)
    ac = np.fft.irfft(F * np.conj(F), nfft, axis=0)[:kmax + 1] / n
    return ac / var[None, :]


def _centered(u, v):
    n = v.sum(0).astype(float)
    mu = np.where(n > 0, (u * v).sum(0) / np.maximum(n, 1), 0.0)
    return u - mu[None, :]


def select_lags(ctx, L: int) -> dict:
    warm = int(ctx.warm)
    s = node_scale(ctx.r, warm)
    u = np.clip(ctx.r[:warm] / s[None, :], -60.0, 60.0)
    v = ctx.valid[:warm]
    u = np.where(v, u, 0.0)
    keep = v.sum(0) > 50
    n_med = float(np.median(v.sum(0)[keep])) if keep.any() else float(warm)

    ac = _acf(_centered(u, v)[:, keep], KMAX)
    med = np.median(ac, axis=1)

    h = warm // 2
    a1 = np.median(_acf(_centered(u[:h], v[:h])[:, keep], KMAX), axis=1)
    b1 = np.median(_acf(_centered(u[h:], v[h:])[:, keep], KMAX), axis=1)
    lo = KMIN
    hi = min(KMAX, ac.shape[0] - 1)
    stab = (float(np.corrcoef(a1[lo:hi + 1], b1[lo:hi + 1])[0, 1])
            if hi > lo + 2 else float("nan"))

    thr = ACF_SIG / np.sqrt(max(n_med, 1.0))
    lo = max(lo, int(L) + 1)          # 只扫描**窗口之外**的滞后，避免与 ψ 重复
    if hi <= lo:
        return dict(lags=[], L=L, n_med=n_med, thr=float(thr), stability=stab,
                    r2_max=R2_MAX, stab_min=STAB_MIN, max_abs_acf=0.0, scanned=[])
    order = np.argsort(-np.abs(med[lo:hi + 1])) + lo

    psi, _ = causal_features(ctx.r, s, L)
    p_dim = psi.shape[-1]

    def r2_of(k):
        tmin = max(L, k)
        X = psi[tmin:warm].reshape(-1, p_dim)
        y = u[tmin - k:warm - k].reshape(-1)
        m = v[tmin:warm].reshape(-1) & np.isfinite(y)
        A = np.concatenate([np.ones((X.shape[0], 1)), X], 1)[m]
        b = y[m]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        return float(1.0 - np.var(b - A @ coef) / max(np.var(b), 1e-12))

    picked, detail = [], []
    for k in order:
        k = int(k)
        if len(picked) >= MAX_LAGS:
            break
        if any(abs(k - p) < MIN_GAP for p in picked):
            continue
        r2 = r2_of(k)
        ok = abs(med[k]) >= thr and stab >= STAB_MIN and r2 <= R2_MAX
        detail.append(dict(lag=k, acf=float(med[k]), r2=r2, ok=bool(ok)))
        if ok:
            picked.append(k)
    return dict(lags=sorted(picked), L=L, n_med=n_med, thr=float(thr),
                stability=stab, r2_max=R2_MAX, stab_min=STAB_MIN,
                max_abs_acf=float(np.abs(med[lo:hi + 1]).max()),
                scanned=detail[:6])

def select_memory(ctx):
    """Select a history length on expanding warm folds, then select long lags."""
    from .states import Predictor, fit_state, prepare_shared

    def make_model(length, end):
        prep = prepare_shared(ctx, ctx.eid, fit_end=end, memory=dict(L=length, lags=[]))
        return Predictor(fit_state(prep, 'spectral'))

    candidates = tuple(k for k in CANDS if spp_of(k, ctx.warm, ctx.N) >= MIN_SPP)
    chosen = select_B(ctx, make_model, cands=candidates, margin=0.0, cov_floor=0.87)['chosen']
    return dict(L=chosen, lags=select_lags(ctx, chosen)['lags'])
