from __future__ import annotations

import numpy as np
def node_scale(r: np.ndarray, warm: int) -> np.ndarray:






    w = np.abs(r[:warm].astype(np.float64))
    s = np.quantile(w, 0.90, axis=0)
    sd = r[:warm].astype(np.float64).std(axis=0)
    s = np.where(s > 1e-8, s, sd)
    s = np.where(s > 1e-8, s, 1.0)
    return s.astype(np.float64)


def _ewma_abs(x: np.ndarray, lam: float) -> np.ndarray:

    a = np.abs(x)
    out = np.empty_like(a)
    acc = np.zeros(a.shape[1])
    for t in range(a.shape[0]):
        acc = lam * acc + (1.0 - lam) * a[t]
        out[t] = acc
    return out


def _csum0(x: np.ndarray) -> np.ndarray:

    return np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)], 0)


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:

    T, N = x.shape
    c = _csum0(x)
    t = np.arange(T)
    lo = np.maximum(0, t - w)
    den = np.maximum(t - lo, 1)
    return (c[t] - c[lo]) / den[:, None]


def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
    T, N = x.shape
    out = np.zeros_like(x)
    for t in range(1, T):
        out[t] = x[max(0, t - w):t].max(axis=0)
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:

    out = np.empty_like(x)
    out[:k] = x[0]
    out[k:] = x[:-k]
    return out


def build_features(r: np.ndarray, s: np.ndarray, L: int = 12
                   ) -> tuple[np.ndarray, list[str]]:

    r = np.asarray(r, dtype=np.float64)
    T, N = r.shape
    rn = np.clip(r / s[None, :], -20.0, 20.0)
    an = np.abs(rn)

    e94 = _ewma_abs(rn, 0.94)
    e70 = _ewma_abs(rn, 0.70)

    feats, names = [], []

    for k in range(1, L + 1):
        feats.append(_lag(rn, k)); names.append(f"rn_lag{k}")
    for k in range(1, L + 1):
        feats.append(_lag(an, k)); names.append(f"an_lag{k}")
    feats.append(_lag(np.log(e94 + 1e-6), 1)); names.append("log_ewma94")
    feats.append(_lag(np.log(e70 + 1e-6), 1)); names.append("log_ewma70")
    for w in (5, 20):
        feats.append(_lag(_roll_mean(an, w), 1)); names.append(f"mean_an{w}")
    for w in (5, 20):
        feats.append(_lag(_roll_mean(rn, w), 1)); names.append(f"mean_rn{w}")
    feats.append(_lag(_roll_max(an, 10), 1)); names.append("max_an10")
    pos = (_roll_mean((rn > 0).astype(np.float64), 20), )
    feats.append(_lag(pos[0], 1) - 0.5); names.append("sign_imb20")

    psi = np.stack(feats, axis=-1)                       # (T, N, p)
    psi = np.nan_to_num(psi, nan=0.0, posinf=0.0, neginf=0.0)
    return psi, names


def standardizer(psi: np.ndarray, lo: int, hi: int):

    block = psi[lo:hi].reshape(-1, psi.shape[-1])
    mu = block.mean(0)
    sd = block.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return mu, sd


def apply_standardizer(psi: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((psi - mu) / sd, -12.0, 12.0)

def causal_features(r: np.ndarray, s: np.ndarray, L: int, extra_lags=()) -> tuple[np.ndarray, list[str]]:

    psi, names = build_features(r, s, L)
    if not extra_lags:
        return psi, names
    rn = np.clip(np.asarray(r, dtype=np.float64) / s[None, :], -20.0, 20.0)
    an = np.abs(rn)
    add, addn = [], []
    for k in extra_lags:
        add.append(_lag(rn, int(k))); addn.append(f"rn_lag{k}")
        add.append(_lag(an, int(k))); addn.append(f"an_lag{k}")
    psi = np.concatenate([psi, np.stack(add, axis=-1)], axis=-1)
    return np.nan_to_num(psi, nan=0.0, posinf=0.0, neginf=0.0), names + addn
