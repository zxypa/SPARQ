from __future__ import annotations

import numpy as np
RIDGE = 1e-3


def regularized_cov(X: np.ndarray, ridge: float = RIDGE) -> tuple[np.ndarray, float]:

    n, p = X.shape
    Sigma = (X.T @ X) / max(n, 1)
    eps = ridge * max(np.trace(Sigma) / p, 1e-12)
    return Sigma + eps * np.eye(p), eps


def sym_powers(S: np.ndarray, eig_floor: float = 0.0):

    w, V = np.linalg.eigh(0.5 * (S + S.T))
    w = np.maximum(w, eig_floor)
    S12 = (V * np.sqrt(w)) @ V.T
    S12i = (V * (1.0 / np.sqrt(np.maximum(w, 1e-300)))) @ V.T
    return 0.5 * (S12 + S12.T), 0.5 * (S12i + S12i.T)


def tail_density(y: np.ndarray, levels, frac: float = 0.02) -> np.ndarray:

    ys = np.sort(np.asarray(y, dtype=np.float64))
    n = ys.size
    m = max(1, int(round(frac * n)))
    out = []
    for tau in levels:
        k = int(np.clip(round(tau * (n - 1)), 0, n - 1))
        lo, hi = max(0, k - m), min(n - 1, k + m)
        width = ys[hi] - ys[lo]
        out.append(((hi - lo) / n) / max(width, 1e-12))
    return np.asarray(out, dtype=np.float64)
