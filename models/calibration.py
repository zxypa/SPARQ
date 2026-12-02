from __future__ import annotations

import numpy as np
class ACI:
    def __init__(self, eta: float, alpha0: float = 0.1):
        self.eta = float(eta)
        self.alpha = float(alpha0)
        self.target = float(alpha0)
        self.trace: list[float] = []

    def mass(self) -> float:
        return 1.0 - self.alpha

    def step(self, cov: float, n: float):
        if self.eta <= 0 or n <= 0:
            return
        err = 1.0 - cov / n
        self.alpha = float(np.clip(self.alpha + self.eta * (self.target - err), 5e-3, 0.4))
        self.trace.append(self.alpha)
