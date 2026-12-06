"""Price elasticity: analytic yield-elasticity of price, and an empirical log-log
demand elasticity estimator (OLS with standard error)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def yield_elasticity(mod_duration: float, y: float) -> float:
    """(dP/P) / (dy/y) = -D_mod * y."""
    return -mod_duration * y


@dataclass(frozen=True)
class DemandFit:
    elasticity: float     # d ln Q / d ln P
    std_err: float
    r2: float
    n: int


def demand_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> DemandFit:
    p, q = np.asarray(prices, float), np.asarray(quantities, float)
    if len(p) != len(q) or len(p) < 3 or np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("need >=3 positive (price, quantity) pairs of equal length")
    X = np.column_stack([np.ones_like(p), np.log(p)])
    y = np.log(q)
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n = len(p)
    s2 = float(resid @ resid) / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 1.0
    return DemandFit(float(beta[1]), float(np.sqrt(cov[1, 1])), r2, n)
