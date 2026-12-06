"""Discount curve (continuously compounded zero rates, linear in rate), par-curve
bootstrap, curve pricing and z-spread."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .compiled import CompiledBond
from .daycount import DayCount, year_fraction
from .solver import illinois


class DiscountCurve:
    def __init__(self, tenors: Sequence[float], zeros: Sequence[float]):
        t = np.asarray(tenors, dtype=float)
        z = np.asarray(zeros, dtype=float)
        if t.ndim != 1 or len(t) != len(z) or len(t) == 0:
            raise ValueError("tenors and zeros must be equal-length 1-D")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("tenors must be positive and strictly increasing")
        self.t, self.z = t, z

    def zero(self, t: float) -> float:
        return float(np.interp(t, self.t, self.z))     # flat extrapolation

    def df(self, t: float, spread: float = 0.0) -> float:
        if t < 0:
            raise ValueError("negative time")
        return 1.0 if t == 0 else math.exp(-(self.zero(t) + spread) * t)

    def shifted(self, bp: float) -> "DiscountCurve":
        return DiscountCurve(self.t, self.z + bp * 1e-4)


def bootstrap_par_curve(tenors: Sequence[float], par_rates: Sequence[float],
                        freq: int = 2) -> DiscountCurve:
    """Par yields (annual, coupon freq `freq`) -> zero curve. Quotes are linearly
    interpolated onto the n/freq grid first."""
    grid = [k / freq for k in range(1, int(round(max(tenors) * freq)) + 1)]
    pr = np.interp(grid, tenors, par_rates)
    dfs, annuity = [], 0.0
    for c in pr:
        df = (1.0 - c / freq * annuity) / (1.0 + c / freq)
        if df <= 0:
            raise ValueError("bootstrap produced non-positive discount factor")
        dfs.append(df)
        annuity += df
    zeros = [-math.log(d) / t for d, t in zip(dfs, grid)]
    return DiscountCurve(grid, zeros)


def dirty_from_curve(cb: CompiledBond, curve: DiscountCurve, spread: float = 0.0) -> float:
    return sum(c * curve.df(year_fraction(cb.settle, d, DayCount.ACT_365F), spread)
               for c, d in zip(cb.cf, cb.pay_dates))


def z_spread(cb: CompiledBond, curve: DiscountCurve, clean: float) -> float:
    """Constant continuously-compounded spread s such that PV(curve + s) = market dirty."""
    target = clean + cb.ai
    return illinois(lambda s: dirty_from_curve(cb, curve, s) - target, -0.5, 5.0)
