"""Scalar reference pricer (periodic compounding at the coupon frequency):
P_dirty(y) = sum_j CF_j * (1 + y/f)^-e_j, clean = dirty - accrued; e_j = w + j (street)
or the accumulated day-count exponent (see compiled.compile_bond)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .compiled import CompiledBond
from .solver import safe_newton


@dataclass(frozen=True)
class Risk:
    ytm: float
    clean: float
    dirty: float
    ai: float
    mod_duration: float
    mac_duration: float
    convexity: float
    dv01: float            # price change per 1bp, per 100 face
    elasticity: float      # (dP/P)/(dy/y) = -D_mod * y


def _check(cb: CompiledBond, y: float) -> float:
    x = 1.0 + y / cb.freq
    if x <= 0.0:
        raise ValueError("yield <= -frequency: discount factor undefined")
    return x


def dirty_price(cb: CompiledBond, y: float) -> float:
    lx = math.log(_check(cb, y))
    return sum(c * math.exp(-e * lx) for e, c in zip(cb.e, cb.cf))


def clean_price(cb: CompiledBond, y: float) -> float:
    return dirty_price(cb, y) - cb.ai


def _p_dp_d2p(cb: CompiledBond, y: float):
    f = cb.freq
    x = _check(cb, y)
    lx = math.log(x)
    p = dp = d2p = 0.0
    for e, c in zip(cb.e, cb.cf):
        t = c * math.exp(-e * lx)
        p += t
        dp -= t * e / (x * f)
        d2p += t * e * (e + 1.0) / (x * x * f * f)
    return p, dp, d2p


def risk(cb: CompiledBond, y: float) -> Risk:
    p, dp, d2p = _p_dp_d2p(cb, y)
    d_mod = -dp / p
    return Risk(ytm=y, clean=p - cb.ai, dirty=p, ai=cb.ai, mod_duration=d_mod,
                mac_duration=d_mod * (1.0 + y / cb.freq), convexity=d2p / p,
                dv01=d_mod * p * 1e-4, elasticity=-d_mod * y)


def solve_ytm(cb: CompiledBond, clean: float) -> float:
    target = clean + cb.ai
    if target <= 0.0:
        raise ValueError("dirty price must be positive")
    f = cb.freq
    lo = -f * (1.0 - 1e-9)
    hi = 1.0
    while dirty_price(cb, hi) > target:
        hi *= 2.0
        if hi > 1e9:
            raise ValueError("price too low to bracket a yield")

    def fdf(y):
        p, dp, _ = _p_dp_d2p(cb, y)
        return p - target, dp

    x0 = cb.coupon_rate * 100.0 / clean if cb.coupon_rate > 0 and clean > 0 else 0.05
    return safe_newton(fdf, lo, hi, x0, tol=1e-13 * max(1.0, target))
