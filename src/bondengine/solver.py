"""Bracketed root finders. Safeguarded Newton (yield) and Illinois (spread)."""
from __future__ import annotations

import math
from typing import Callable, Tuple


class SolverError(RuntimeError):
    pass


def safe_newton(fdf: Callable[[float], Tuple[float, float]], lo: float, hi: float,
                x0: float, tol: float = 1e-12, max_iter: int = 200) -> float:
    """Root of a *decreasing* f on [lo, hi] (f(lo) > 0 > f(hi)); falls back to
    bisection whenever a Newton step leaves the bracket, so it always converges."""
    x = min(max(x0, lo), hi)
    for _ in range(max_iter):
        fx, dfx = fdf(x)
        if abs(fx) < tol:
            return x
        if fx > 0:
            lo = x
        else:
            hi = x
        step = x - fx / dfx if dfx != 0 and math.isfinite(dfx) else float("nan")
        if not (lo < step < hi):
            step = 0.5 * (lo + hi)
        if hi - lo < 1e-16:
            return step
        x = step
    raise SolverError("safe_newton did not converge")


def illinois(f: Callable[[float], float], lo: float, hi: float,
             tol: float = 1e-12, max_iter: int = 200) -> float:
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise SolverError("root not bracketed")
    side = 0
    x = lo
    for _ in range(max_iter):
        x = (lo * fhi - hi * flo) / (fhi - flo)
        fx = f(x)
        if abs(fx) < tol or hi - lo < 1e-15:
            return x
        if fx * fhi > 0:
            hi, fhi = x, fx
            if side == -1:
                flo *= 0.5
            side = -1
        else:
            lo, flo = x, fx
            if side == +1:
                fhi *= 0.5
            side = +1
    raise SolverError("illinois did not converge")
