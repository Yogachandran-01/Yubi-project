"""Vectorised valuation kernel. Cash-flow matrices are bucketed by length so padding
stays small; work is processed in chunks to bound memory. Rows are independent."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .compiled import CompiledBond


@dataclass(frozen=True)
class BondBatch:
    cf: np.ndarray          # (B, K) zero padded, sorted by cash-flow count
    e: np.ndarray           # (B, K) per-cash-flow discount exponents (precomputed once, reused per scenario)
    n: np.ndarray           # (B,) number of real cash flows
    w: np.ndarray
    freq: np.ndarray
    ai: np.ndarray
    rate: np.ndarray
    order: np.ndarray       # order[i] = original index of sorted row i

    def __len__(self) -> int:
        return self.cf.shape[0]

    @classmethod
    def from_compiled(cls, bonds: Sequence[CompiledBond]) -> "BondBatch":
        if not bonds:
            raise ValueError("empty bond list")
        lens = np.array([len(b.cf) for b in bonds], dtype=np.int64)
        order = np.argsort(lens, kind="stable")
        K = int(lens.max())
        cf = np.zeros((len(bonds), K))
        for r, i in enumerate(order):
            cf[r, : lens[i]] = bonds[i].cf
        pick = lambda attr: np.array([getattr(bonds[i], attr) for i in order], dtype=float)
        e = np.empty((len(bonds), K))
        for r, i in enumerate(order):                 # pad exponents increasing; padded cf are 0
            n_i = lens[i]
            e[r, :n_i] = bonds[i].e
            e[r, n_i:] = bonds[i].e[-1] + np.arange(1, K - n_i + 1)
        return cls(cf=cf, e=e, n=lens[order], w=e[:, 0].copy(),
                   freq=pick("freq"), ai=pick("ai"), rate=pick("coupon_rate"), order=order)

    def unsort(self, a: np.ndarray) -> np.ndarray:
        out = np.empty_like(a)
        out[self.order] = a
        return out


_EXP_CAP = 700.0     # exp(700) ~ 1e304: finite, so padded zero cash flows give 0*big = 0, never 0*inf = NaN


def _kernel(cf, e, f, y, want_risk=True):
    """Core maths for one chunk. cf,e:(b,k)  f,y:(b,)"""
    x = 1.0 + y / f
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        disc = np.exp(np.minimum(-e * np.log(x)[:, None], _EXP_CAP))
        t = cf * disc
        p = t.sum(axis=1)
        if not want_risk:
            return p
        te = t * e
        dp = -te.sum(axis=1) / (x * f)
        d2p = (te * (e + 1.0)).sum(axis=1) / (x * x * f * f)
    return p, dp, d2p


def _chunks(batch: BondBatch, chunk: int):
    for s in range(0, len(batch), chunk):
        sl = slice(s, min(s + chunk, len(batch)))
        k = int(batch.n[sl].max())
        yield sl, batch.cf[sl, :k], batch.e[sl, :k], batch.freq[sl]


def dirty_prices(batch: BondBatch, y: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """Dirty price per 100 face at yields y (original order in, original order out)."""
    ys = np.asarray(y, dtype=float)[batch.order]
    out = np.empty(len(batch))
    for sl, cf, e, f in _chunks(batch, chunk):
        out[sl] = _kernel(cf, e, f, ys[sl], want_risk=False)
    return batch.unsort(out)


def risk_table(batch: BondBatch, y: np.ndarray, chunk: int = 20_000) -> Dict[str, np.ndarray]:
    ys = np.asarray(y, dtype=float)[batch.order]
    n = len(batch)
    P, DP, D2P = np.empty(n), np.empty(n), np.empty(n)
    for sl, cf, e, f in _chunks(batch, chunk):
        P[sl], DP[sl], D2P[sl] = _kernel(cf, e, f, ys[sl])
    dmod = -DP / P
    res = {
        "dirty": P, "clean": P - batch.ai, "ai": batch.ai.copy(), "mod_duration": dmod,
        "mac_duration": dmod * (1.0 + ys / batch.freq), "convexity": D2P / P,
        "dv01": dmod * P * 1e-4, "elasticity": -dmod * ys,
    }
    return {k: batch.unsort(v) for k, v in res.items()}


def solve_ytm_batch(batch: BondBatch, clean: np.ndarray, chunk: int = 20_000,
                    tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """Vectorised safeguarded Newton: every row keeps a bracket [lo, hi] and falls back
    to bisection when a Newton step leaves it, so convergence is guaranteed."""
    clean_s = np.asarray(clean, dtype=float)[batch.order]
    target_all = clean_s + batch.ai
    if np.any(target_all <= 0):
        raise ValueError("dirty price must be positive")
    out = np.empty(len(batch))
    for sl, cf, e, f in _chunks(batch, chunk):
        target = target_all[sl]
        lo = -f * (1.0 - 1e-9)
        hi = np.ones_like(f)
        for _ in range(60):
            over = _kernel(cf, e, f, hi, want_risk=False) > target
            if not over.any():
                break
            hi = np.where(over, hi * 2.0, hi)
        else:
            raise ValueError("price too low to bracket a yield")
        cur = np.where((batch.rate[sl] > 0) & (clean_s[sl] > 0),
                       batch.rate[sl] * 100.0 / np.maximum(clean_s[sl], 1e-9), 0.05)
        y = np.clip(cur, lo + 1e-9, hi - 1e-9)
        done = np.zeros(len(y), dtype=bool)
        ftol = tol * np.maximum(1.0, target)
        for _ in range(max_iter):
            p, dp, _ = _kernel(cf, e, f, y)
            fx = p - target
            conv = np.abs(fx) < ftol
            done |= conv
            if done.all():
                break
            above = fx > 0
            lo = np.where(~done & above, y, lo)
            hi = np.where(~done & ~above, y, hi)
            with np.errstate(all="ignore"):
                step = y - fx / dp
            bad = ~((step > lo) & (step < hi)) | ~np.isfinite(step)
            step = np.where(bad, 0.5 * (lo + hi), step)
            y = np.where(done, y, step)
        else:
            raise RuntimeError("batch yield solver did not converge")
        out[sl] = y
    return batch.unsort(out)
