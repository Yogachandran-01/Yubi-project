"""Price elasticity of demand for a bond, from an order book (book-building / RFQ).

Investors bid in YIELD terms (yield, face quantity). The engine converts each bid to a clean price;
the demand curve is then Q(P) = total quantity bid at a price >= P (downward sloping). From it:
  * point elasticity  eps = d ln Q / d ln P     (log-log OLS over the curve, with std. error)
  * arc elasticities between neighbouring price levels
  * the proceeds-maximising price (P*Q/100 peaks near |eps| = 1) and the uniform-price clearing
    level for a given issue size (the cut-off yield)
  * the link to rate risk: dlnQ/dy = eps * (-D_mod), i.e. how many bp of extra yield buys X% more demand.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .compiled import CompiledBond
from .elasticity import DemandFit, demand_elasticity
from .pricing import clean_price, risk, solve_ytm

Bid = Tuple[float, float]          # (yield, face quantity)


@dataclass(frozen=True)
class DemandCurve:
    prices: np.ndarray             # ascending distinct clean prices (per 100 face)
    quantity: np.ndarray           # cumulative demand at each price (non-increasing)
    arc_elasticity: np.ndarray     # between level k and k+1 (len n-1)


@dataclass(frozen=True)
class DemandAnalysis:
    curve: DemandCurve
    fit: DemandFit
    max_proceeds_price: float
    max_proceeds: float
    clearing_price: Optional[float]
    clearing_yield: Optional[float]
    bid_to_cover: float
    yield_bp_for_10pct_more_demand: float


def build_demand_curve(cb: CompiledBond, bids: Sequence[Bid]) -> DemandCurve:
    if len(bids) < 4:
        raise ValueError("need at least 4 bids")
    if any(q <= 0 for _, q in bids):
        raise ValueError("bid quantities must be positive")
    px = np.array([round(clean_price(cb, y), 10) for y, _ in bids])
    q = np.array([q for _, q in bids], dtype=float)
    levels = np.unique(px)                              # ascending
    if len(levels) < 3:
        raise ValueError("need at least 3 distinct price levels")
    cum = np.array([q[px >= lv].sum() for lv in levels])
    arc = np.log(cum[1:] / cum[:-1]) / np.log(levels[1:] / levels[:-1])
    return DemandCurve(levels, cum, arc)


def analyze(cb: CompiledBond, bids: Sequence[Bid], issue_size: float) -> DemandAnalysis:
    if issue_size <= 0:
        raise ValueError("issue_size must be positive")
    curve = build_demand_curve(cb, bids)
    fit = demand_elasticity(curve.prices, curve.quantity)
    proceeds = curve.prices / 100.0 * curve.quantity
    k = int(np.argmax(proceeds))
    ok = np.nonzero(curve.quantity >= issue_size)[0]
    clearing_price = float(curve.prices[ok.max()]) if len(ok) else None   # highest price still covering the issue
    clearing_yield = solve_ytm(cb, clearing_price) if clearing_price is not None else None
    r = risk(cb, solve_ytm(cb, float(np.median(curve.prices))))
    return DemandAnalysis(
        curve=curve, fit=fit, max_proceeds_price=float(curve.prices[k]), max_proceeds=float(proceeds[k]),
        clearing_price=clearing_price, clearing_yield=clearing_yield,
        bid_to_cover=float(sum(q for _, q in bids) / issue_size),
        yield_bp_for_10pct_more_demand=yield_move_for_extra_demand(fit.elasticity, r.mod_duration, 0.10) * 1e4)


def yield_move_for_extra_demand(eps: float, d_mod: float, pct: float) -> float:
    """Yield increase (decimal) that lifts demand by `pct`: d lnP = ln(1+pct)/eps and d lnP ~ -D_mod dy."""
    if eps >= 0 or d_mod <= 0:
        raise ValueError("needs negative demand elasticity and positive duration")
    return -math.log(1.0 + pct) / (eps * d_mod)


def generate_order_book(cb: CompiledBond, ref_clean: float, eta: float = 8.0, n_levels: int = 40,
                        price_span: float = 0.025, total_at_ref: float = 1000.0, noise: float = 0.2,
                        seed: int = 0) -> List[Bid]:
    """Seeded synthetic book. Expected cumulative demand is Q(P) = A (P/P0)^-eta; log-normal noise with
    sigma = `noise` x (the log-decline of Q between adjacent price levels) is applied to the cumulative
    curve, then monotonicity is enforced (a tiny clip, rarely active at the default noise).
    Bids are returned in yield terms, as investors submit them."""
    rng = random.Random(seed)
    prices = [ref_clean * (1 - price_span + 2 * price_span * k / (n_levels - 1)) for k in range(n_levels)]
    step = [eta * math.log(prices[min(k + 1, n_levels - 1)] / prices[min(k, n_levels - 2)])
            for k in range(n_levels)]
    cum = [total_at_ref * (p / ref_clean) ** (-eta) * math.exp(rng.gauss(0.0, noise * d))
           for p, d in zip(prices, step)]
    for k in range(n_levels - 2, -1, -1):               # strictly decreasing in price => positive bids
        cum[k] = max(cum[k], cum[k + 1] * 1.0001)
    qty = [cum[k] - (cum[k + 1] if k + 1 < n_levels else 0.0) for k in range(n_levels)]
    return [(solve_ytm(cb, p), q) for p, q in zip(prices, qty)]
