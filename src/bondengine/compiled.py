"""Compile a TermSheet + settlement date into the remaining cash flows."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Tuple

from .calendars import Calendar
from .daycount import DayCount, dc_days, year_fraction
from .schedule import TermSheet, build_periods

_DEFAULT_CAL = Calendar()


@dataclass(frozen=True)
class CompiledBond:
    isin: str
    settle: date
    freq: int
    coupon_rate: float
    cf: Tuple[float, ...]            # remaining cash flows per 100 face (last incl. redemption)
    pay_dates: Tuple[date, ...]      # business-day adjusted payment dates
    w: float                         # fraction of current period remaining (street convention)
    ai: float                        # accrued interest per 100 face
    current_coupon: float


def compile_bond(ts: TermSheet, settle: date, cal: Calendar = _DEFAULT_CAL) -> CompiledBond:
    if settle < ts.issue_date:
        raise ValueError("settlement before issue date")
    periods = build_periods(ts)
    rem = [p for p in periods if p.end > settle]      # coupon dated on settle goes to seller
    if not rem:
        raise ValueError("settlement on/after maturity")
    dc, f, rate = ts.day_count, ts.frequency, ts.coupon_rate

    def coupon(p, a, b):
        return 100.0 * rate * year_fraction(a, b, dc, p.ref_start, p.end, f)

    cf = [coupon(p, p.start, p.end) for p in rem]
    cf[-1] += ts.redemption
    cur = rem[0]
    ai = coupon(cur, cur.start, settle)
    w = dc_days(settle, cur.end, dc) / dc_days(cur.ref_start, cur.end, dc)
    return CompiledBond(
        isin=ts.isin, settle=settle, freq=f, coupon_rate=rate, cf=tuple(cf),
        pay_dates=tuple(cal.adjust(p.end, ts.bdc) for p in rem),
        w=w, ai=ai, current_coupon=coupon(cur, cur.start, cur.end),
    )
