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
    e: Tuple[float, ...]             # discount exponent (in compounding periods) of each cash flow
    w: float                         # first exponent = fraction of current period remaining
    ai: float                        # accrued interest per 100 face
    current_coupon: float


DISCOUNTING = ("street", "daycount")


def compile_bond(ts: TermSheet, settle: date, cal: Calendar = _DEFAULT_CAL,
                 discounting: str = "street") -> CompiledBond:
    """discounting="street": exponents are whole coupon periods, w + j (SIFMA / street).
    discounting="daycount": exponent of each cash flow = f x day-count year fraction, accumulated
    period by period (the ISDA / QuantLib yield convention). They coincide for regular
    ACT/ACT ICMA bonds and differ slightly elsewhere."""
    if discounting not in DISCOUNTING:
        raise ValueError(f"discounting must be one of {DISCOUNTING}")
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
    if discounting == "street":
        e = [w + j for j in range(len(rem))]
    else:
        # first exponent = (whole current period) - (already accrued part), as in ISDA/QuantLib;
        # differs from yf(settle, end) only where 30/360 day counts are not additive
        acc = f * (year_fraction(cur.start, cur.end, dc, cur.ref_start, cur.end, f)
                   - year_fraction(cur.start, settle, dc, cur.ref_start, cur.end, f))
        e = [acc]
        for p in rem[1:]:
            acc += f * year_fraction(p.start, p.end, dc, p.ref_start, p.end, f)
            e.append(acc)
    return CompiledBond(
        isin=ts.isin, settle=settle, freq=f, coupon_rate=rate, cf=tuple(cf), e=tuple(e),
        pay_dates=tuple(cal.adjust(p.end, ts.bdc) for p in rem),
        w=e[0], ai=ai, current_coupon=coupon(cur, cur.start, cur.end),
    )
