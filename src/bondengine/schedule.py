"""Term sheet and coupon-schedule generation (backward from maturity)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List

from .calendars import BDC, add_months
from .daycount import DayCount

VALID_FREQ = (1, 2, 4, 12)


@dataclass(frozen=True)
class TermSheet:
    isin: str
    coupon_rate: float          # annual, decimal (0.065 = 6.5%); 0 => zero-coupon
    frequency: int              # coupons (and compounding periods) per year
    issue_date: date
    maturity: date
    day_count: DayCount = DayCount.THIRTY_360_US
    bdc: BDC = BDC.UNADJUSTED
    eom: bool = True            # end-of-month rule
    redemption: float = 100.0   # per 100 face

    def __post_init__(self):
        if self.frequency not in VALID_FREQ:
            raise ValueError(f"frequency must be one of {VALID_FREQ}")
        if not (0.0 <= self.coupon_rate < 1.0):
            raise ValueError("coupon_rate must be in [0, 1)")
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue_date")
        if self.redemption <= 0:
            raise ValueError("redemption must be positive")


@dataclass(frozen=True)
class Period:
    ref_start: date   # start of the *regular* period (quasi-coupon date for a stub)
    start: date       # accrual start (issue date for a short first stub)
    end: date         # scheduled (unadjusted) coupon date


def build_periods(ts: TermSheet) -> List[Period]:
    """Roll back from maturity in steps of 12/f months (each date computed from the
    maturity anchor, never iteratively, so Feb-28/29 never drifts). A short first
    stub arises when issue is not on the grid."""
    step = 12 // ts.frequency
    dates = [ts.maturity]
    k = 1
    while dates[-1] > ts.issue_date:
        dates.append(add_months(ts.maturity, -k * step, ts.eom))
        k += 1
    dates.reverse()                      # dates[0] <= issue_date
    periods = []
    for a, b in zip(dates[:-1], dates[1:]):
        periods.append(Period(ref_start=a, start=max(a, ts.issue_date), end=b))
    return periods
