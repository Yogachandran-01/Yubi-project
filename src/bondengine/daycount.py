"""Day-count conventions. Pure functions on datetime.date; no global state."""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum
from typing import Optional


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"      # NASD / bond basis, with Feb end-of-month rules
    THIRTY_360_E = "30E/360"        # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACTISDA"
    ACT_ACT_ICMA = "ACT/ACTICMA"    # needs the reference coupon period


_THIRTY = (DayCount.THIRTY_360_US, DayCount.THIRTY_360_E)


def days_in_month(y: int, m: int) -> int:
    return calendar.monthrange(y, m)[1]


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def days_30_360(d1: date, d2: date, conv: DayCount) -> int:
    dd1, dd2 = d1.day, d2.day
    if conv is DayCount.THIRTY_360_E:
        dd1, dd2 = min(dd1, 30), min(dd2, 30)
    else:  # ISDA 30U/360 (EOM)
        if _is_last_feb(d1) and _is_last_feb(d2):
            dd2 = 30
        if _is_last_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def dc_days(d1: date, d2: date, conv: DayCount) -> int:
    """Day count 'numerator' under the convention (30/360 days or actual days)."""
    if conv in _THIRTY:
        return days_30_360(d1, d2, conv)
    return (d2 - d1).days


def year_fraction(d1: date, d2: date, conv: DayCount,
                  ref_start: Optional[date] = None, ref_end: Optional[date] = None,
                  freq: Optional[int] = None) -> float:
    if d2 < d1:
        raise ValueError(f"d2 {d2} before d1 {d1}")
    if conv in _THIRTY or conv is DayCount.ACT_360:
        return dc_days(d1, d2, conv) / 360.0
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv is DayCount.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return (d2 - d1).days / (366.0 if calendar.isleap(d1.year) else 365.0)
        diy1 = 366.0 if calendar.isleap(d1.year) else 365.0
        diy2 = 366.0 if calendar.isleap(d2.year) else 365.0
        return ((date(d1.year + 1, 1, 1) - d1).days / diy1
                + (d2.year - d1.year - 1)
                + (d2 - date(d2.year, 1, 1)).days / diy2)
    if conv is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and freq")
        return (d2 - d1).days / (freq * (ref_end - ref_start).days)
    raise ValueError(f"unknown day count {conv}")
