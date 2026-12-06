"""Business-day calendars, adjustment conventions and calendar-month arithmetic."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum

from .daycount import days_in_month


class BDC(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MOD_FOLLOWING = "MODFOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class Calendar:
    """Weekends plus an explicit holiday set. Immutable => thread-safe."""
    holidays: frozenset = frozenset()

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BDC.PRECEDING:
            return self._roll(d, -1)
        fwd = self._roll(d, +1)
        if bdc is BDC.MOD_FOLLOWING and fwd.month != d.month:
            return self._roll(d, -1)
        return fwd

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d


def add_months(d: date, n: int, eom: bool = False) -> date:
    """d + n calendar months. With eom, a month-end anchor stays at month-end."""
    y, m0 = divmod(d.year * 12 + (d.month - 1) + n, 12)
    m = m0 + 1
    dim = days_in_month(y, m)
    if eom and d.day == days_in_month(d.year, d.month):
        return date(y, m, dim)
    return date(y, m, min(d.day, dim))
