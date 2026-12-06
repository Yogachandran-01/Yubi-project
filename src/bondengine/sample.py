"""Deterministic synthetic bond universe (seeded) used for the demo and benchmarks."""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from typing import List

from .calendars import BDC, add_months
from .compiled import compile_bond
from .daycount import DayCount
from .pricing import clean_price
from .schedule import TermSheet

FIELDS = ["isin", "coupon_rate", "frequency", "issue_date", "maturity_date",
          "day_count", "bdc", "market_clean_price"]
_DCS = [DayCount.THIRTY_360_US, DayCount.THIRTY_360_E, DayCount.ACT_360,
        DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_ACT_ICMA]


def generate_term_sheets(n: int, settle: date, seed: int = 42) -> List[TermSheet]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        issue = settle - timedelta(days=rng.randint(1, 3650))
        anchor = settle + timedelta(days=rng.randint(10, 40))
        mat = add_months(anchor, rng.randint(0, 30 * 12), eom=rng.random() < 0.5)
        coupon = 0.0 if rng.random() < 0.05 else round(rng.uniform(0.01, 0.10), 4)
        out.append(TermSheet(
            isin=f"XS{i:010d}", coupon_rate=coupon, frequency=rng.choice([1, 2, 2, 2, 4]),
            issue_date=issue, maturity=mat, day_count=rng.choice(_DCS),
            bdc=rng.choice(list(BDC)), eom=True))
    return out


def write_sample_csv(path: str, n: int, settle: date, seed: int = 42) -> None:
    rng = random.Random(seed + 1)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for ts in generate_term_sheets(n, settle, seed):
            cb = compile_bond(ts, settle)
            px = round(clean_price(cb, rng.uniform(0.02, 0.09)), 4)   # synthetic quote
            w.writerow([ts.isin, ts.coupon_rate, ts.frequency, ts.issue_date.isoformat(),
                        ts.maturity.isoformat(), ts.day_count.value, ts.bdc.value, px])
