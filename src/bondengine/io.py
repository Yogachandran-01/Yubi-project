"""CSV loading with strict validation (fail loudly on bad rows)."""
from __future__ import annotations

import csv
from datetime import date
from typing import List, Tuple

from .calendars import BDC
from .daycount import DayCount
from .schedule import TermSheet


def load_bonds(path: str) -> Tuple[List[TermSheet], List[float]]:
    sheets, prices = [], []
    with open(path, newline="") as fh:
        for ln, r in enumerate(csv.DictReader(fh), start=2):
            try:
                sheets.append(TermSheet(
                    isin=r["isin"], coupon_rate=float(r["coupon_rate"]),
                    frequency=int(r["frequency"]),
                    issue_date=date.fromisoformat(r["issue_date"]),
                    maturity=date.fromisoformat(r["maturity_date"]),
                    day_count=DayCount(r["day_count"]), bdc=BDC(r.get("bdc") or "UNADJUSTED")))
                prices.append(float(r["market_clean_price"]))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{ln}: {exc}") from exc
    return sheets, prices


def load_curve(path: str):
    t, p = [], []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            t.append(float(r["tenor_years"]))
            p.append(float(r["par_yield"]))
    return t, p
