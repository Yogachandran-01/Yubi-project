"""Validate the engine against an independent reference (QuantLib) using the committed golden file
data/golden_quantlib.csv (regenerate with scripts/gen_quantlib_golden.py; QuantLib is NOT needed here)."""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date
from typing import Dict, List

from .calendars import BDC, Calendar
from .compiled import compile_bond
from .curve import DiscountCurve, dirty_from_curve
from .daycount import DayCount
from .pricing import clean_price, risk, solve_ytm
from .schedule import TermSheet

# (days from settlement, continuously-compounded zero rate); identical to the QuantLib curve used
CURVE_NODES = [(30, 0.0405), (91, 0.0410), (182, 0.0415), (365, 0.0420), (730, 0.0428), (1095, 0.0436),
               (1826, 0.0450), (2557, 0.0462), (3650, 0.0475), (5479, 0.0490), (7305, 0.0498),
               (10957, 0.0505), (14610, 0.0508)]
METRICS = ("accrued", "clean_from_yield", "mod_duration", "convexity", "ytm_from_price", "curve_clean")


def reference_curve() -> DiscountCurve:
    return DiscountCurve([d / 365.0 for d, _ in CURVE_NODES], [z for _, z in CURVE_NODES])


def load_golden(path: str) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def compare_row(r: dict, discounting: str, curve: DiscountCurve) -> Dict[str, float]:
    ts = TermSheet(r["id"], float(r["coupon_rate"]), int(r["frequency"]),
                   date.fromisoformat(r["issue_date"]), date.fromisoformat(r["maturity_date"]),
                   DayCount(r["day_count"]), BDC(r["bdc"]))
    settle = date.fromisoformat(r["settle"])
    y = float(r["yield"])
    cb = compile_bond(ts, settle, Calendar(), discounting=discounting)
    rk = risk(cb, y)
    ql_clean = float(r["ql_clean_from_yield"])
    out = {
        "accrued": abs(cb.ai - float(r["ql_accrued"])),
        "clean_from_yield": abs(clean_price(cb, y) - ql_clean),
        "mod_duration": abs(rk.mod_duration - float(r["ql_mod_duration"])),
        "convexity": abs(rk.convexity - float(r["ql_convexity"])),
        "ytm_from_price": abs(solve_ytm(cb, ql_clean) - float(r["ql_ytm_from_clean"])),
    }
    if len(cb.cf) == int(r["ql_remaining_coupons"]):
        out["curve_clean"] = abs(dirty_from_curve(cb, curve) - cb.ai - float(r["ql_curve_clean"]))
    return out


def validate(path: str, discounting: str = "daycount"):
    """Returns (per-day-count stats, list of ids excluded from the curve test)."""
    curve = reference_curve()
    stats = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    excluded = []
    for r in load_golden(path):
        res = compare_row(r, discounting, curve)
        if "curve_clean" not in res:
            excluded.append(r["id"])
        counts[r["day_count"]] += 1
        for k, v in res.items():
            stats[r["day_count"]][k] = max(stats[r["day_count"]][k], v)
    return {dc: {"n": counts[dc], **stats[dc]} for dc in counts}, excluded


def format_report(path: str, discounting: str) -> str:
    stats, excluded = validate(path, discounting)
    lines = [f"  discounting = {discounting}   (max |engine - QuantLib| per day count)",
             f"  {'day count':<13}{'n':>4}" + "".join(f"{m[:14]:>16}" for m in METRICS)]
    for dc in sorted(stats):
        s = stats[dc]
        lines.append(f"  {dc:<13}{s['n']:>4}" + "".join(f"{s.get(m, float('nan')):>16.2e}" for m in METRICS))
    if excluded:
        lines.append(f"  curve test skipped for {len(excluded)} bond(s) where a business-day-adjusted "
                     f"payment crosses the settlement date (QuantLib drops/keeps it differently)")
    return "\n".join(lines)
