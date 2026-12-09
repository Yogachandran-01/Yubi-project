"""Dev-only: generate data/golden_quantlib.csv with QuantLib as an independent reference.

    pip install -r requirements-dev.txt
    PYTHONPATH=src python scripts/gen_quantlib_golden.py

The committed CSV lets the test-suite and `python -m bondengine validate` check this engine against
QuantLib without QuantLib being installed. Bonds are (a) seeded random term sheets over all
conventions and (b) hand-written archetypes of real-world conventions (US Treasury, US corporate,
Eurobond, Indian G-Sec, gilt, zero coupon). Coupons/yields are illustrative, NOT market quotes."""
from __future__ import annotations

import csv
import os
import random
import sys
from datetime import date

import QuantLib as ql

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bondengine import BDC, DayCount, TermSheet  # noqa: E402
from bondengine.sample import generate_term_sheets  # noqa: E402
from bondengine.validate import CURVE_NODES as CURVE  # noqa: E402

SETTLE = date(2026, 12, 7)
# curve nodes: (days from settlement, continuously-compounded zero rate)

QD = lambda d: ql.Date(d.day, d.month, d.year)
BDC_QL = {BDC.UNADJUSTED: ql.Unadjusted, BDC.FOLLOWING: ql.Following,
          BDC.MOD_FOLLOWING: ql.ModifiedFollowing, BDC.PRECEDING: ql.Preceding}
DC_QL = {
    DayCount.THIRTY_360_US: lambda s: ql.Thirty360(ql.Thirty360.USA),
    DayCount.THIRTY_360_E: lambda s: ql.Thirty360(ql.Thirty360.European),
    DayCount.ACT_360: lambda s: ql.Actual360(),
    DayCount.ACT_365F: lambda s: ql.Actual365Fixed(),
    DayCount.ACT_ACT_ISDA: lambda s: ql.ActualActual(ql.ActualActual.ISDA),
    DayCount.ACT_ACT_ICMA: lambda s: ql.ActualActual(ql.ActualActual.ISMA, s),
}
D = date
ARCHETYPES = [  # (label, coupon, freq, issue, maturity, day count, bdc)
    ("US Treasury note", 0.0425, 2, D(2023, 11, 15), D(2033, 11, 15), DayCount.ACT_ACT_ICMA, BDC.UNADJUSTED),
    ("US Treasury bond 30y", 0.0450, 2, D(2022, 2, 15), D(2052, 2, 15), DayCount.ACT_ACT_ICMA, BDC.UNADJUSTED),
    ("US corporate IG", 0.0550, 2, D(2021, 3, 31), D(2036, 3, 31), DayCount.THIRTY_360_US, BDC.MOD_FOLLOWING),
    ("US corporate Feb-28 maturity", 0.0500, 4, D(2020, 2, 28), D(2035, 2, 28), DayCount.THIRTY_360_US, BDC.FOLLOWING),
    ("Eurobond annual", 0.0300, 1, D(2019, 6, 30), D(2034, 6, 30), DayCount.THIRTY_360_E, BDC.FOLLOWING),
    ("Indian G-Sec semi-annual", 0.0715, 2, D(2024, 4, 10), D(2034, 4, 10), DayCount.THIRTY_360_US, BDC.FOLLOWING),
    ("Indian corporate ACT/365", 0.0925, 1, D(2024, 8, 14), D(2029, 8, 14), DayCount.ACT_365F, BDC.FOLLOWING),
    ("UK gilt-style", 0.0400, 2, D(2023, 1, 22), D(2033, 7, 22), DayCount.ACT_ACT_ICMA, BDC.UNADJUSTED),
    ("Money-market style ACT/360", 0.0475, 4, D(2025, 5, 1), D(2030, 5, 1), DayCount.ACT_360, BDC.MOD_FOLLOWING),
    ("Zero coupon 10y", 0.0, 1, D(2026, 6, 15), D(2036, 6, 15), DayCount.ACT_ACT_ISDA, BDC.UNADJUSTED),
    ("Leap-day maturity", 0.0525, 2, D(2020, 2, 29), D(2032, 2, 29), DayCount.ACT_ACT_ISDA, BDC.UNADJUSTED),
    ("Short first stub", 0.0600, 2, D(2026, 8, 1), D(2031, 6, 15), DayCount.ACT_ACT_ICMA, BDC.UNADJUSTED),
    ("30/360 Aug-31 maturity", 0.0650, 2, D(2021, 8, 31), D(2031, 8, 31), DayCount.THIRTY_360_US, BDC.UNADJUSTED),
]


def build(ts: TermSheet, adjusted: bool):
    ql.Settings.instance().evaluationDate = QD(SETTLE)
    # NullCalendar for date generation: QuantLib's EOM rule otherwise means 'last BUSINESS day of the
    # month', whereas this engine (and ISDA) use the last CALENDAR day. Weekends only affect payment dates.
    sched = ql.Schedule(QD(ts.issue_date), QD(ts.maturity), ql.Period(12 // ts.frequency, ql.Months),
                        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, ts.eom)
    dc = DC_QL[ts.day_count](sched)
    pay_conv = BDC_QL[ts.bdc] if adjusted else ql.Unadjusted
    bond = ql.FixedRateBond(0, 100.0, sched, [ts.coupon_rate], dc, pay_conv, 100.0, QD(ts.issue_date),
                            ql.WeekendsOnly() if adjusted else ql.NullCalendar())
    return bond, dc


def curve_handle():
    dates = [QD(SETTLE)] + [QD(SETTLE) + d for d, _ in CURVE]
    zeros = [CURVE[0][1]] + [z for _, z in CURVE]
    c = ql.ZeroCurve(dates, zeros, ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous)
    return ql.YieldTermStructureHandle(c)


def main(out="data/golden_quantlib.csv", n_random=300):
    rng = random.Random(2026)
    handle = curve_handle()
    engine = ql.DiscountingBondEngine(handle)
    items = [(lbl, TermSheet(f"ARCH{i:02d}", c, f, i0, m, dc, b)) for i, (lbl, c, f, i0, m, dc, b)
             in enumerate(ARCHETYPES)]
    items += [("random", ts) for ts in generate_term_sheets(n_random, SETTLE, seed=11)]
    cols = ["id", "source", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count", "bdc",
            "settle", "yield", "ql_accrued", "ql_clean_from_yield", "ql_mod_duration", "ql_convexity",
            "ql_ytm_from_clean", "ql_curve_clean", "ql_remaining_coupons"]
    rows = skipped = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for label, ts in items:
            bond, dc = build(ts, adjusted=False)        # yield-based quantities: unadjusted dates
            bond_c, _ = build(ts, adjusted=True)        # curve PV: business-day-adjusted payments
            y = round(rng.uniform(0.02, 0.09), 4)
            f = ts.frequency
            sd = QD(SETTLE)
            clean = bond.cleanPrice(y, dc, ql.Compounded, f, sd)
            ytm = ql.BondFunctions.bondYield(bond, ql.BondPrice(clean, ql.BondPrice.Clean), dc, ql.Compounded, f, sd, 1e-14, 200)
            ir = ql.InterestRate(y, dc, ql.Compounded, f)
            bond_c.setPricingEngine(engine)
            n_cf = sum(1 for cf in bond_c.cashflows() if cf.date() > sd) - 1   # minus the redemption flow
            w.writerow([ts.isin, label, ts.coupon_rate, f, ts.issue_date, ts.maturity, ts.day_count.value,
                        ts.bdc.value, SETTLE, y, repr(bond.accruedAmount(sd)), repr(clean),
                        repr(ql.BondFunctions.duration(bond, ir, ql.Duration.Modified, sd)),
                        repr(ql.BondFunctions.convexity(bond, ir, sd)), repr(ytm),
                        repr(bond_c.cleanPrice()), n_cf])
            rows += 1
    print(f"wrote {rows} reference bonds -> {out} (QuantLib {ql.__version__})")


if __name__ == "__main__":
    main()
