from datetime import date

import pytest

from bondengine import DayCount, TermSheet, add_months, compile_bond
from bondengine.schedule import build_periods
from hypothesis import given
from strategies import term_sheets

D = date


def ts(**kw):
    base = dict(isin="T", coupon_rate=0.06, frequency=2, issue_date=D(2020, 6, 15),
                maturity=D(2030, 6, 15))
    base.update(kw)
    return TermSheet(**base)


def test_regular_ten_year_semiannual():
    p = build_periods(ts())
    assert len(p) == 20 and p[-1].end == D(2030, 6, 15) and p[0].start == D(2020, 6, 15)
    assert all(a.end == b.start for a, b in zip(p[:-1], p[1:]))


def test_short_first_stub():
    p = build_periods(ts(issue_date=D(2020, 8, 1)))
    assert p[0].start == D(2020, 8, 1) and p[0].ref_start == D(2020, 6, 15)
    assert p[0].ref_start < p[0].start < p[0].end
    cb = compile_bond(ts(issue_date=D(2020, 8, 1)), D(2020, 8, 1))
    assert cb.cf[0] < cb.cf[1]                    # stub coupon is smaller than a full one
    assert cb.w < 1.0


def test_end_of_month_rule():
    p = build_periods(ts(issue_date=D(2025, 1, 1), maturity=D(2030, 2, 28), eom=True))
    assert all(x.end.day == (29 if x.end.month == 2 and x.end.year % 4 == 0 else
                             [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][x.end.month - 1]) for x in p)


def test_no_date_drift_from_february():
    p = build_periods(ts(issue_date=D(2020, 1, 1), maturity=D(2031, 8, 31), eom=False))
    for x in p:
        if x.end.month == 8:
            assert x.end.day == 31
    assert {x.end.day for x in p if x.end.month == 2} <= {28, 29}


def test_validation():
    with pytest.raises(ValueError):
        ts(frequency=3)
    with pytest.raises(ValueError):
        ts(coupon_rate=-0.01)
    with pytest.raises(ValueError):
        ts(maturity=D(2020, 6, 15))
    with pytest.raises(ValueError):
        ts(redemption=0)


@given(term_sheets())
def test_schedule_invariants(t):
    p = build_periods(t)
    assert p[-1].end == t.maturity
    assert p[0].start == t.issue_date and p[0].ref_start <= t.issue_date
    assert all(a.end == b.start for a, b in zip(p[:-1], p[1:]))
    assert all(x.start < x.end for x in p)
    assert all(x.ref_start <= x.start for x in p)
