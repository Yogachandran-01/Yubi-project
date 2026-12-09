import math
from datetime import date, timedelta
from decimal import Decimal, getcontext

import pytest
from hypothesis import assume, given, settings, strategies as st

from bondengine import (DayCount, TermSheet, clean_price, compile_bond, dirty_price,
                        risk, solve_ytm)
from bondengine.schedule import build_periods
from strategies import REGULAR, compiled_bonds, term_sheets

D = date


def bond(rate=0.06, f=2, issue=D(2020, 6, 15), mat=D(2030, 6, 15), dc=DayCount.THIRTY_360_US):
    return TermSheet("T", rate, f, issue, mat, dc)


def test_textbook_price_matches_closed_form():
    # 6% semi, 10y left, y=8%: independent annuity formula
    cb = compile_bond(bond(mat=D(2036, 6, 15)), D(2026, 6, 15))
    i, n = 0.04, 20
    closed = 3 * (1 - (1 + i) ** -n) / i + 100 * (1 + i) ** -n
    assert clean_price(cb, 0.08) == pytest.approx(closed, abs=1e-10)
    assert cb.ai == 0.0


def test_accrued_interest_midperiod():
    cb = compile_bond(bond(), D(2026, 9, 15))        # 3 of 6 months accrued (30/360)
    assert cb.ai == pytest.approx(1.5)
    assert cb.w == pytest.approx(0.5)
    assert dirty_price(cb, 0.06) - clean_price(cb, 0.06) == pytest.approx(1.5)


def test_zero_coupon_closed_form_and_macaulay():
    t = TermSheet("Z", 0.0, 1, D(2026, 1, 1), D(2036, 1, 1), DayCount.ACT_ACT_ISDA)
    cb = compile_bond(t, D(2026, 1, 1))
    assert clean_price(cb, 0.05) == pytest.approx(100 / 1.05 ** 10, abs=1e-10)
    r = risk(cb, 0.05)
    assert r.mac_duration == pytest.approx(10.0, abs=1e-12)     # = remaining maturity
    assert r.mod_duration == pytest.approx(10 / 1.05, abs=1e-12)


def test_coupon_on_settlement_date_goes_to_seller():
    t = bond()
    a = compile_bond(t, D(2026, 6, 14))
    b = compile_bond(t, D(2026, 6, 15))
    assert len(a.cf) == len(b.cf) + 1 and b.ai == 0.0


def test_one_day_before_maturity():
    cb = compile_bond(bond(), D(2030, 6, 14))
    assert len(cb.cf) == 1
    assert clean_price(cb, 0.05) == pytest.approx(103 / (1 + 0.025) ** cb.w - cb.ai, abs=1e-10)


def test_negative_yield_and_domain_errors():
    cb = compile_bond(bond(), D(2026, 6, 15))
    assert clean_price(cb, -0.01) > clean_price(cb, 0.0)
    with pytest.raises(ValueError):
        dirty_price(cb, -2.0)
    with pytest.raises(ValueError):
        solve_ytm(cb, -5.0)
    with pytest.raises(ValueError):
        compile_bond(bond(), D(2030, 6, 15))
    with pytest.raises(ValueError):
        compile_bond(bond(), D(2020, 1, 1))


def test_leap_day_maturity():
    t = TermSheet("L", 0.05, 2, D(2020, 2, 29), D(2032, 2, 29), DayCount.ACT_ACT_ICMA)
    cb = compile_bond(t, D(2026, 12, 7))
    y = solve_ytm(cb, 99.0)
    assert clean_price(cb, y) == pytest.approx(99.0, abs=1e-8)


def test_extreme_prices_solve():
    cb = compile_bond(bond(mat=D(2056, 6, 15)), D(2026, 6, 15))
    for px in (3.0, 40.0, 250.0):
        assert clean_price(cb, solve_ytm(cb, px)) == pytest.approx(px, abs=1e-8)


# ---------------- property-based invariants ----------------------------------
@settings(max_examples=150, deadline=None)
@given(compiled_bonds(), st.floats(-0.02, 0.30))
def test_price_yield_roundtrip(case, y):
    _, _, cb = case
    px = clean_price(cb, y)
    assume(px > 1e-6)
    y2 = solve_ytm(cb, px)
    assert clean_price(cb, y2) == pytest.approx(px, abs=1e-8)
    if risk(cb, y).mod_duration > 0.5:
        assert y2 == pytest.approx(y, abs=1e-8)


@settings(max_examples=150, deadline=None)
@given(compiled_bonds(), st.floats(-0.02, 0.30))
def test_price_strictly_decreasing_in_yield(case, y):
    _, _, cb = case
    assert dirty_price(cb, y) > dirty_price(cb, y + 1e-4)


@settings(max_examples=150, deadline=None)
@given(compiled_bonds(), st.floats(-0.01, 0.25))
def test_accrual_bounds_and_clean_dirty_identity(case, y):
    ts, settle, cb = case
    # w can be exactly 0 under 30/360 US (Oct-30 -> Oct-31 is a zero-day period): documented quirk
    assert 0.0 <= cb.w <= 1.0 + 1e-12
    assert -1e-12 <= cb.ai <= cb.current_coupon + 1e-9
    assert dirty_price(cb, y) - clean_price(cb, y) == pytest.approx(cb.ai, abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(compiled_bonds(), st.floats(0.0, 0.2))
def test_analytic_risk_matches_finite_differences(case, y):
    _, _, cb = case
    r, h = risk(cb, y), 1e-5
    p = lambda v: dirty_price(cb, v)
    d_fd = (p(y - h) - p(y + h)) / (2 * h * p(y))
    assert r.mod_duration == pytest.approx(d_fd, rel=1e-6, abs=1e-8)
    h2 = 5e-4
    c_fd = (p(y + h2) + p(y - h2) - 2 * p(y)) / (h2 * h2 * p(y))
    assert r.convexity == pytest.approx(c_fd, rel=2e-3, abs=5e-3)
    degenerate = cb.w == 0.0 and len(cb.cf) == 1          # zero-day 30/360 period: nothing to discount
    assert (r.convexity >= 0 and r.dv01 >= 0) if degenerate else (r.convexity > 0 and r.dv01 > 0)
    assert r.mac_duration == pytest.approx(r.mod_duration * (1 + y / cb.freq))
    assert r.elasticity == pytest.approx(-r.mod_duration * y)


@settings(max_examples=100, deadline=None)
@given(term_sheets(dcs=REGULAR), st.data())
def test_par_bond_at_coupon_date_prices_at_100(ts, data):
    assume(ts.maturity.day <= 27)   # 30/360 US treats Feb-28 coupon dates as month-end (88-day quarter): a convention quirk, not regular
    periods = build_periods(ts)
    assume(len(periods) >= 3)
    k = data.draw(st.integers(1, len(periods) - 2))
    settle = periods[k].end
    cb = compile_bond(ts, settle)
    assert cb.ai == 0.0
    assert clean_price(cb, ts.coupon_rate) == pytest.approx(100.0, abs=1e-8)


# ---------------- exact parity with a 60-digit Decimal reference --------------
@settings(max_examples=100, deadline=None)
@given(compiled_bonds(), st.floats(-0.01, 0.25), st.sampled_from(["street", "daycount"]))
def test_float_engine_matches_decimal_reference(case, y, mode):
    ts, settle, _ = case
    cb = compile_bond(ts, settle, discounting=mode)
    getcontext().prec = 60
    x = Decimal(1) + Decimal(y) / cb.freq
    ref = sum(Decimal(c) * x ** (-Decimal(e)) for e, c in zip(cb.e, cb.cf))
    assert abs(Decimal(dirty_price(cb, y)) - ref) < Decimal("1e-9")


@settings(max_examples=100, deadline=None)
@given(compiled_bonds(), st.floats(-0.02, 0.30))
def test_daycount_mode_roundtrip_and_monotone(case, y):
    ts, settle, _ = case
    cb = compile_bond(ts, settle, discounting="daycount")
    assert dirty_price(cb, y) > dirty_price(cb, y + 1e-4)
    px = clean_price(cb, y)
    assume(px > 1e-6)
    assert clean_price(cb, solve_ytm(cb, px)) == pytest.approx(px, abs=1e-8)


def test_both_conventions_agree_for_icma_and_differ_for_act360():
    icma = TermSheet("I", 0.05, 2, D(2020, 1, 15), D(2032, 1, 15), DayCount.ACT_ACT_ICMA)
    a360 = TermSheet("A", 0.05, 2, D(2020, 1, 15), D(2032, 1, 15), DayCount.ACT_360)
    s = D(2026, 12, 7)
    p = lambda t, m: clean_price(compile_bond(t, s, discounting=m), 0.06)
    assert p(icma, "street") == pytest.approx(p(icma, "daycount"), abs=1e-10)
    assert abs(p(a360, "street") - p(a360, "daycount")) > 0.05
    with pytest.raises(ValueError):
        compile_bond(icma, s, discounting="bogus")
