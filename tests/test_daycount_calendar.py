from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from bondengine import BDC, Calendar, DayCount, add_months, year_fraction
from bondengine.daycount import days_30_360

D = date


def test_isda_actact_known_value():
    # ISDA 2006 definitions example: 61/365 + 121/366
    assert year_fraction(D(2003, 11, 1), D(2004, 5, 1), DayCount.ACT_ACT_ISDA) == pytest.approx(0.497724, abs=1e-6)


def test_30_360_variants_differ_on_feb_end():
    a, b = D(2007, 2, 28), D(2008, 2, 29)
    assert days_30_360(a, b, DayCount.THIRTY_360_US) == 360
    assert days_30_360(a, b, DayCount.THIRTY_360_E) == 361


def test_30_360_month_end_31():
    assert days_30_360(D(2007, 8, 31), D(2008, 2, 29), DayCount.THIRTY_360_US) == 179
    assert days_30_360(D(2007, 1, 15), D(2007, 1, 30), DayCount.THIRTY_360_US) == 15


def test_simple_actual_conventions():
    a, b = D(2024, 1, 1), D(2024, 7, 1)   # 182 days
    assert year_fraction(a, b, DayCount.ACT_360) == pytest.approx(182 / 360)
    assert year_fraction(a, b, DayCount.ACT_365F) == pytest.approx(182 / 365)
    assert year_fraction(a, b, DayCount.ACT_ACT_ISDA) == pytest.approx(182 / 366)


def test_icma_regular_period_is_exactly_one_over_f():
    s, e = D(2025, 3, 15), D(2025, 9, 15)
    assert year_fraction(s, e, DayCount.ACT_ACT_ICMA, s, e, 2) == pytest.approx(0.5, abs=1e-15)


def test_icma_requires_reference_period_and_order_enforced():
    with pytest.raises(ValueError):
        year_fraction(D(2025, 1, 1), D(2025, 2, 1), DayCount.ACT_ACT_ICMA)
    with pytest.raises(ValueError):
        year_fraction(D(2025, 2, 1), D(2025, 1, 1), DayCount.ACT_360)


@given(st.dates(D(1990, 1, 1), D(2060, 1, 1)), st.integers(0, 4000), st.integers(0, 4000),
       st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]))
def test_actual_conventions_are_additive(a, d1, d2, dc):
    b, c = a + timedelta(days=d1), a + timedelta(days=d1 + d2)
    assert year_fraction(a, c, dc) == pytest.approx(year_fraction(a, b, dc) + year_fraction(b, c, dc), abs=1e-12)


# ---- calendars -------------------------------------------------------------
def test_business_day_conventions():
    sat = D(2027, 7, 31)
    assert sat.weekday() == 5
    cal = Calendar()
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat
    assert cal.adjust(sat, BDC.FOLLOWING) == D(2027, 8, 2)
    assert cal.adjust(sat, BDC.MOD_FOLLOWING) == D(2027, 7, 30)   # would cross month -> preceding
    assert cal.adjust(sat, BDC.PRECEDING) == D(2027, 7, 30)


def test_holidays_respected():
    cal = Calendar(frozenset({D(2026, 12, 25), D(2026, 12, 28)}))   # Fri + Mon
    assert cal.adjust(D(2026, 12, 25), BDC.FOLLOWING) == D(2026, 12, 29)
    assert cal.adjust(D(2026, 12, 28), BDC.PRECEDING) == D(2026, 12, 24)


def test_add_months_eom_and_no_drift():
    assert add_months(D(2025, 2, 28), 6, eom=True) == D(2025, 8, 31)
    assert add_months(D(2025, 2, 28), 6, eom=False) == D(2025, 8, 28)
    assert add_months(D(2024, 8, 31), -6, eom=False) == D(2024, 2, 29)
    assert add_months(D(2023, 8, 31), -6, eom=False) == D(2023, 2, 28)
    assert add_months(D(2024, 8, 31), 6, eom=False) == D(2025, 2, 28)
