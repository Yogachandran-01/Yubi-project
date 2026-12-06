from datetime import date, timedelta

from hypothesis import strategies as st

from bondengine import BDC, DayCount, TermSheet, compile_bond

REGULAR = [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_360_E]


@st.composite
def term_sheets(draw, dcs=tuple(DayCount), min_days=40):
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    issue = date.fromordinal(draw(st.integers(date(2000, 1, 1).toordinal(),
                                              date(2030, 12, 31).toordinal())))
    term = draw(st.integers(min_days, 365 * 30))
    return TermSheet(
        isin="H", coupon_rate=draw(st.floats(0.0, 0.12)), frequency=freq,
        issue_date=issue, maturity=issue + timedelta(days=term),
        day_count=draw(st.sampled_from(list(dcs))),
        bdc=draw(st.sampled_from(list(BDC))), eom=draw(st.booleans()))


@st.composite
def compiled_bonds(draw, dcs=tuple(DayCount)):
    ts = draw(term_sheets(dcs=dcs))
    span = (ts.maturity - ts.issue_date).days
    settle = ts.issue_date + timedelta(days=draw(st.integers(0, span - 1)))
    return ts, settle, compile_bond(ts, settle)
