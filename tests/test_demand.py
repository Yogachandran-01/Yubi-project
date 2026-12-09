from datetime import date

import numpy as np
import pytest

from bondengine import DayCount, TermSheet, clean_price, compile_bond, risk, solve_ytm
from bondengine.demand import (analyze, build_demand_curve, generate_order_book,
                               yield_move_for_extra_demand)

D = date


@pytest.fixture(scope="module")
def cb():
    ts = TermSheet("DEM", 0.0675, 2, D(2024, 3, 15), D(2036, 3, 15), DayCount.THIRTY_360_US)
    return compile_bond(ts, D(2026, 12, 7))


def book_for(cb, eta=8.0, seed=1, noise=0.2):
    ref = clean_price(cb, 0.071)
    return ref, generate_order_book(cb, ref, eta=eta, seed=seed, noise=noise)


@pytest.mark.parametrize("eta", [1.5, 8.0, 25.0])
def test_fit_recovers_known_elasticity(cb, eta):
    ref, bids = book_for(cb, eta)
    a = analyze(cb, bids, issue_size=1000.0)
    assert abs(a.fit.elasticity + eta) < 4 * a.fit.std_err        # within 4 standard errors of the truth
    assert a.fit.r2 > 0.99 and a.fit.std_err > 0


def test_demand_curve_is_downward_sloping(cb):
    _, bids = book_for(cb)
    c = build_demand_curve(cb, bids)
    assert np.all(np.diff(c.prices) > 0) and np.all(np.diff(c.quantity) < 0)
    assert np.all(c.arc_elasticity < 0)


def test_bids_are_yields_and_higher_yield_means_lower_price(cb):
    ref, bids = book_for(cb)
    ys = [y for y, _ in bids]
    assert ys == sorted(ys, reverse=True)                       # ascending price <=> descending yield
    assert clean_price(cb, ys[0]) < ref < clean_price(cb, ys[-1])


def test_clearing_price_is_highest_price_covering_issue(cb):
    _, bids = book_for(cb)
    a = analyze(cb, bids, issue_size=1000.0)
    c = a.curve
    assert a.clearing_price is not None
    k = int(np.where(c.prices == a.clearing_price)[0][0])
    assert c.quantity[k] >= 1000.0
    assert k == len(c.prices) - 1 or c.quantity[k + 1] < 1000.0
    assert clean_price(cb, a.clearing_yield) == pytest.approx(a.clearing_price, abs=1e-8)
    assert a.bid_to_cover == pytest.approx(sum(q for _, q in bids) / 1000.0)


def test_undersubscribed_book_has_no_clearing_price(cb):
    _, bids = book_for(cb)
    a = analyze(cb, bids, issue_size=1e9)
    assert a.clearing_price is None and a.clearing_yield is None


def test_proceeds_max_matches_unit_elasticity_logic(cb):
    # elastic demand (|eps| > 1) => lowering price raises proceeds => proceeds peak at the lowest price
    _, bids = book_for(cb, eta=8.0, noise=0.0)
    a = analyze(cb, bids, issue_size=1000.0)
    assert a.max_proceeds_price == pytest.approx(a.curve.prices[0])
    # inelastic demand (|eps| < 1) => proceeds peak at the highest price
    _, bids = book_for(cb, eta=0.4, noise=0.0)
    a = analyze(cb, bids, issue_size=10.0)
    assert a.max_proceeds_price == pytest.approx(a.curve.prices[-1])


def test_yield_move_for_extra_demand_is_consistent_with_the_curve(cb):
    ref, bids = book_for(cb, eta=8.0)
    a = analyze(cb, bids, issue_size=1000.0)
    y0 = solve_ytm(cb, ref)
    dy = yield_move_for_extra_demand(a.fit.elasticity, risk(cb, y0).mod_duration, 0.05)
    assert dy > 0
    p1 = clean_price(cb, y0 + dy)
    uplift = (p1 / ref) ** a.fit.elasticity - 1.0               # demand predicted by the fitted curve
    assert uplift == pytest.approx(0.05, abs=0.005)


def test_deterministic_and_validation(cb):
    assert book_for(cb, seed=5)[1] == book_for(cb, seed=5)[1]
    assert book_for(cb, seed=5)[1] != book_for(cb, seed=6)[1]
    with pytest.raises(ValueError):
        build_demand_curve(cb, [(0.07, 1.0)] * 3)
    with pytest.raises(ValueError):
        build_demand_curve(cb, [(0.07, 1.0), (0.071, -1.0), (0.072, 1.0), (0.073, 1.0)])
    with pytest.raises(ValueError):
        analyze(cb, book_for(cb)[1], issue_size=0)
    with pytest.raises(ValueError):
        yield_move_for_extra_demand(0.5, 5.0, 0.1)
