import numpy as np
import pytest
from datetime import date

from bondengine import DayCount, TermSheet, compile_bond
from bondengine.curve import DiscountCurve, bootstrap_par_curve, dirty_from_curve, z_spread
from bondengine.elasticity import demand_elasticity, yield_elasticity
from bondengine.solver import SolverError, illinois, safe_newton


def test_bootstrap_reprices_par_instruments():
    tenors, pars = [0.5, 1, 2, 5, 10], [0.040, 0.041, 0.043, 0.046, 0.048]
    curve = bootstrap_par_curve(tenors, pars, freq=2)
    for n in (1, 2, 4, 10, 20):
        c = float(np.interp(n / 2, tenors, pars))
        pv = sum(c / 2 * curve.df(j / 2) for j in range(1, n + 1)) + curve.df(n / 2)
        assert pv == pytest.approx(1.0, abs=1e-12)


def test_curve_properties_and_validation():
    c = DiscountCurve([1, 2, 5], [0.03, 0.035, 0.04])
    assert c.df(0) == 1.0
    assert 0 < c.df(5) < c.df(2) < c.df(1) < 1
    assert c.zero(10) == 0.04 and c.zero(0.1) == 0.03            # flat extrapolation
    assert c.shifted(100).zero(2) == pytest.approx(0.045)
    with pytest.raises(ValueError):
        DiscountCurve([2, 1], [0.01, 0.02])
    with pytest.raises(ValueError):
        c.df(-1)
    with pytest.raises(ValueError):
        bootstrap_par_curve([1, 2], [0.05, 3.0], freq=1)         # absurd quotes -> DF <= 0


def test_z_spread_roundtrip_and_sign():
    curve = bootstrap_par_curve([1, 5, 10], [0.04, 0.045, 0.05], freq=2)
    ts = TermSheet("Z", 0.055, 2, date(2024, 1, 15), date(2034, 1, 15), DayCount.THIRTY_360_US)
    cb = compile_bond(ts, date(2026, 12, 7))
    for s in (-0.01, 0.0, 0.0123, 0.05):
        px = dirty_from_curve(cb, curve, s) - cb.ai
        assert z_spread(cb, curve, px) == pytest.approx(s, abs=1e-9)
    assert dirty_from_curve(cb, curve, 0.01) < dirty_from_curve(cb, curve, 0.0)


def test_solvers():
    assert safe_newton(lambda x: (4 - x * x, -2 * x), 0.0, 10.0, 9.0) == pytest.approx(2.0, abs=1e-10)
    assert illinois(lambda x: 1 - x ** 3, 0.0, 5.0) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(SolverError):
        illinois(lambda x: x * x + 1, -1, 1)


def test_elasticity():
    assert yield_elasticity(7.0, 0.05) == pytest.approx(-0.35)
    rng = np.random.default_rng(0)
    p = rng.uniform(90, 110, 200)
    q = 5e6 * p ** -1.7 * np.exp(rng.normal(0, 0.01, 200))
    fit = demand_elasticity(p, q)
    assert fit.elasticity == pytest.approx(-1.7, abs=0.15) and fit.r2 > 0.9 and fit.std_err > 0
    with pytest.raises(ValueError):
        demand_elasticity([1, 2], [1, 2])
    with pytest.raises(ValueError):
        demand_elasticity([1, 2, -3], [1, 2, 3])
