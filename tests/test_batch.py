import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pytest

from bondengine import clean_price, compile_bond, dirty_price, risk, solve_ytm
from bondengine import batch as B
from bondengine.sample import generate_term_sheets

SETTLE = date(2026, 12, 7)


@pytest.fixture(scope="module")
def universe():
    cbs = [compile_bond(t, SETTLE) for t in generate_term_sheets(400, SETTLE, seed=3)]
    rng = np.random.default_rng(1)
    ys = rng.uniform(-0.005, 0.15, len(cbs))
    return cbs, ys, B.BondBatch.from_compiled(cbs)


def test_batch_prices_match_scalar_exactly_enough(universe):
    cbs, ys, batch = universe
    vec = B.dirty_prices(batch, ys)
    ref = np.array([dirty_price(cb, y) for cb, y in zip(cbs, ys)])
    assert np.max(np.abs(vec - ref)) < 1e-9


def test_batch_risk_matches_scalar(universe):
    cbs, ys, batch = universe
    t = B.risk_table(batch, ys)
    for i in range(0, len(cbs), 7):
        r = risk(cbs[i], ys[i])
        for k, v in [("clean", r.clean), ("mod_duration", r.mod_duration), ("convexity", r.convexity),
                     ("dv01", r.dv01), ("mac_duration", r.mac_duration), ("elasticity", r.elasticity)]:
            assert t[k][i] == pytest.approx(v, rel=1e-10, abs=1e-10)


def test_batch_ytm_matches_scalar_and_reprices(universe):
    cbs, ys, batch = universe
    px = np.array([clean_price(cb, y) for cb, y in zip(cbs, ys)])
    sol = B.solve_ytm_batch(batch, px)
    back = B.dirty_prices(batch, sol) - batch.unsort(batch.ai)
    assert np.max(np.abs(back - px)) < 1e-8
    for i in range(0, len(cbs), 11):
        assert sol[i] == pytest.approx(solve_ytm(cbs[i], px[i]), abs=1e-9)


def test_deterministic_bitwise_same_inputs(universe):
    _, ys, batch = universe
    a, b = B.dirty_prices(batch, ys), B.dirty_prices(batch, ys)
    assert a.tobytes() == b.tobytes()


def test_results_independent_of_chunk_size_and_input_order(universe):
    cbs, ys, batch = universe
    base = B.dirty_prices(batch, ys, chunk=20_000)
    for ch in (1, 7, 64):
        assert np.allclose(B.dirty_prices(batch, ys, chunk=ch), base, rtol=1e-12, atol=1e-12)
    perm = list(range(len(cbs)))
    random.Random(5).shuffle(perm)
    pb = B.BondBatch.from_compiled([cbs[i] for i in perm])
    shuffled = B.dirty_prices(pb, ys[perm])
    assert np.allclose(shuffled, base[perm], rtol=1e-12, atol=1e-12)


def test_thread_safety(universe):
    _, ys, batch = universe
    ref = B.dirty_prices(batch, ys)
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: B.dirty_prices(batch, ys), range(16)))
    assert all(np.array_equal(o, ref) for o in outs)


def test_solver_extreme_prices_and_errors(universe):
    cbs, _, batch = universe
    for level in (2.0, 60.0, 400.0):
        sol = B.solve_ytm_batch(batch, np.full(len(cbs), level))
        back = B.dirty_prices(batch, sol) - batch.unsort(batch.ai)
        assert np.max(np.abs(back - level)) < 1e-7
    with pytest.raises(ValueError):
        B.solve_ytm_batch(batch, np.full(len(cbs), -1000.0))
    with pytest.raises(ValueError):
        B.BondBatch.from_compiled([])


def test_batch_matches_scalar_in_daycount_mode():
    cbs = [compile_bond(t, SETTLE, discounting="daycount") for t in generate_term_sheets(300, SETTLE, seed=9)]
    ys = np.random.default_rng(2).uniform(0.0, 0.12, len(cbs))
    batch = B.BondBatch.from_compiled(cbs)
    vec = B.dirty_prices(batch, ys)
    assert np.max(np.abs(vec - np.array([dirty_price(cb, y) for cb, y in zip(cbs, ys)]))) < 1e-9
    px = vec - batch.unsort(batch.ai)
    sol = B.solve_ytm_batch(batch, px)
    assert np.max(np.abs(sol - ys)) < 1e-6
