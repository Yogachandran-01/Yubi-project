"""Command line: `demo` (end-to-end on sample data), `price` (your CSV), `bench`."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import time
from datetime import date

import numpy as np

from . import batch as B
from .compiled import compile_bond
from .curve import bootstrap_par_curve, z_spread
from .io import load_bonds, load_curve
from .pricing import clean_price, risk, solve_ytm

DEFAULT_SETTLE = date(2026, 12, 7)


def _price_universe(sheets, prices, settle):
    t0 = time.perf_counter()
    cbs = [compile_bond(ts, settle) for ts in sheets]
    t_compile = time.perf_counter() - t0
    batch = B.BondBatch.from_compiled(cbs)
    t0 = time.perf_counter()
    ytm = B.solve_ytm_batch(batch, np.array(prices))
    t_solve = time.perf_counter() - t0
    rt = B.risk_table(batch, ytm)
    return cbs, batch, ytm, rt, t_compile, t_solve


def cmd_price(args):
    settle = date.fromisoformat(args.settle)
    sheets, prices = load_bonds(args.input)
    cbs, batch, ytm, rt, _, _ = _price_universe(sheets, prices, settle)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cols = ["clean", "dirty", "ai", "mod_duration", "mac_duration", "convexity", "dv01", "elasticity"]
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["isin", "ytm"] + cols)
        for i, cb in enumerate(cbs):
            w.writerow([cb.isin, f"{ytm[i]:.10f}"] + [f"{rt[c][i]:.8f}" for c in cols])
    print(f"wrote {len(cbs)} rows -> {args.output}")


def cmd_demo(args):
    settle = date.fromisoformat(args.settle)
    sheets, prices = load_bonds(args.input)
    cbs, batch, ytm, rt, t_compile, t_solve = _price_universe(sheets, prices, settle)
    n = len(cbs)
    print(f"[1] {n} bonds compiled in {t_compile:.2f}s; batch YTM solve {t_solve*1e3:.1f} ms "
          f"({n/t_solve:,.0f} solves/s)")

    # Self-consistency of the solver against the quoted prices, and scalar parity.
    repriced = B.dirty_prices(batch, ytm) - batch.unsort(batch.ai)
    print(f"[2] price->yield->price max |err| = {np.max(np.abs(repriced - np.array(prices))):.2e}")
    sample = range(0, n, max(1, n // 200))
    par = max(abs(solve_ytm(cbs[i], prices[i]) - ytm[i]) for i in sample)
    print(f"[3] vectorised vs scalar YTM max |diff| (200-bond sample) = {par:.2e}")

    # Risk: second-order Taylor vs full revaluation for a +/-100bp parallel shift.
    shift = 0.01
    full_up = B.dirty_prices(batch, ytm + shift)
    full_dn = B.dirty_prices(batch, ytm - shift)
    P, D, C = rt["dirty"], rt["mod_duration"], rt["convexity"]
    approx_up = P * (1 - D * shift + 0.5 * C * shift**2)
    approx_dn = P * (1 + D * shift + 0.5 * C * shift**2)
    err = np.maximum(np.abs(approx_up - full_up), np.abs(approx_dn - full_dn)) / P
    print(f"[4] duration+convexity vs full reval (+/-100bp): median rel err {np.median(err):.2e}, "
          f"max {err.max():.2e}")

    # Curve pricing and z-spread.
    tenors, pars = load_curve(args.curve)
    curve = bootstrap_par_curve(tenors, pars, freq=2)
    k = min(n, args.zspread_n)
    t0 = time.perf_counter()
    zs = [z_spread(cbs[i], curve, prices[i]) for i in range(k)]
    print(f"[5] bootstrapped {len(curve.t)}-point curve; z-spread for {k} bonds in "
          f"{time.perf_counter()-t0:.2f}s (median {np.median(zs)*1e4:.1f} bp)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cmd_price(argparse.Namespace(input=args.input, settle=args.settle, output=args.output))


def _latency_percentiles(cbs, ys, reps=1):
    lat = []
    for cb, y in zip(cbs, ys):
        t0 = time.perf_counter()
        clean_price(cb, y)
        lat.append((time.perf_counter() - t0) * 1e6)
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    return q(0.50), q(0.95), q(0.99)


def cmd_bench(args):
    from .sample import generate_term_sheets
    settle = date.fromisoformat(args.settle)
    nb, ns = args.bonds, args.scenarios
    sheets = generate_term_sheets(nb, settle, seed=7)
    t0 = time.perf_counter()
    cbs = [compile_bond(ts, settle) for ts in sheets]
    t_compile = time.perf_counter() - t0
    batch = B.BondBatch.from_compiled(cbs)
    rng = np.random.default_rng(0)
    base = rng.uniform(0.02, 0.09, nb)
    shifts = np.linspace(-0.0250, 0.0250, ns)

    def run_kernel():
        for s in shifts:
            B.dirty_prices(batch, base + s)

    def run_naive():                      # scalar loop on the same inputs, 1 scenario
        from .pricing import dirty_price
        for cb, y in zip(cbs, base):
            dirty_price(cb, y)

    run_kernel()                          # warm-up
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        run_kernel()
        times.append(time.perf_counter() - t0)
    vals = nb * ns
    thr = [vals / t for t in times]
    naive = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        run_naive()
        naive.append(nb / (time.perf_counter() - t0))
    naive_rate = statistics.median(naive)

    prices = B.dirty_prices(batch, base) - batch.unsort(batch.ai)
    t0 = time.perf_counter()
    B.solve_ytm_batch(batch, prices)
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    B.risk_table(batch, base)
    t_risk = time.perf_counter() - t0
    p50, p95, p99 = _latency_percentiles(cbs[:5000], base[:5000])

    out = {
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "cpu": platform.processor() or platform.machine(), "cores_visible": os.cpu_count()},
        "workload": {"bonds": nb, "yield_scenarios": ns, "valuations": vals, "repeats": args.repeats},
        "compile_us_per_bond": t_compile / nb * 1e6,
        "kernel_valuations_per_sec_median": statistics.median(thr),
        "kernel_valuations_per_sec_min": min(thr),
        "kernel_valuations_per_sec_max": max(thr),
        "naive_scalar_valuations_per_sec": naive_rate,
        "speedup_vs_scalar": statistics.median(thr) / naive_rate,
        "batch_ytm_solves_per_sec": nb / t_solve,
        "batch_full_risk_per_sec": nb / t_risk,
        "scalar_price_latency_us": {"p50": p50, "p95": p95, "p99": p99},
    }
    print(json.dumps(out, indent=2))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bondengine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--input", default="data/sample_bonds.csv")
    d.add_argument("--curve", default="data/sample_curve.csv")
    d.add_argument("--settle", default=DEFAULT_SETTLE.isoformat())
    d.add_argument("--output", default="out/results.csv")
    d.add_argument("--zspread-n", type=int, default=300)
    d.set_defaults(fn=cmd_demo)
    p = sub.add_parser("price")
    p.add_argument("--input", required=True)
    p.add_argument("--settle", default=DEFAULT_SETTLE.isoformat())
    p.add_argument("--output", default="out/results.csv")
    p.set_defaults(fn=cmd_price)
    b = sub.add_parser("bench")
    b.add_argument("--settle", default=DEFAULT_SETTLE.isoformat())
    b.add_argument("--bonds", type=int, default=20_000)
    b.add_argument("--scenarios", type=int, default=50)
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--json", default="out/bench.json")
    b.set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
