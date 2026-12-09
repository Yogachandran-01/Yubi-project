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
from .validate import format_report
from .pricing import clean_price, risk, solve_ytm

DEFAULT_SETTLE = date(2026, 12, 7)


def _price_universe(sheets, prices, settle, discounting="street"):
    t0 = time.perf_counter()
    cbs = [compile_bond(ts, settle, discounting=discounting) for ts in sheets]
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
    cbs, batch, ytm, rt, _, _ = _price_universe(sheets, prices, settle, args.discounting)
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
    cbs, batch, ytm, rt, t_compile, t_solve = _price_universe(sheets, prices, settle, args.discounting)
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
    cmd_price(argparse.Namespace(input=args.input, settle=args.settle, output=args.output,
                                 discounting=args.discounting))


def _latency_percentiles(cbs, ys, reps=1):
    lat = []
    for cb, y in zip(cbs, ys):
        t0 = time.perf_counter()
        clean_price(cb, y)
        lat.append((time.perf_counter() - t0) * 1e6)
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    return q(0.50), q(0.95), q(0.99)


def cmd_validate(args):
    print(f"Validation against QuantLib reference ({args.golden})")
    for mode in ("daycount", "street"):
        print(format_report(args.golden, mode))
        print()


def cmd_demand(args):
    from .demand import analyze, generate_order_book
    settle = date.fromisoformat(args.settle)
    sheets, prices = load_bonds(args.input)
    if args.isin:
        i = next(k for k, t in enumerate(sheets) if t.isin == args.isin)
    elif args.index is not None:
        i = args.index
    else:                                   # default: first bond with >= 8y left, priced near par
        i = next((k for k, t in enumerate(sheets)
                  if (t.maturity - settle).days > 8 * 365 and 92 < prices[k] < 108), 0)
    cb = compile_bond(sheets[i], settle, discounting=args.discounting)
    ytm = solve_ytm(cb, prices[i])
    book = generate_order_book(cb, prices[i], eta=args.eta, seed=args.seed)
    a = analyze(cb, book, issue_size=args.issue_size)
    print(f"[demand] {cb.isin}: market clean {prices[i]:.4f}, YTM {ytm*100:.4f}%, {len(book)} bids "
          f"(synthetic book, true elasticity {-args.eta})")
    print(f"  fitted demand elasticity  {a.fit.elasticity:+.3f}  (std err {a.fit.std_err:.3f}, R2 {a.fit.r2:.4f})")
    q1, med, q3 = np.percentile(a.curve.arc_elasticity, [25, 50, 75])
    print(f"  arc elasticities (local)  median {med:+.2f}  IQR [{q1:+.2f}, {q3:+.2f}]  (noisy between adjacent levels)")
    print(f"  proceeds-max price        {a.max_proceeds_price:.4f}  (proceeds {a.max_proceeds:,.1f} per 100 face units)")
    print(f"  bid-to-cover              {a.bid_to_cover:.2f}x on issue size {args.issue_size:,.0f}")
    if a.clearing_price is not None:
        print(f"  clearing price {a.clearing_price:.4f} => cut-off yield {a.clearing_yield*100:.4f}%")
    else:
        print("  book undersubscribed: no price clears the issue")
    print(f"  +10% demand needs ~{a.yield_bp_for_10pct_more_demand:.1f} bp more yield")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clean_price", "cumulative_demand", "arc_elasticity_to_next_level"])
        for k, (pr, qq) in enumerate(zip(a.curve.prices, a.curve.quantity)):
            w.writerow([f"{pr:.6f}", f"{qq:.6f}",
                        f"{a.curve.arc_elasticity[k]:.6f}" if k < len(a.curve.arc_elasticity) else ""])
    print(f"  wrote demand curve -> {args.output}")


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
    d.add_argument("--discounting", choices=["street", "daycount"], default="street")
    d.set_defaults(fn=cmd_demo)
    p = sub.add_parser("price")
    p.add_argument("--input", required=True)
    p.add_argument("--settle", default=DEFAULT_SETTLE.isoformat())
    p.add_argument("--output", default="out/results.csv")
    p.add_argument("--discounting", choices=["street", "daycount"], default="street")
    p.set_defaults(fn=cmd_price)
    dm = sub.add_parser("demand", help="price elasticity of demand from an order book")
    dm.add_argument("--input", default="data/sample_bonds.csv")
    dm.add_argument("--settle", default=DEFAULT_SETTLE.isoformat())
    dm.add_argument("--index", type=int, default=None)
    dm.add_argument("--isin", default=None)
    dm.add_argument("--eta", type=float, default=8.0, help="true elasticity of the synthetic book")
    dm.add_argument("--issue-size", type=float, default=1000.0)
    dm.add_argument("--seed", type=int, default=0)
    dm.add_argument("--output", default="out/demand_curve.csv")
    dm.add_argument("--discounting", choices=["street", "daycount"], default="street")
    dm.set_defaults(fn=cmd_demand)
    v = sub.add_parser("validate", help="compare against the committed QuantLib reference values")
    v.add_argument("--golden", default="data/golden_quantlib.csv")
    v.set_defaults(fn=cmd_validate)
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
