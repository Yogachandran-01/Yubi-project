# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput pricing for fixed-rate and zero-coupon bonds: day-count conventions, business-day
adjustment, end-of-month and stub handling, clean/dirty price, accrued interest, YTM, duration, convexity, DV01,
price elasticity, curve bootstrap and z-spread. See `SUBMISSION.md` for the write-up.

## One-command run (builds and runs end-to-end on the sample data in ~15 s)

```bash
make docker-run      # pinned Docker image: demo + throughput benchmark
# or, without Docker (Python 3.12, `pip install -r requirements.txt` first):
make run
```

`make test` runs the full automated suite (44 tests: unit, edge-case, invariant and Hypothesis property-based).

## Execution flow

```
data/sample_bonds.csv ──► load_bonds (strict validation)
        │                    │
        │              TermSheet ──► build_periods (backward from maturity, EOM, stubs)
        │                    │
        │              compile_bond(settle) ──► CompiledBond (cash flows, accrued, stub fraction w, adjusted pay dates)
        │                    │
        │              BondBatch (bucketed by cash-flow count, chunked)
        │                    │
        ├──► solve_ytm_batch ──► risk_table (clean, dirty, AI, D_mod, D_mac, convexity, DV01, elasticity) ──► out/results.csv
        └──► data/sample_curve.csv ──► bootstrap_par_curve ──► z_spread
```

## Using your own data

```bash
PYTHONPATH=src python3 -m bondengine price --input my_bonds.csv --settle 2026-12-07 --output out/results.csv
```

CSV columns: `isin, coupon_rate (decimal), frequency (1|2|4|12), issue_date, maturity_date (ISO), day_count, bdc, market_clean_price`
- `day_count`: `30/360US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACTISDA`, `ACT/ACTICMA`
- `bdc`: `UNADJUSTED`, `FOLLOWING`, `MODFOLLOWING`, `PRECEDING`
- `coupon_rate = 0` gives a zero-coupon bond (compounded at `frequency`). Prices are per 100 face.

## Conventions (street convention, periodic compounding at the coupon frequency)
`P_dirty(y) = Σ CF_j (1 + y/f)^-(w+j)`, `clean = dirty − accrued`. A coupon dated on the settlement date belongs to
the seller. Yield pricing uses unadjusted scheduled dates; curve pricing discounts business-day-adjusted payment dates
(ACT/365F). Price elasticity: `ε = −D_mod · y` (analytic) plus a log-log demand-elasticity estimator.

## Layout
```
src/bondengine/  daycount, calendars, schedule, compiled, pricing (scalar reference), batch (vectorised),
                 solver, curve, elasticity, io, sample, cli
tests/           day counts, schedules, pricing, property-based invariants, batch parity/concurrency, curve, CLI
data/            sample_bonds.csv (2,000 seeded synthetic bonds), sample_curve.csv
```
Dependencies are pinned in `requirements.txt` / `pyproject.toml`; the Docker base image is pinned to a patch version.
