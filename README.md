# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput pricing for fixed-rate and zero-coupon bonds: day-count conventions, business-day
adjustment, end-of-month and stub handling, clean/dirty price, accrued interest, YTM, duration, convexity, DV01,
price elasticity (sensitivity **and** order-book demand elasticity), curve bootstrap and z-spread. The engine is
validated against QuantLib. See `SUBMISSION.md` for the write-up.

## One-command run (builds and runs end-to-end on the sample data in ~20 s)

```bash
make docker-run      # pinned Docker image: demo + QuantLib validation + demand elasticity + benchmark
# or, without Docker (Python 3.12+, `pip install -r requirements.txt` first):
make run
```

`make test` runs the full automated suite (60 tests: unit, edge-case, invariant, property-based, QuantLib parity).
On Windows without `make`: set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"`), then run
`python -m bondengine demo|validate|demand|bench` and `python -m pytest`.

## Commands

| Command | What it does |
|---|---|
| `python -m bondengine demo` | price/YTM/risk for the sample universe, curve bootstrap, z-spread → `out/results.csv` |
| `python -m bondengine price --input my.csv --settle 2026-12-07` | same for your own bonds |
| `python -m bondengine validate` | max difference vs QuantLib per day count and metric (both yield conventions) |
| `python -m bondengine demand` | demand elasticity, clearing price and cut-off yield from an order book → `out/demand_curve.csv` |
| `python -m bondengine bench` | throughput and latency benchmark → `out/bench.json` |

`--discounting street|daycount` (demo, price, demand): *street* (default) discounts whole coupon periods (SIFMA);
*daycount* uses accumulated day-count fractions (ISDA / QuantLib; XIRR-like for ACT/365 corporates). They coincide for
ACT/ACT ICMA and differ slightly elsewhere; `validate` shows both against QuantLib.

## Execution flow

```
data/sample_bonds.csv ──► load_bonds (strict validation)
        │                    │
        │              TermSheet ──► build_periods (backward from maturity, EOM, stubs)
        │                    │
        │              compile_bond(settle, discounting) ──► CompiledBond (cash flows, accrued, exponents, adjusted pay dates)
        │                    │
        │              BondBatch (bucketed by cash-flow count, chunked)
        │                    │
        ├──► solve_ytm_batch ──► risk_table (clean, dirty, AI, D_mod, D_mac, convexity, DV01, elasticity) ──► out/results.csv
        ├──► data/sample_curve.csv ──► bootstrap_par_curve ──► z_spread
        ├──► data/golden_quantlib.csv ──► validate (engine vs QuantLib)
        └──► order book (yield bids) ──► demand curve Q(P) ──► elasticity, clearing price, cut-off yield
```

## Using your own data

CSV columns: `isin, coupon_rate (decimal), frequency (1|2|4|12), issue_date, maturity_date (ISO), day_count, bdc, market_clean_price`
- `day_count`: `30/360US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACTISDA`, `ACT/ACTICMA`
- `bdc`: `UNADJUSTED`, `FOLLOWING`, `MODFOLLOWING`, `PRECEDING`
- `coupon_rate = 0` gives a zero-coupon bond (compounded at `frequency`). Prices are per 100 face.

## Validation against QuantLib
`data/golden_quantlib.csv` holds QuantLib 1.44 reference values for 313 bonds: 13 hand-written archetypes of real-world
conventions (US Treasury, US corporate, Eurobond, Indian G-Sec, gilt-style, zero coupon, leap day, stubs...) plus 300 seeded
random bonds; for accrued interest, clean price from yield, modified duration, convexity, YTM from price and curve PV.
Coupons and yields are illustrative, not market quotes. To add your own quotes, append rows to the generator's
`ARCHETYPES` list and run `make golden` (needs `pip install -r requirements-dev.txt`; QuantLib is not needed otherwise).

## Conventions
`P_dirty(y) = Σ CF_j (1 + y/f)^-e_j`, `clean = dirty − accrued`. A coupon dated on the settlement date belongs to the seller.
Yield pricing uses unadjusted scheduled dates; curve pricing discounts business-day-adjusted payment dates (ACT/365F).
EOM rolls to the last *calendar* day (QuantLib's default treats the last *business* day as month-end; the reference
schedules use a null calendar to match). Price elasticity: `ε = −D_mod · y` (sensitivity) and `d ln Q / d ln P` (demand).

## Layout
```
src/bondengine/  daycount, calendars, schedule, compiled, pricing (scalar reference), batch (vectorised), solver,
                 curve, elasticity, demand, validate, io, sample, cli
tests/           day counts, schedules, pricing, property-based invariants, batch parity/concurrency, curve,
                 demand, QuantLib parity, CLI
data/            sample_bonds.csv, sample_curve.csv, golden_quantlib.csv
scripts/         gen_quantlib_golden.py (dev-only)
```
Dependencies are pinned in `requirements.txt` / `pyproject.toml`; the Docker base image is pinned to a patch version.
