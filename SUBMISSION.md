# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Yogachandran S
**Institution & Roll Identifier:** VIT | 23BCB0168
**GitHub Repository Link:** <PASTE-URL>
**Target Commit Hash:** <PASTE-SHA>

## 1. Problem Definition
Price fixed-rate and zero-coupon bonds deterministically and at high throughput from term-sheet conventions (day counts, business-day rules, end-of-month, stubs), yields, prices and curves. Outputs: clean/dirty price, accrued, YTM, duration, convexity, DV01, elasticity, z-spread. "Price elasticity of demand" is ambiguous; I implement (a) analytic yield-elasticity of price, ε = (dP/P)/(dy/y) = −D_mod·y, and (b) a log-log demand-elasticity estimator (OLS, standard error, R²).

## 2. Solution Approach
1. User supplies a CSV of term sheets + market clean prices, and a settlement date (`price`/`demo`).
2. Each term sheet is *compiled* once into remaining cash flows, accrued interest and the stub fraction `w`.
3. Compiled bonds are packed into a length-bucketed batch; YTM and risk are solved vectorised.
4. Curve pricing: par yields → bootstrapped zero curve → PV and z-spread.

Trade-offs: float64 hot path; Decimal and scalar references used only for parity testing. Yield pricing uses unadjusted scheduled dates (street convention); curve pricing uses business-day-adjusted payment dates. Scope is fixed/zero-coupon only (no FRN or callables): depth over breadth.

## 3. User Interface
CLI: `python -m bondengine {demo,price,bench}`; CSV in, CSV/JSON out; bad rows fail with `file:line`.

## 4. System Architecture & Technical Approach
Dirty price: P(y) = Σⱼ CFⱼ·(1+y/f)^−(w+j), clean = P − AI. Closed-form derivatives give D_mod = −P′/P, convexity = P″/P, Macaulay = D_mod·(1+y/f), DV01 = D_mod·P·10⁻⁴.
- **Schedules:** dates roll back from maturity (never iteratively), so no Feb drift; short first stubs use the regular reference period.
- **Day counts:** 30/360 US (ISDA EOM rules), 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA and ICMA.
- **Solver:** bracketed Newton with bisection fallback; price is monotone in y, so it always converges. Vectorised variant keeps a per-row bracket.
- **Kernel:** NumPy; matrices bucketed by length to limit padding; exponents precomputed and reused across scenarios; chunked for bounded memory.
- **Curve:** linear zero rates, flat extrapolation; Illinois root-finder for z-spread.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed (44 tests, Hypothesis property tests, derandomised in CI):
- price strictly decreasing in yield; price→yield→price round-trips (≤1e-8);
- clean + AI = dirty; 0 ≤ AI ≤ current coupon; par bond at its coupon yield prices at 100 on coupon dates;
- zero-coupon Macaulay duration = remaining maturity;
- analytic duration/convexity match finite differences;
- float engine matches a 60-digit Decimal reference (<1e-9), and the vector engine matches the scalar one;
- bit-identical results for identical inputs; chunk-size/order independent (≤1e-12); 8-thread parity (pure functions, immutable data).

Edge cases targeted: leap-day maturity, EOM, stubs, settlement on a coupon date (coupon goes to seller), one day to maturity, negative yields, yield ≤ −f, prices of 2–400, invalid inputs, and 30/360 quirks (a Feb-28 quarter is 88 days; Oct 30→31 is zero days).

## 6. Empirical Benchmarks
Environment: Windows, Intel 12-thread CPU (code runs single-threaded), Python 3.14.7, NumPy 2.5.4.
Workload: 20,000 synthetic bonds (seed 7, mixed day counts/frequencies, ≤30y) × 50 parallel yield shifts = 1,000,000 valuations; 5 repeats.
- Kernel: median **0.50M valuations/s** (min 0.499M, max 0.502M) vs 0.17M/s for a scalar Python loop: **3.0× faster**.
- Batch YTM solve: ~43k solves/s. Full risk table: ~307k bonds/s.
- Scalar single-bond price latency: p50 5.1 µs, p95 14.4 µs, p99 17.9 µs. Compile: ~204 µs/bond.

## 7. Trade-Offs & Scalability Limits
- Padded matrices trade memory (≈3×B×K×8 B) for vectorisation speed.
- **At 10×:** (1) compilation (Python date maths) dominates: 1M bonds ≈ 150 s. Fix: cache schedules by (maturity, frequency, day count), vectorise dates with `datetime64`, or use Rust. (2) The kernel is exp-bound at O(B·K). Fix: closed-form annuity for regular coupons (O(1) per bond), Numba/Rust, and process sharding. (3) Memory: stream chunks from Parquet.
- Numbers are single-core; no multiprocessing yet.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic, claude.ai) for code and tests; I reviewed and ran everything.
1. **NaN in the vector solver.** Padded zero cash flows × overflowed discount factors gave 0·∞ = NaN, so the bracket logic misclassified rows. Single-bond solves passed but the batch failed at price 400, isolating padding. Fix: cap the exponent at 700 so nothing becomes ∞.
2. **Wrong test assumptions.** The generated invariants "par at coupon date = 100" and "0 < w ≤ 1" failed on 30/360 US quirks. The engine matched the convention; I narrowed the tests and documented the quirks.
3. **Sample generator** produced maturities before settlement (crash); fixed by anchoring maturity to settlement.
