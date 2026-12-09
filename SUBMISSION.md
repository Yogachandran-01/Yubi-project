# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Yogachandran S
**Institution & Roll Identifier:** VIT | 23BCB0168
**GitHub Repository Link:** <PASTE-URL>
**Target Commit Hash:** <PASTE-SHA>

## 1. Problem Definition
Price fixed-rate and zero-coupon bonds deterministically and at high throughput from term-sheet conventions (day counts, business-day rules, end-of-month, stubs), yields, prices and curves. Outputs: clean/dirty price, accrued, YTM, duration, convexity, DV01, z-spread. "Price elasticity of demand" is ambiguous, so I implement both readings: (a) price sensitivity, ε = (dP/P)/(dy/y) = −D_mod·y; (b) true demand elasticity d ln Q/d ln P from an order book.

## 2. Solution Approach
1. User supplies term sheets + market prices (CSV) and a settlement date.
2. Each bond is *compiled* once into remaining cash flows, accrued interest and discount exponents.
3. Bonds are batched (bucketed by length); YTM and risk are solved vectorised.
4. Curve pricing: par yields → bootstrap → PV, z-spread.
5. `validate` checks everything against QuantLib; `demand` analyses an order book.

Trade-off: two yield conventions, selectable with `--discounting`. *street* (default): exponents are whole coupon periods (SIFMA). *daycount*: exponent = f × accumulated day-count fraction (ISDA/QuantLib; XIRR-like for ACT/365 corporates). Scope is fixed/zero-coupon only (no FRN or callables).

## 3. User Interface
CLI: `python -m bondengine {demo,price,validate,demand,bench}`; CSV in, CSV/JSON out; bad rows fail with `file:line`.

## 4. System Architecture & Technical Approach
P(y) = Σⱼ CFⱼ(1+y/f)^−eⱼ, clean = P − AI. Closed-form derivatives give D_mod, convexity, DV01.
- **Schedules:** dates roll back from maturity (never iteratively), so no Feb drift; short first stubs.
- **Day counts:** 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA and ICMA; four business-day rules.
- **Solver:** bracketed Newton with bisection fallback (price is monotone in y), so it always converges; vectorised per-row brackets.
- **Kernel:** NumPy; length-bucketed matrices, precomputed exponents, chunked memory.
- **Demand:** bids arrive as yields → engine prices → cumulative demand Q(P); log-log OLS gives ε with standard error; also arc elasticities, proceeds-maximising price, clearing price/cut-off yield, and Δy needed for +X% demand (= −ln(1+X)/(ε·D_mod)).

## 5. Invariants, Concurrency & Edge Conditions
60 tests (Hypothesis property-based, derandomised in CI):
- price strictly decreasing in yield; price→yield→price round-trips;
- clean + AI = dirty; par bond at coupon yield = 100; zero-coupon Macaulay duration = maturity;
- analytic risk = finite differences; float engine = 60-digit Decimal (<1e-9) in both conventions; vector = scalar;
- bit-identical repeat runs; chunk/order independent (≤1e-12); 8-thread parity (pure functions);
- demand fit recovers known elasticity; clearing price is the highest covering price.

Edge cases: leap-day maturity, EOM, stubs, settlement on a coupon date, one day to maturity, negative yields, yield ≤ −f, prices 2–400, undersubscribed books, 30/360 quirks (Feb-28 quarter = 88 days; Oct 30→31 = 0 days).

## 6. Empirical Benchmarks
**Independent validation (QuantLib 1.44):** 313 bonds (13 real-world convention archetypes, 300 seeded random) across six day counts and four business-day rules. In *daycount* mode, max |engine − QuantLib|: accrued 1e-14, clean price 6e-13, duration 1e-13, convexity 3e-12, YTM 1e-13, curve PV 6e-13. In *street* mode, ICMA, accrued and curve PV also match; yield-based prices differ by design elsewhere (≤1.65 per 100, ACT/360). Archetype coupons and yields are illustrative, not market quotes.

**Demand:** mean fitted elasticity over 200 seeded books: −1.500, −8.000, −25.001 (true 1.5, 8, 25).

**Throughput:** Windows, Intel 12-thread CPU (code runs single-threaded), Python 3.14.7, NumPy 2.5.4. Workload: 20,000 synthetic bonds × 50 parallel yield shifts = 1M valuations, 5 repeats.
- Kernel: median **0.50M valuations/s** (min 0.499M, max 0.502M) vs 0.17M/s for a scalar loop: **3.0×**.
- Batch YTM solve ~43k/s; full risk ~307k bonds/s; scalar price latency p50 5.1 µs, p99 17.9 µs; compile ~204 µs/bond.

## 7. Trade-Offs & Scalability Limits
- Padded matrices trade memory (≈3×B×K×8 B) for vectorisation speed.
- **At 10×:** (1) compilation (Python date maths) dominates. Fix: cache schedules by (maturity, frequency, day count), vectorise dates, or use Rust. (2) The kernel is exp-bound at O(B·K). Fix: closed-form annuity for regular coupons, Numba/Rust, process sharding. (3) Memory: stream chunks from Parquet.
- Order books are synthetic; real books need cleaning and censoring.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic, claude.ai) for code and tests; I reviewed and ran everything.
1. **NaN in the vector solver:** padded zeros × overflowed discount factors gave 0·∞ = NaN. Single-bond solves passed but the batch failed at price 400, isolating padding. Fix: cap the exponent.
2. **Wrong test assumptions:** generated invariants ("par = 100", "0 < w ≤ 1") failed on 30/360 quirks; I narrowed them.
3. **Biased synthetic order book:** noise on the top bid shifted the whole curve, giving −10.7 against a true −8.0 despite a tiny standard error. I moved noise onto the cumulative curve and verified unbiasedness over 200 seeds.
