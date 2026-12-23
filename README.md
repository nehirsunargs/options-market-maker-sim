# options-market-maker-sim

A Python simulator for market microstructure and trading strategies,
built around an event-driven limit order book (LOB): Poisson order
arrivals, price/time-priority matching, limit and market orders, partial
fills. On top of that matching engine sits a full options market-making
stack — pricing, quoting, delta hedging, risk aggregation, a SQLite
persistence layer, and P&L attribution — plus an optional C++-accelerated
pricing path for larger books.

The project can be used at two levels: as a plain stock LOB simulator
(`examples/run_strategies.py`), or as a multi-instrument options
market-making simulation (`examples/run_multi_asset_book.py` and
`examples/run_pnl_attribution.py`).

---

## Table of contents

1. [Architecture](#architecture)
2. [How it works](#how-it-works)
3. [Design choices](#design-choices)
4. [Empirical findings](#empirical-findings)
5. [The C++ pricing path](#the-c-pricing-path)
6. [Running it](#running-it)

---

## Architecture

```
lob-simulator/
├── examples/
│   ├── run_strategies.py            # stock-only LOB demo: Poisson flow, basic strategies
│   ├── run_option_mm.py             # Greeks sweep sanity check
│   ├── run_multi_asset_book.py      # multi-strike hedged options book, Greek time series
│   ├── run_pnl_attribution.py       # liquidity comparison, P&L decomposition, SQL queries
│   └── profile_greeks.py            # Python vs C++ Greek computation benchmark
├── results/                          # generated plots and the SQLite run log
├── src/
│   ├── order.py                      # Order dataclass
│   ├── order_book.py                 # OrderBook: matching engine, price/time priority
│   ├── generators.py                 # synthetic order flow (Poisson arrivals)
│   ├── simulator.py                  # single-book event loop
│   ├── visualize.py                  # mid-price / spread plotting
│   ├── strategies.py                 # execution strategies: market-taking, passive quoting,
│   │                                  # options market making, delta hedging, liquidity provision
│   ├── options/
│   │   ├── black_scholes.py          # pricing + Greeks + implied vol (pure Python, no scipy)
│   │   ├── instrument.py             # OptionInstrument dataclass
│   │   └── vol_surface.py            # FlatVolSurface, SkewVolSurface
│   ├── market_making/
│   │   └── risk.py                   # aggregate_greeks() — sums Greeks across a book
│   ├── multi_asset/
│   │   ├── universe.py               # one OrderBook per instrument (stock + each option)
│   │   └── market_simulator.py       # orchestrates quoting, hedging, and P&L on one clock
│   ├── persistence/
│   │   ├── schema.sql
│   │   └── db.py                     # SQLite logging + analytical queries
│   ├── analytics/
│   │   └── pnl_attribution.py        # decomposes realized P&L into gamma/theta/residual
│   └── cpp_ext/
│       ├── greeks_hot_path.cpp       # pybind11 batch Greeks (C++)
│       ├── setup.py                  # build script
│       └── bindings.py               # Python wrapper, pure-Python fallback, buffer cache
└── tests/                             # 101 tests, one file per module above
```

---

## How it works

### The order book
`OrderBook` maintains bids and asks as price levels, each a FIFO queue of
orders, matched by price/time priority. Limit orders that cross the
opposite side match immediately (possibly partially); anything left over
rests in the book. Market orders match against whatever's resting,
walking through price levels until filled or the book runs dry.
`generators.py` produces synthetic order flow (Poisson arrival times,
Gaussian price deviations around the current mid), and `simulator.py`
runs a single-book event loop driven by that flow — this is the original,
plain LOB simulator.

### Pricing options
`options/black_scholes.py` prices vanilla European calls and puts and
computes all five Greeks (delta, gamma, vega, theta, rho), plus an
implied-vol solver. It has no external dependencies — the standard normal
CDF/PDF are computed directly with `math.erf` rather than importing
scipy. `vol_surface.py` supplies the implied vol used at any given strike
and expiry: either a flat constant (`FlatVolSurface`) or a parametric
equity skew (`SkewVolSurface`) where out-of-the-money puts price in
higher volatility than out-of-the-money calls, matching the shape real
equity index options show.

### Quoting and hedging
`OptionMarketMaker` (in `strategies.py`) quotes a bid and ask around the
Black-Scholes theoretical price for one option, on that option's own
dedicated `OrderBook`. It skews its quotes based on current inventory —
short a position, it quotes higher to encourage buying back; long, it
quotes lower to encourage selling off — and tracks both its position and
the cash flow from every fill. `DeltaHedgeStrategy` converts a net delta
imbalance into a market order in the stock's order book.
`StockLiquidityProvider` is a simple two-sided quoter for the stock book
with no pricing model of its own — its only job is guaranteeing real
resting depth so hedge orders have something to trade against.

### Running a whole book
`multi_asset/universe.py` gives every instrument — the stock, and each
option — its own dedicated `OrderBook`, registered together as a
`Universe`. `multi_asset/market_simulator.py` orchestrates all of them on
one shared clock: each step, it simulates stock order flow, ages every
option's time to expiration, lets each market maker refresh its quotes
and synthetic takers cross them, sums Greeks across the whole book
(`market_making/risk.py`), and sizes a hedge trade off the result. It
tracks the stock position built up from hedging separately from option
Greeks, since a stock trade changes one and not the other, and combines
them into a single "net exposure" figure. It also computes total realized
P&L each step — mark-to-market value of every position, plus every cash
flow from every fill — as `wealth`.

### Persisting and analyzing a run
`persistence/db.py` logs every step's snapshot and every fill to SQLite,
with a schema (`snapshots`, `inventory`, `fills`) normalized so it scales
to any book size without changing. It includes two queries built on SQL
window functions: a running drawdown on `wealth`, and the window of
highest average absolute gamma exposure — the kind of question a risk
desk would actually ask a persisted run, not just a row dump.

`analytics/pnl_attribution.py` decomposes the realized `wealth` series
into the classical delta-hedged approximation, `0.5 · Gamma · dS² + Theta
· dt`, against the actual mark-to-market P&L. Whatever's left over —
`actual − predicted` — is the residual: for a real market maker this
captures bid-ask spread income and any hedging slippage, neither of which
the classical formula accounts for.

### Accelerating the pricing path
`cpp_ext/` contains a C++ port of the batch Greek computation
(`greeks_hot_path.cpp`, built via pybind11) alongside a pure-Python
fallback and an optional buffer-caching layer
(`GreeksAggregatorCache`) that avoids reallocating arrays on every call.
`bindings.py` picks whichever is available automatically, so the project
runs with or without a C++ toolchain — see [The C++ pricing
path](#the-c-pricing-path) for what this actually buys you.

---

## Design choices

- **One `OrderBook` per instrument**, rather than one shared book with an
  instrument-id field on every order. Which instrument a market maker or
  hedger is trading is implicit in which book it's pointed at — this
  keeps the original `Order`/`OrderBook` matching engine completely
  generic; it has no idea it's pricing options at all.
- **Option Greeks and stock position are tracked separately, and
  combined explicitly.** `aggregate_greeks` sums Greeks across option
  positions only. Buying or selling stock to hedge never appears in that
  number — it's tracked as its own `stock_position`, and "is the book
  actually hedged" is answered by `net_exposure = option_delta +
  stock_position`, computed on purpose rather than assumed.
- **Realized P&L (`wealth`) is mark-to-market value plus every
  accumulated cash flow, starting from zero.** This is what makes bid-ask
  spread income visible at all — inferring P&L from Greek changes alone
  can't capture it, since spread income comes from the price you actually
  traded at relative to theoretical value, not from any Greek.
- **The C++ extension is optional.** `cpp_ext/bindings.py`
  imports the compiled extension if it exists and falls back to a
  pure-Python loop otherwise, so the whole project — including every
  test — runs on a machine with no C++ toolchain at all, just slower.
- **The buffer cache is a separate function, not a replacement for the
  plain accelerated path.** Reusing persistent numpy buffers across calls
  only pays off when the same object is called repeatedly on a
  similarly-sized book; for a one-off call it's pure overhead. Keeping
  both lets the caller pick based on how it's actually being used.

---

## Empirical findings

**Thin stock liquidity turned spread income into slippage cost.** Running
P&L attribution on a 5-strike book with only random order flow providing
stock-side liquidity produced a large negative residual — realized P&L
was far worse than the classical formula predicts, because
`DeltaHedgeStrategy`'s market orders often couldn't fill completely
against thin resting depth, leaving the book chronically under-hedged.
Adding `StockLiquidityProvider`, refreshed every step right before the
hedge fires, fixed this directly:

| | Without liquidity provider | With liquidity provider |
|---|---:|---:|
| Actual total P&L | −4,652.28 | +15.15 |
| Predicted (Γ+Θ) | −549.71 | −589.71 |
| Gamma component | 464.31 | 0.00 |
| Theta component | −1,014.02 | −589.71 |
| Residual | −4,102.57 | +604.86 |
| Worst drawdown | −5,067.73 | −515.53 |

With the hedge filling completely every step, the book stays genuinely
delta-neutral — there's no leftover delta exposure for stock moves to act
on, which is why the gamma component drops to zero. All of the realized
edge comes from the bid-ask spread captured on fills, which is what a
well-hedged market maker's P&L composition should actually look like.

**Delta hedging typically reduces exposure by around 95%, not to zero.**
In an earlier run (5 strikes, calls and puts), unhedged option delta
peaked at 1,482.20 while post-hedge net exposure peaked at −66.80. This
is the expected result of discrete-time hedging with real bid-ask
spreads and finite liquidity, not a flaw to chase away — it's part of why
the residual in the P&L attribution above is worth looking at in the
first place.

**The straddle pricing formula matches the textbook rule of thumb almost
exactly.** For a stock at 100 with 30% implied vol and 30 days to
expiration, the priced ATM straddle came to $6.93, against $6.94 from the
back-of-envelope estimate `0.8 · S · σ · √T` — a useful sanity check that
the Black-Scholes implementation is behaving as expected.

---

## The C++ pricing path

Profiling `aggregate_greeks` at the project's actual book size (5
instruments) showed it costs about 11 microseconds total per call — not
a bottleneck for a simulator that ticks once per simulated trading day.
Under 20% of that time is the actual math (`erf`, `exp`, `sqrt`); the
rest is Python interpreter overhead — dict allocation for the return
value, and re-parsing an option's `right` string into a boolean on every
call. The C++ path exists less because this simulator specifically needs
it and more because the same code, at a larger book (a cross-sectional
book across hundreds of names) or a much higher tick frequency, would
become one — it's a demonstration of the optimization, done properly and
measured honestly, rather than a fix for a problem this project actually
has today.

**Correctness.** `greeks_hot_path.cpp` mirrors `black_scholes.py`'s math
exactly. Checked against the pure-Python implementation across 2,000
randomized inputs spanning strikes, expiries, vols, rates, and both
calls and puts: maximum absolute error was 0.0 for delta, 1.4e-17 for
gamma, 1.4e-14 for vega, 2.8e-14 for theta — floating-point noise, not a
real discrepancy.

**The naive benchmark.** Timing the raw C++ function alone, with input
arrays already built as numpy arrays outside the timed loop:

| n instruments | Python (μs) | C++ (μs) | Speedup |
|---:|---:|---:|---:|
| 5 | 11.3 | 2.85 | 4.0× |
| 50 | 104.9 | 5.15 | 20.4× |
| 500 | 1,032.3 | 28.79 | 35.9× |
| 5,000 | 9,567.0 | 272.24 | 35.1× |
| 50,000 | 96,430.9 | 2,733.85 | 35.3× |

**The realistic benchmark.** The full call, including building those
arrays from live `OptionInstrument` objects via list comprehension every
time — exactly what a real caller does:

| n instruments | Python (μs) | C++, no cache (μs) | Speedup |
|---:|---:|---:|---:|
| 5 | 9.3 | 17.71 | 0.5× (slower) |
| 10 | 18.2 | 20.25 | 0.9× |
| 50 | 89.0 | 37.67 | 2.4× |
| 500 | 913.6 | 221.42 | 4.1× |
| 10,000 | 17,919.7 | 4,693.11 | 3.8× |

The gap between these two tables is the real result: array marshaling,
not the underlying math, consumed almost all of the raw speedup once
realistic Python-object-to-array conversion is included, and at the
project's actual book size, the naive "optimized" version was slower
than pure Python.

**After buffer caching.** `GreeksAggregatorCache` keeps persistent numpy
buffers across calls and fills them in one Python pass instead of five
separate list comprehensions:

| n instruments | Python (μs) | C++ no-cache (μs) | C++ cached (μs) | Speedup (cached) |
|---:|---:|---:|---:|---:|
| 5 | 9.0 | 17.81 | 8.46 | 1.1× |
| 10 | 19.6 | 22.95 | 11.70 | 1.7× |
| 50 | 97.9 | 39.23 | 28.42 | 3.4× |
| 500 | 931.9 | 231.50 | 246.59 | 3.8× |
| 5,000 | 9,263.1 | 2,250.52 | 2,422.18 | 3.8× |
| 10,000 | 20,587.9 | 5,176.36 | 5,167.56 | 4.0× |

Caching resolves the small-n inefficiency: at 5 instruments, performance improves from 0.5x (slower than plain Python) to 1.1x, and at 50 instruments, from 2.4x to 3.4x. Between roughly 500 and 5,000 instruments, though, the cached version becomes marginally slower than the uncached one. The manual Python loop used to populate the buffers carries its own per-element overhead, and at larger sizes that overhead outweighs the allocation cost it saves relative to NumPy's vectorized list-comprehension-to-array approach. Caching provides a clear benefit at the scale this project operates at, but it is not a universal improvement, since at much larger book sizes it introduces a small regression.

---

## Running it

```bash
# install dependencies
pip install pytest matplotlib numpy pandas pybind11 --break-system-packages

# run the test suite (101 tests)
python3 -m pytest tests/ -v

# build the C++ extension (optional — everything works without it, just slower)
cd src/cpp_ext && python3 setup.py build_ext --inplace && cd ../..

# plain stock LOB demo
python3 -m examples.run_strategies

# sanity-check option pricing with a Greeks sweep plot
python3 -m examples.run_option_mm

# run a full multi-strike hedged options book and plot Greek time series
python3 -m examples.run_multi_asset_book

# compare P&L with and without a stock liquidity provider, log to SQLite, run analytical queries
python3 -m examples.run_pnl_attribution

# benchmark Python vs C++ vs cached-C++ Greek computation
python3 -m examples.profile_greeks
```
