"""
Reproducible head-to-head benchmark: pure-Python market_making.risk.aggregate_greeks
vs the C++-accelerated cpp_ext.bindings.aggregate_greeks_fast, across a range
of book sizes.

Run with:
    python3 -m examples.profile_greeks
"""

import time
import numpy as np
import matplotlib.pyplot as plt

from src.options.instrument import OptionInstrument
from src.options.vol_surface import SkewVolSurface
from src.market_making.risk import aggregate_greeks
from src.cpp_ext.bindings import aggregate_greeks_fast, GreeksAggregatorCache, HOT_PATH_AVAILABLE


def build_holdings(n_instruments, spot=100.0):
    surface = SkewVolSurface(atm_iv=0.28, skew_slope=-0.35, smile_curvature=0.25)
    holdings = []
    for i in range(n_instruments):
        strike = spot * (0.8 + 0.4 * i / n_instruments)
        right = "C" if i % 2 == 0 else "P"
        inst = OptionInstrument(id=f"I{i}", underlying="X", strike=strike, expiry=30 / 365, right=right)
        iv = surface.get_iv(strike, 30 / 365, spot)
        holdings.append((inst, 10, iv))
    return holdings


def time_call(fn, trials):
    fn()  # warmup (also triggers any one-time import/JIT-like costs)
    start = time.perf_counter()
    for _ in range(trials):
        fn()
    return (time.perf_counter() - start) / trials * 1e6  # microseconds


def main():
    print(f"C++ extension available: {HOT_PATH_AVAILABLE}")
    if not HOT_PATH_AVAILABLE:
        print("WARNING: running with the pure-Python fallback for BOTH columns — "
              "build the extension first (see src/cpp_ext/setup.py) for a real comparison.")

    sizes = [5, 10, 50, 100, 500, 1000, 5000, 10000]
    python_us, cpp_us, cached_us = [], [], []

    print(f"\n{'n':>7} {'Python (us)':>14} {'C++ no-cache (us)':>18} {'C++ cached (us)':>16} "
          f"{'speedup (cached)':>18}")
    for n in sizes:
        holdings = build_holdings(n)
        cache = GreeksAggregatorCache(initial_capacity=n)  # pre-sized: isolates steady-state reuse cost
        trials = 200 if n <= 500 else (20 if n <= 5000 else 5)

        py_time = time_call(lambda: aggregate_greeks(holdings, spot=100.0, r=0.02), trials)
        cpp_time = time_call(lambda: aggregate_greeks_fast(holdings, spot=100.0, r=0.02), trials)
        cached_time = time_call(lambda: cache.aggregate(holdings, spot=100.0, r=0.02), trials)

        python_us.append(py_time)
        cpp_us.append(cpp_time)
        cached_us.append(cached_time)
        print(f"{n:7d} {py_time:14.1f} {cpp_time:18.2f} {cached_time:16.2f} {py_time / cached_time:17.1f}x")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(sizes, python_us, "o-", label="Python (aggregate_greeks)")
    axes[0].plot(sizes, cpp_us, "o-", label="C++, no caching (aggregate_greeks_fast)")
    axes[0].plot(sizes, cached_us, "o-", label="C++, cached buffers (GreeksAggregatorCache)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Number of instruments in book")
    axes[0].set_ylabel("Time per call (microseconds)")
    axes[0].set_title("Per-call latency vs book size (log-log)")
    axes[0].legend(fontsize=8)
    axes[0].axvline(5, color="gray", linestyle="--", linewidth=0.8)
    axes[0].text(5, min(python_us), "  this project's\n  actual book size", fontsize=8, va="bottom")

    speedup_nocache = [p / c for p, c in zip(python_us, cpp_us)]
    speedup_cached = [p / c for p, c in zip(python_us, cached_us)]
    axes[1].plot(sizes, speedup_nocache, "o-", color="tab:orange", label="C++, no caching")
    axes[1].plot(sizes, speedup_cached, "o-", color="tab:green", label="C++, cached buffers")
    axes[1].axhline(1.0, color="gray", linewidth=0.8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of instruments in book")
    axes[1].set_ylabel("Speedup vs pure Python")
    axes[1].set_title("Caching recovers the win at small n\nwhere array-marshaling overhead used to dominate")
    axes[1].axvline(5, color="gray", linestyle="--", linewidth=0.8)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("results/greeks_benchmark.png", dpi=120)
    print("\nSaved results/greeks_benchmark.png")
    plt.show()


if __name__ == "__main__":
    main()
