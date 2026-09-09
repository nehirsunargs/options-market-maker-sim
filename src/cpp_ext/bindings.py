"""
Wrapper around the compiled greeks_hot_path C++ extension. Falls back to
a pure-Python implementation if the extension hasn't been built, so
nothing else in the project requires a C++ toolchain to run.

Usage:
    from src.cpp_ext.bindings import batch_greeks, HOT_PATH_AVAILABLE
    delta, gamma, vega, theta = batch_greeks(spots, strikes, expiries, sigmas, is_calls, r, q)
"""

import numpy as np

try:
    import greeks_hot_path as _native
    HOT_PATH_AVAILABLE = True
except ImportError:
    HOT_PATH_AVAILABLE = False

from ..options import black_scholes as _bs


def _batch_greeks_python_fallback(spot, strike, expiry, sigma, is_call, r, q=0.0):
    """Pure-Python fallback for batch_greeks. Loops black_scholes.greeks()
    over each instrument, same as risk.py's aggregate_greeks does."""
    n = len(spot)
    delta = np.empty(n)
    gamma = np.empty(n)
    vega = np.empty(n)
    theta = np.empty(n)
    for i in range(n):
        right = "C" if is_call[i] else "P"
        g = _bs.greeks(spot[i], strike[i], expiry[i], r, sigma[i], right, q)
        delta[i] = g["delta"]
        gamma[i] = g["gamma"]
        vega[i] = g["vega"]
        theta[i] = g["theta"]
    return delta, gamma, vega, theta


def batch_greeks(spot, strike, expiry, sigma, is_call, r, q=0.0):
    """
    spot, strike, expiry, sigma: array-like of floats, same length.
    is_call: array-like of bool, same length.
    r, q: scalars.

    Returns (delta, gamma, vega, theta) as numpy float arrays. Uses the
    compiled C++ extension if available, otherwise the pure-Python
    fallback. Results are identical either way, only speed differs.
    """
    spot = np.asarray(spot, dtype=np.float64)
    strike = np.asarray(strike, dtype=np.float64)
    expiry = np.asarray(expiry, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    is_call = np.asarray(is_call, dtype=bool)

    if HOT_PATH_AVAILABLE:
        return _native.batch_greeks(spot, strike, expiry, sigma, is_call, r, q)
    return _batch_greeks_python_fallback(spot, strike, expiry, sigma, is_call, r, q)


class GreeksAggregatorCache:
    """
    Same purpose as aggregate_greeks_fast, but for the case where the same
    aggregator is called repeatedly on roughly the same book, tick after
    tick, e.g. MarketSimulator.step().

    aggregate_greeks_fast rebuilds several Python lists and numpy arrays
    from scratch on every call. This class keeps persistent buffers
    across calls instead, writing directly into them by index and only
    reallocating (doubling capacity) when the book grows past what's
    currently allocated. Mutable fields like expiry, iv, and quantity are
    still read fresh every call since they legitimately change tick to
    tick; only the repeated allocation is avoided.
    """
    def __init__(self, initial_capacity: int = 16):
        self._capacity = max(1, initial_capacity)
        self._alloc(self._capacity)

    def _alloc(self, capacity):
        self._strikes = np.empty(capacity, dtype=np.float64)
        self._expiries = np.empty(capacity, dtype=np.float64)
        self._sigmas = np.empty(capacity, dtype=np.float64)
        self._is_calls = np.empty(capacity, dtype=bool)
        self._scales = np.empty(capacity, dtype=np.float64)
        self._spot_buf = np.empty(capacity, dtype=np.float64)

    def _ensure_capacity(self, n):
        if n > self._capacity:
            new_capacity = max(n, self._capacity * 2)
            self._alloc(new_capacity)
            self._capacity = new_capacity

    def aggregate(self, holdings, spot: float, r: float, q: float = 0.0) -> dict:
        self._ensure_capacity(len(holdings))
        strikes, expiries, sigmas = self._strikes, self._expiries, self._sigmas
        is_calls, scales = self._is_calls, self._scales

        n = 0
        for inst, qty, iv in holdings:
            if qty == 0 or inst.is_expired():
                continue
            strikes[n] = inst.strike
            expiries[n] = inst.expiry
            sigmas[n] = iv
            is_calls[n] = inst.is_call()
            scales[n] = qty * inst.multiplier
            n += 1

        if n == 0:
            return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

        spot_buf = self._spot_buf[:n]
        spot_buf.fill(spot)

        delta, gamma, vega, theta = batch_greeks(
            spot_buf, strikes[:n], expiries[:n], sigmas[:n], is_calls[:n], r, q
        )
        sc = scales[:n]
        return {
            "delta": float(np.dot(sc, delta)),
            "gamma": float(np.dot(sc, gamma)),
            "vega": float(np.dot(sc, vega)),
            "theta": float(np.dot(sc, theta)),
        }


def aggregate_greeks_fast(holdings, spot: float, r: float, q: float = 0.0):
    live = [(inst, qty, iv) for inst, qty, iv in holdings if qty != 0 and not inst.is_expired()]
    if not live:
        return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    spots = np.full(len(live), spot)
    strikes = np.array([inst.strike for inst, qty, iv in live])
    expiries = np.array([inst.expiry for inst, qty, iv in live])
    sigmas = np.array([iv for inst, qty, iv in live])
    is_calls = np.array([inst.is_call() for inst, qty, iv in live])
    scales = np.array([qty * inst.multiplier for inst, qty, iv in live])

    delta, gamma, vega, theta = batch_greeks(spots, strikes, expiries, sigmas, is_calls, r, q)

    return {
        "delta": float(np.sum(scales * delta)),
        "gamma": float(np.sum(scales * gamma)),
        "vega": float(np.sum(scales * vega)),
        "theta": float(np.sum(scales * theta)),
    }