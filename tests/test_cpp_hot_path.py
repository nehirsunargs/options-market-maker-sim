import numpy as np
import pytest

from src.options.instrument import OptionInstrument
from src.options import black_scholes as bs
from src.market_making.risk import aggregate_greeks
from src.cpp_ext.bindings import batch_greeks, aggregate_greeks_fast, HOT_PATH_AVAILABLE


def test_hot_path_extension_is_built():
    assert HOT_PATH_AVAILABLE, "greeks_hot_path C++ extension not built — see src/cpp_ext/setup.py"


def test_batch_greeks_matches_scalar_black_scholes_across_random_cases():
    rng = np.random.default_rng(42)
    n = 500
    spot = np.full(n, 100.0)
    strike = rng.uniform(60, 150, n)
    expiry = rng.uniform(0.005, 3.0, n)
    sigma = rng.uniform(0.03, 1.2, n)
    is_call = rng.choice([True, False], n)
    r, q = 0.025, 0.01

    delta, gamma, vega, theta = batch_greeks(spot, strike, expiry, sigma, is_call, r, q)

    for i in range(n):
        right = "C" if is_call[i] else "P"
        expected = bs.greeks(spot[i], strike[i], expiry[i], r, sigma[i], right, q)
        assert delta[i] == pytest.approx(expected["delta"], abs=1e-8)
        assert gamma[i] == pytest.approx(expected["gamma"], abs=1e-8)
        assert vega[i] == pytest.approx(expected["vega"], abs=1e-6)
        assert theta[i] == pytest.approx(expected["theta"], abs=1e-6)


def test_batch_greeks_handles_expired_options():
    spot = np.array([110.0, 90.0, 110.0, 90.0])
    strike = np.array([100.0, 100.0, 100.0, 100.0])
    expiry = np.array([0.0, 0.0, 0.0, 0.0])
    sigma = np.array([0.3, 0.3, 0.3, 0.3])
    is_call = np.array([True, True, False, False])

    delta, gamma, vega, theta = batch_greeks(spot, strike, expiry, sigma, is_call, 0.02, 0.0)

    assert delta[0] == 1.0   # deep ITM call, expired -> delta = 1
    assert delta[1] == 0.0   # OTM call, expired -> delta = 0
    assert delta[2] == 0.0   # OTM put, expired -> delta = 0
    assert delta[3] == -1.0  # deep ITM put, expired -> delta = -1
    assert all(gamma == 0.0) and all(vega == 0.0) and all(theta == 0.0)


def test_batch_greeks_rejects_mismatched_array_lengths():
    with pytest.raises(Exception):
        batch_greeks(
            spot=np.array([100.0, 100.0]),
            strike=np.array([100.0]),   # wrong length
            expiry=np.array([0.1, 0.1]),
            sigma=np.array([0.3, 0.3]),
            is_call=np.array([True, True]),
            r=0.02,
        )


# ---------- aggregate_greeks_fast parity with the original ----------

def make_instrument(iid, strike=100.0, expiry=30 / 365, right="C", multiplier=100):
    return OptionInstrument(id=iid, underlying="TEST", strike=strike, expiry=expiry, right=right, multiplier=multiplier)


def test_aggregate_greeks_fast_matches_original_on_mixed_book():
    spot, r, q = 100.0, 0.02, 0.0
    holdings = [
        (make_instrument("C90", strike=90, right="C"), 5, 0.32),
        (make_instrument("P100", strike=100, right="P"), -8, 0.28),
        (make_instrument("C110", strike=110, right="C"), 12, 0.25),
        (make_instrument("P120", strike=120, right="P"), -3, 0.40),
    ]

    original = aggregate_greeks(holdings, spot, r)
    fast = aggregate_greeks_fast(holdings, spot, r, q)

    for key in ("delta", "gamma", "vega", "theta"):
        assert fast[key] == pytest.approx(original[key], rel=1e-6, abs=1e-6)


def test_aggregate_greeks_fast_skips_zero_quantity_and_expired():
    spot, r = 100.0, 0.02
    live = make_instrument("LIVE")
    expired = make_instrument("EXPIRED", expiry=0.0)
    holdings = [(live, 0, 0.3), (expired, 10, 0.3)]

    result = aggregate_greeks_fast(holdings, spot, r)
    assert result == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


def test_aggregate_greeks_fast_empty_holdings():
    result = aggregate_greeks_fast([], spot=100.0, r=0.02)
    assert result == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


def test_aggregate_greeks_fast_matches_original_on_larger_random_book():
    rng = np.random.default_rng(7)
    n = 200
    spot, r, q = 100.0, 0.03, 0.0
    holdings = []
    for i in range(n):
        strike = float(rng.uniform(70, 130))
        right = "C" if i % 2 == 0 else "P"
        qty = int(rng.integers(-20, 20))
        iv = float(rng.uniform(0.15, 0.6))
        holdings.append((make_instrument(f"I{i}", strike=strike, right=right), qty, iv))

    original = aggregate_greeks(holdings, spot, r)
    fast = aggregate_greeks_fast(holdings, spot, r, q)

    for key in ("delta", "gamma", "vega", "theta"):
        assert fast[key] == pytest.approx(original[key], rel=1e-5, abs=1e-3)


# ---------- GreeksAggregatorCache ----------

from src.cpp_ext.bindings import GreeksAggregatorCache


def test_cache_matches_aggregate_greeks_on_first_call():
    holdings = [
        (make_instrument("C90", strike=90, right="C"), 5, 0.32),
        (make_instrument("P100", strike=100, right="P"), -8, 0.28),
    ]
    cache = GreeksAggregatorCache(initial_capacity=4)
    result = cache.aggregate(holdings, spot=100.0, r=0.02)
    expected = aggregate_greeks(holdings, spot=100.0, r=0.02)
    for key in ("delta", "gamma", "vega", "theta"):
        assert result[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-6)


def test_cache_grows_capacity_when_book_exceeds_it():
    cache = GreeksAggregatorCache(initial_capacity=2)
    holdings = [(make_instrument(f"I{i}", strike=90 + i, right="C"), 5, 0.3) for i in range(10)]

    result = cache.aggregate(holdings, spot=100.0, r=0.02)
    assert cache._capacity >= 10
    expected = aggregate_greeks(holdings, spot=100.0, r=0.02)
    for key in ("delta", "gamma", "vega", "theta"):
        assert result[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-6)


def test_cache_gives_correct_results_across_repeated_calls_with_changing_book():
    cache = GreeksAggregatorCache(initial_capacity=8)
    inst_a = make_instrument("A", strike=95, right="C", expiry=10 / 365)
    inst_b = make_instrument("B", strike=105, right="P", expiry=10 / 365)
    inst_c = make_instrument("C", strike=100, right="C", expiry=10 / 365)

    # call 1: all three live
    holdings1 = [(inst_a, 5, 0.3), (inst_b, -3, 0.25), (inst_c, 8, 0.35)]
    result1 = cache.aggregate(holdings1, spot=100.0, r=0.02)
    expected1 = aggregate_greeks(holdings1, spot=100.0, r=0.02)
    for key in ("delta", "gamma", "vega", "theta"):
        assert result1[key] == pytest.approx(expected1[key], rel=1e-6, abs=1e-6)

    # call 2: B expires (n shrinks from 3 to 2) -- must not use stale buffer slot 2 data
    inst_b.expiry = 0.0
    holdings2 = [(inst_a, 5, 0.3), (inst_b, -3, 0.25), (inst_c, 8, 0.35)]
    result2 = cache.aggregate(holdings2, spot=101.0, r=0.02)
    expected2 = aggregate_greeks(holdings2, spot=101.0, r=0.02)
    for key in ("delta", "gamma", "vega", "theta"):
        assert result2[key] == pytest.approx(expected2[key], rel=1e-6, abs=1e-6)

    # call 3: back to all three live, different spot/qty -- must not leak call-2's smaller n
    holdings3 = [(inst_a, 2, 0.31), (inst_b, 4, 0.26), (inst_c, -6, 0.34)]
    inst_b.expiry = 10 / 365  # "un-expire" for this synthetic test
    result3 = cache.aggregate(holdings3, spot=99.0, r=0.02)
    expected3 = aggregate_greeks(holdings3, spot=99.0, r=0.02)
    for key in ("delta", "gamma", "vega", "theta"):
        assert result3[key] == pytest.approx(expected3[key], rel=1e-6, abs=1e-6)


def test_cache_matches_on_larger_random_book_with_shrinkage():
    rng = np.random.default_rng(123)
    cache = GreeksAggregatorCache(initial_capacity=4)  # deliberately too small, forces growth
    n = 100
    instruments = [make_instrument(f"I{i}", strike=float(rng.uniform(70, 130)),
                                    right="C" if i % 2 == 0 else "P") for i in range(n)]

    for trial in range(5):
        # randomly zero out some quantities each trial, simulating positions closing
        holdings = [(inst, int(rng.integers(-10, 10)), float(rng.uniform(0.15, 0.6))) for inst in instruments]
        spot = float(rng.uniform(90, 110))
        result = cache.aggregate(holdings, spot=spot, r=0.02)
        expected = aggregate_greeks(holdings, spot=spot, r=0.02)
        for key in ("delta", "gamma", "vega", "theta"):
            assert result[key] == pytest.approx(expected[key], rel=1e-5, abs=1e-3)


def test_cache_empty_holdings_returns_zero():
    cache = GreeksAggregatorCache()
    result = cache.aggregate([], spot=100.0, r=0.02)
    assert result == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
