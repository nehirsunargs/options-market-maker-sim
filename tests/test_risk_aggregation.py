import pytest

from src.market_making.risk import aggregate_greeks, greeks_by_instrument
from src.options.instrument import OptionInstrument
from src.options import black_scholes as bs


def make_instrument(strike, right, expiry=30/365, id_suffix=""):
    return OptionInstrument(id=f"TEST_{strike}{right}{id_suffix}", underlying="TEST",
                             strike=strike, expiry=expiry, right=right)


def test_single_long_call_matches_raw_greeks_scaled_by_multiplier():
    inst = make_instrument(100, "C")
    spot, r, iv = 100.0, 0.02, 0.30
    raw = bs.greeks_instrument(spot, inst, r, iv)

    total = aggregate_greeks([(inst, 1, iv)], spot=spot, r=r)
    assert total["delta"] == pytest.approx(raw["delta"] * inst.multiplier)
    assert total["gamma"] == pytest.approx(raw["gamma"] * inst.multiplier)


def test_short_position_flips_sign():
    inst = make_instrument(100, "C")
    spot, r, iv = 100.0, 0.02, 0.30
    long_greeks = aggregate_greeks([(inst, 5, iv)], spot=spot, r=r)
    short_greeks = aggregate_greeks([(inst, -5, iv)], spot=spot, r=r)
    for key in long_greeks:
        assert short_greeks[key] == pytest.approx(-long_greeks[key])


def test_long_call_and_long_put_same_strike_have_offsetting_delta():
    # long call + long put (a straddle) should have delta near zero ATM,
    # but positive combined gamma/vega (that's the whole point of a straddle)
    call = make_instrument(100, "C")
    put = make_instrument(100, "P")
    spot, r, iv = 100.0, 0.0, 0.30  # r=0 for a clean ATM-delta-near-zero check

    total = aggregate_greeks([(call, 1, iv), (put, 1, iv)], spot=spot, r=r)
    assert abs(total["delta"]) < 5  # near zero in share terms (multiplier=100), not exactly 0 w/o r=0 too
    assert total["gamma"] > 0
    assert total["vega"] > 0


def test_expired_instrument_contributes_nothing():
    inst = make_instrument(100, "C", expiry=0.0)
    total = aggregate_greeks([(inst, 10, 0.30)], spot=100.0, r=0.02)
    assert total == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


def test_zero_quantity_contributes_nothing():
    inst = make_instrument(100, "C")
    total = aggregate_greeks([(inst, 0, 0.30)], spot=100.0, r=0.02)
    assert total == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


def test_aggregate_sums_across_multiple_instruments():
    call_100 = make_instrument(100, "C")
    call_110 = make_instrument(110, "C", id_suffix="_far")
    spot, r, iv = 100.0, 0.02, 0.30

    g1 = bs.greeks_instrument(spot, call_100, r, iv)
    g2 = bs.greeks_instrument(spot, call_110, r, iv)

    total = aggregate_greeks([(call_100, 2, iv), (call_110, 3, iv)], spot=spot, r=r)
    expected_delta = 2 * call_100.multiplier * g1["delta"] + 3 * call_110.multiplier * g2["delta"]
    assert total["delta"] == pytest.approx(expected_delta)


def test_greeks_by_instrument_returns_per_instrument_breakdown():
    call_100 = make_instrument(100, "C")
    call_110 = make_instrument(110, "C", id_suffix="_far")
    spot, r, iv = 100.0, 0.02, 0.30

    breakdown = greeks_by_instrument([(call_100, 2, iv), (call_110, -1, iv)], spot=spot, r=r)
    assert set(breakdown.keys()) == {call_100.id, call_110.id}
    assert breakdown[call_100.id]["delta"] > 0   # long -> positive delta
    assert breakdown[call_110.id]["delta"] < 0   # short -> negative delta
