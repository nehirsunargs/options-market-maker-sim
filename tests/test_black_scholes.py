import math
import pytest

from src.options import black_scholes as bs
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface, SkewVolSurface


# ---------- pricing sanity checks against known values ----------

def test_call_price_matches_known_value():
    # S=100, K=100, T=1, r=0.05, sigma=0.20, q=0 -> classic textbook value ~10.4506
    c = bs.price(S=100, K=100, T=1, r=0.05, sigma=0.20, right="C")
    assert c == pytest.approx(10.4506, abs=1e-3)


def test_put_price_matches_known_value():
    p = bs.price(S=100, K=100, T=1, r=0.05, sigma=0.20, right="P")
    assert p == pytest.approx(5.5735, abs=1e-3)


def test_expired_option_returns_intrinsic_value():
    assert bs.price(S=110, K=100, T=0, r=0.05, sigma=0.20, right="C") == 10.0
    assert bs.price(S=90, K=100, T=0, r=0.05, sigma=0.20, right="P") == 10.0
    assert bs.price(S=90, K=100, T=0, r=0.05, sigma=0.20, right="C") == 0.0


# ---------- put-call parity: C - P == S*e^-qT - K*e^-rT ----------

@pytest.mark.parametrize("S,K,T,r,sigma,q", [
    (100, 100, 1.0, 0.05, 0.20, 0.0),
    (100, 110, 0.5, 0.03, 0.35, 0.02),
    (50, 45, 0.25, 0.01, 0.60, 0.0),
])
def test_put_call_parity_holds(S, K, T, r, sigma, q):
    c = bs.price(S, K, T, r, sigma, "C", q)
    p = bs.price(S, K, T, r, sigma, "P", q)
    lhs = c - p
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-8)


# ---------- Greeks: cross-check analytic vs finite difference ----------

def _bump_delta(S, K, T, r, sigma, right, q=0.0, h=1e-4):
    up = bs.price(S + h, K, T, r, sigma, right, q)
    down = bs.price(S - h, K, T, r, sigma, right, q)
    return (up - down) / (2 * h)


def _bump_vega(S, K, T, r, sigma, right, q=0.0, h=1e-5):
    up = bs.price(S, K, T, r, sigma + h, right, q)
    down = bs.price(S, K, T, r, sigma - h, right, q)
    return (up - down) / (2 * h)


def _bump_gamma(S, K, T, r, sigma, right, q=0.0, h=1e-3):
    up = bs.price(S + h, K, T, r, sigma, right, q)
    mid = bs.price(S, K, T, r, sigma, right, q)
    down = bs.price(S - h, K, T, r, sigma, right, q)
    return (up - 2 * mid + down) / (h * h)


@pytest.mark.parametrize("right", ["C", "P"])
def test_delta_matches_finite_difference(right):
    S, K, T, r, sigma = 100, 105, 0.5, 0.04, 0.28
    analytic = bs.greeks(S, K, T, r, sigma, right)["delta"]
    numeric = _bump_delta(S, K, T, r, sigma, right)
    assert analytic == pytest.approx(numeric, abs=1e-4)


@pytest.mark.parametrize("right", ["C", "P"])
def test_vega_matches_finite_difference(right):
    S, K, T, r, sigma = 100, 95, 0.75, 0.02, 0.22
    analytic = bs.greeks(S, K, T, r, sigma, right)["vega"]
    numeric = _bump_vega(S, K, T, r, sigma, right)
    assert analytic == pytest.approx(numeric, abs=1e-3)


@pytest.mark.parametrize("right", ["C", "P"])
def test_gamma_matches_finite_difference(right):
    S, K, T, r, sigma = 100, 100, 0.25, 0.05, 0.30
    analytic = bs.greeks(S, K, T, r, sigma, right)["gamma"]
    numeric = _bump_gamma(S, K, T, r, sigma, right)
    assert analytic == pytest.approx(numeric, abs=1e-3)


def test_call_and_put_gamma_and_vega_are_identical():
    # Put-call parity implies gamma and vega must match exactly for C and P
    S, K, T, r, sigma = 100, 90, 1.0, 0.03, 0.40
    g_call = bs.greeks(S, K, T, r, sigma, "C")
    g_put = bs.greeks(S, K, T, r, sigma, "P")
    assert g_call["gamma"] == pytest.approx(g_put["gamma"], abs=1e-10)
    assert g_call["vega"] == pytest.approx(g_put["vega"], abs=1e-10)


def test_delta_bounds():
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.25
    call_delta = bs.greeks(S, K, T, r, sigma, "C")["delta"]
    put_delta = bs.greeks(S, K, T, r, sigma, "P")["delta"]
    assert 0.0 <= call_delta <= 1.0
    assert -1.0 <= put_delta <= 0.0
    # ATM call delta should be a bit above 0.5 with positive rates (drift effect)
    assert 0.5 < call_delta < 0.65


def test_deep_itm_call_delta_approaches_one():
    delta = bs.greeks(S=200, K=100, T=0.1, r=0.02, sigma=0.20, right="C")["delta"]
    assert delta > 0.99


def test_deep_otm_call_delta_approaches_zero():
    delta = bs.greeks(S=50, K=100, T=0.1, r=0.02, sigma=0.20, right="C")["delta"]
    assert delta < 0.01


# ---------- OptionInstrument convenience wrappers ----------

def test_price_instrument_matches_direct_call():
    inst = OptionInstrument(id="X", underlying="STOCK", strike=100, expiry=1.0, right="C")
    direct = bs.price(100, 100, 1.0, 0.05, 0.20, "C")
    via_instrument = bs.price_instrument(spot=100, instrument=inst, r=0.05, sigma=0.20)
    assert direct == pytest.approx(via_instrument)


def test_instrument_intrinsic_value():
    call = OptionInstrument(id="C1", underlying="STOCK", strike=100, expiry=0.5, right="C")
    put = OptionInstrument(id="P1", underlying="STOCK", strike=100, expiry=0.5, right="P")
    assert call.intrinsic_value(spot=110) == 10.0
    assert put.intrinsic_value(spot=90) == 10.0
    assert call.intrinsic_value(spot=90) == 0.0


# ---------- implied vol solver: round-trip test ----------

@pytest.mark.parametrize("right,sigma_true", [("C", 0.25), ("P", 0.40), ("C", 0.60)])
def test_implied_vol_recovers_input_sigma(right, sigma_true):
    S, K, T, r = 100, 105, 0.5, 0.03
    market_price = bs.price(S, K, T, r, sigma_true, right)
    recovered = bs.implied_vol(market_price, S, K, T, r, right)
    assert recovered == pytest.approx(sigma_true, abs=1e-4)


def test_implied_vol_raises_below_intrinsic():
    # A "market price" below intrinsic value is not arbitrage-free — no sigma fits it
    with pytest.raises(ValueError):
        bs.implied_vol(market_price=1.0, S=150, K=100, T=0.5, r=0.02, right="C")


# ---------- vol surface shape checks ----------

def test_flat_vol_surface_is_constant():
    surf = FlatVolSurface(iv=0.35)
    assert surf.get_iv(strike=80, expiry=0.1, spot=100) == 0.35
    assert surf.get_iv(strike=120, expiry=2.0, spot=100) == 0.35


def test_skew_surface_puts_richer_than_calls():
    surf = SkewVolSurface()
    otm_put_strike = 90   # below spot
    otm_call_strike = 110  # above spot
    spot = 100
    iv_put_side = surf.get_iv(strike=otm_put_strike, expiry=0.25, spot=spot)
    iv_call_side = surf.get_iv(strike=otm_call_strike, expiry=0.25, spot=spot)
    atm_iv = surf.get_iv(strike=spot, expiry=0.25, spot=spot)
    assert iv_put_side > atm_iv
    assert iv_put_side > iv_call_side  # the "smirk" — downside richer than upside
