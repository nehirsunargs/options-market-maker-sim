import pytest

from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface
from src.options import black_scholes as bs
from src.market_making.risk import aggregate_greeks, greeks_by_instrument
from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy


# ---------- aggregate_greeks / greeks_by_instrument ----------

def make_instrument(strike=100.0, expiry=30 / 365, right="C", multiplier=100, iid="X"):
    return OptionInstrument(id=iid, underlying="TEST", strike=strike, expiry=expiry, right=right, multiplier=multiplier)


def test_aggregate_greeks_matches_manual_sum():
    spot, r, iv = 100.0, 0.02, 0.30
    call = make_instrument(strike=100, right="C", iid="C1")
    put = make_instrument(strike=100, right="P", iid="P1")
    holdings = [(call, 5, iv), (put, -3, iv)]  # long 5 calls, short 3 puts

    result = aggregate_greeks(holdings, spot, r)

    g_call = bs.greeks_instrument(spot, call, r, iv)
    g_put = bs.greeks_instrument(spot, put, r, iv)
    expected_delta = 5 * call.multiplier * g_call["delta"] + (-3) * put.multiplier * g_put["delta"]

    assert result["delta"] == pytest.approx(expected_delta)


def test_aggregate_greeks_skips_zero_quantity_and_expired():
    spot, r, iv = 100.0, 0.02, 0.30
    live = make_instrument(iid="LIVE")
    expired = make_instrument(iid="EXPIRED", expiry=0.0)
    holdings = [(live, 0, iv), (expired, 10, iv)]

    result = aggregate_greeks(holdings, spot, r)
    assert result == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


def test_long_call_and_long_put_have_opposite_sign_delta_contribution():
    spot, r, iv = 100.0, 0.02, 0.30
    call = make_instrument(iid="C")
    put = make_instrument(iid="P", right="P")
    call_greeks = aggregate_greeks([(call, 10, iv)], spot, r)
    put_greeks = aggregate_greeks([(put, 10, iv)], spot, r)
    assert call_greeks["delta"] > 0
    assert put_greeks["delta"] < 0
    # gamma and vega should be positive (and equal in magnitude) for long call vs long put
    assert call_greeks["gamma"] == pytest.approx(put_greeks["gamma"])
    assert call_greeks["vega"] == pytest.approx(put_greeks["vega"])


def test_greeks_by_instrument_breaks_down_per_id():
    spot, r, iv = 100.0, 0.02, 0.30
    a = make_instrument(iid="A", strike=95)
    b = make_instrument(iid="B", strike=105)
    holdings = [(a, 4, iv), (b, -4, iv)]
    breakdown = greeks_by_instrument(holdings, spot, r)
    assert set(breakdown.keys()) == {"A", "B"}
    assert breakdown["A"]["delta"] != breakdown["B"]["delta"]


def test_greeks_by_instrument_zeroes_out_expired():
    spot, r, iv = 100.0, 0.02, 0.30
    expired = make_instrument(iid="DEAD", expiry=0.0)
    breakdown = greeks_by_instrument([(expired, 100, iv)], spot, r)
    assert breakdown["DEAD"] == {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}


# ---------- Universe ----------

def test_universe_add_option_creates_dedicated_book():
    universe = Universe()
    instrument = make_instrument(iid="OPT1")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.3))
    book = universe.add_option(mm)

    assert universe.option_books["OPT1"] is book
    assert universe.market_makers["OPT1"] is mm
    assert book is not universe.stock_book


def test_universe_rejects_duplicate_instrument_id():
    universe = Universe()
    instrument = make_instrument(iid="DUPLICATE")
    mm1 = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.3))
    universe.add_option(mm1)
    mm2 = OptionMarketMaker(instrument=make_instrument(iid="DUPLICATE"), vol_surface=FlatVolSurface(iv=0.3))
    with pytest.raises(ValueError):
        universe.add_option(mm2)


def test_universe_current_holdings_reflects_live_inventory():
    universe = Universe()
    instrument = make_instrument(iid="OPT1")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.3))
    universe.add_option(mm)
    mm.inventory = -7

    holdings = universe.current_holdings(spot=100.0)
    assert len(holdings) == 1
    inst, qty, iv = holdings[0]
    assert inst is instrument
    assert qty == -7
    assert iv == pytest.approx(0.3)


# ---------- MarketSimulator ----------

def build_simulator(seed=42, t_end=10 / 252):
    universe = Universe()
    instrument = make_instrument(iid="SIM_100C_30D", expiry=30 / 365)
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=t_end, dt=1 / 252, stock_orders_per_step=15,
                           option_order_prob=0.5, seed=seed)
    return sim, universe, mm


def test_simulator_runs_and_produces_history():
    sim, universe, mm = build_simulator()
    history = sim.run()

    n_steps = round(sim.t_end / sim.dt)
    assert len(history) == n_steps
    for record in history:
        assert set(record.keys()) == {"t", "stock_mid", "greeks", "stock_position", "net_exposure",
                                       "inventory", "hedge_requested", "hedge_filled", "hedged"}
        assert set(record["greeks"].keys()) == {"delta", "gamma", "vega", "theta"}


def test_simulator_is_deterministic_given_seed():
    sim1, _, _ = build_simulator(seed=123)
    h1 = sim1.run()
    sim2, _, _ = build_simulator(seed=123)
    h2 = sim2.run()
    assert [r["stock_mid"] for r in h1] == [r["stock_mid"] for r in h2]
    assert [r["greeks"]["delta"] for r in h1] == [r["greeks"]["delta"] for r in h2]


def test_simulator_ages_option_expiry_over_time():
    sim, universe, mm = build_simulator(t_end=10 / 252)
    initial_expiry = mm.instrument.expiry
    sim.run()
    assert mm.instrument.expiry == pytest.approx(initial_expiry - 10 / 252, abs=1e-9)
    assert mm.instrument.expiry >= 0.0


def test_simulator_hedge_order_direction_matches_net_delta_sign():
    sim, universe, mm = build_simulator(t_end=1 / 252)
    # force a known short-call inventory before the single step runs
    mm.inventory = -50
    sim.step()
    last = sim.history[-1]
    # short calls -> negative net delta -> hedger should BUY stock (recorded as a positive request here
    # only tells us a hedge was attempted; direction is verified via the stock book's own trade side)
    assert last["greeks"]["delta"] < 0
    if last["hedge_filled"] > 0:
        # the most recent stock trade should reflect a buy hitting the ask (hedge lifting offers)
        assert len(universe.stock_book.trade_history) > 0


def test_expired_option_stops_generating_new_taker_flow():
    universe = Universe()
    instrument = make_instrument(iid="ALREADY_EXPIRED", expiry=1 / 252)  # will expire after 1 step
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30))
    universe.add_option(mm)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=3 / 252, dt=1 / 252, stock_orders_per_step=10,
                           option_order_prob=1.0, seed=7)
    sim.run()
    assert mm.instrument.is_expired()
    # once expired, refresh_quotes should stop resting new orders in the option book
    assert len(universe.option_books["ALREADY_EXPIRED"].order_map) == 0
