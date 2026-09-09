import pytest

from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface
from src.market_making.risk import aggregate_greeks


def build_universe(strikes=(95, 100, 105), expiry=30 / 365, iv=0.30):
    universe = Universe(stock_tick_size=0.01)
    surface = FlatVolSurface(iv=iv)
    for k in strikes:
        instrument = OptionInstrument(id=f"TEST_{k}C", underlying="TEST",
                                       strike=float(k), expiry=expiry, right="C")
        mm = OptionMarketMaker(instrument=instrument, vol_surface=surface, r=0.02,
                                quantity=10, base_spread_ticks=4, tick_size=0.01,
                                inventory_skew_per_unit=0.0005)
        universe.add_option(mm)
    return universe


def test_simulation_runs_without_error_and_produces_history():
    universe = build_universe()
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=5 / 252, dt=1 / 252, stock_orders_per_step=8.0,
                           option_order_prob=0.5, seed=42)
    history = sim.run()

    assert len(history) == 5
    for snapshot in history:
        assert "delta" in snapshot["greeks"]
        assert set(snapshot["inventory"].keys()) == {"TEST_95C", "TEST_100C", "TEST_105C"}


def test_expiry_decreases_each_step():
    universe = build_universe(expiry=10 / 252)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=3 / 252, dt=1 / 252, seed=1)
    sim.run()

    for mm in universe.market_makers.values():
        assert mm.instrument.expiry == pytest.approx(7 / 252, abs=1e-9)


def test_expiry_floors_at_zero_not_negative():
    universe = build_universe(expiry=2 / 252)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=5 / 252, dt=1 / 252, seed=1)
    sim.run()

    for mm in universe.market_makers.values():
        assert mm.instrument.expiry == 0.0


def test_hedger_reduces_net_delta_toward_zero():
    """
    Force a large net delta by hand (simulating heavy customer buying that
    left the MM short calls), then confirm one simulator step's hedge trade
    moves post-hedge delta closer to zero than pre-hedge delta.
    """
    universe = build_universe(strikes=(100,))
    mm = universe.market_makers["TEST_100C"]
    mm.inventory = -50   # MM sold 50 calls -> negative delta exposure to hedge

    pre_hedge = aggregate_greeks(universe.current_holdings(100.0), spot=100.0, r=0.02)
    assert pre_hedge["delta"] < -100   # meaningfully short delta before any hedge

    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=1 / 252, dt=1 / 252, option_order_prob=0.0,
                           stock_orders_per_step=200.0, seed=7)
    sim.step()

    assert sim.history[-1]["hedge_requested"] > 0
    assert sim.history[-1]["hedge_filled"] > 0
    assert abs(sim.history[-1]["net_exposure"]) < abs(pre_hedge["delta"])
    assert sim.stock_position > 0   # short calls -> negative delta -> hedge should BUY stock
