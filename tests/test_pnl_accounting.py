import pytest

from src.order import Order
from src.order_book import OrderBook
from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface
from src.options import black_scholes as bs


def test_mark_to_market_is_zero_with_no_position_or_trades():
    instrument = OptionInstrument(id="X", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.3))
    assert mm.mark_to_market(spot=100.0) == 0.0


def test_mark_to_market_captures_spread_income_on_a_single_fill():
    """
    If the MM sells 1 option for MORE than its theo price and nothing else
    happens, mark_to_market at the SAME spot should show a profit exactly
    equal to (execution price - theo) * multiplier — the pure bid-ask
    spread capture, isolated from any market movement.
    """
    instrument = OptionInstrument(id="X", underlying="TEST", strike=100.0, expiry=30 / 365, right="C", multiplier=1)
    surface = FlatVolSurface(iv=0.3)
    mm = OptionMarketMaker(instrument=instrument, vol_surface=surface, r=0.02, quantity=10)
    book = OrderBook(tick_size=0.01)

    theo = mm.theo_price(spot=100.0)
    mm.refresh_quotes(book, spot=100.0, timestamp=0.0)

    # a taker lifts the MM's offer at whatever price it's resting at
    ask_price = book.best_ask()
    taker = Order(side="buy", price=None, quantity=3, type="market", timestamp=1.0, owner="TAKER")
    book.add_order(taker)
    mm.record_fills(book)

    mtm = mm.mark_to_market(spot=100.0)
    expected = (ask_price - theo) * 3   # spread income on the 3 units sold, multiplier=1
    assert mtm == pytest.approx(expected, abs=1e-8)
    assert mtm > 0   # MM sold above theo -> should show a profit at unchanged spot


def test_wealth_reflects_gamma_pnl_when_delta_hedged_and_stock_moves():
    """
    Core sanity check on the whole accounting chain: build a book that is
    short a call and delta-hedged (net_exposure ~ 0), then force the stock
    to move. A delta-hedged SHORT-gamma position should LOSE money on any
    move, wealth after the move should be lower than wealth before it.
    """
    universe = Universe(stock_tick_size=0.01)
    instrument = OptionInstrument(id="C1", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)

    # simulate the MM having sold 100 calls already, at a fair price (theo, no spread edge)
    theo = mm.theo_price(spot=100.0)
    mm.inventory = -100
    mm.cash = 100 * instrument.multiplier * theo   # received cash for selling, exactly at theo -> no spread P&L

    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=1 / 252, dt=1 / 252, stock_orders_per_step=0,
                           option_order_prob=0.0, seed=1)

    wealth_before = sum(m.mark_to_market(100.0) for m in universe.market_makers.values()) + sim.stock_cash
    assert wealth_before == pytest.approx(0.0, abs=1e-6)  # sold at fair value -> starts flat

    # manually hedge to flat at t=0 (buy back 100*delta shares) then force a big move
    greeks = bs.greeks_instrument(100.0, instrument, r=0.02, sigma=0.30)
    hedge_shares = 100 * instrument.multiplier * greeks["delta"]  # short 100 calls -> negative delta -> BUY this many shares to flatten
    # simulate a perfect hedge fill at spot=100 with no slippage:
    sim.stock_position = hedge_shares
    sim.stock_cash = -hedge_shares * 100.0

    net_exposure_at_start = greeks["delta"] * (-100) * instrument.multiplier + sim.stock_position
    assert net_exposure_at_start == pytest.approx(0.0, abs=1e-6)

    # force a stock move and mark to market again (short gamma -> should LOSE on any move)
    new_spot = 105.0
    new_option_mtm = sum(m.mark_to_market(new_spot) for m in universe.market_makers.values())
    new_stock_mtm = sim.stock_position * new_spot + sim.stock_cash
    wealth_after = new_option_mtm + new_stock_mtm

    assert wealth_after < 0   # short-gamma, delta-hedged position loses money when spot moves


# ---------- DB-facing accounting sanity: full simulator run stays internally consistent ----------

def test_wealth_series_is_finite_and_reacts_to_price_moves():
    universe = Universe()
    instrument = OptionInstrument(id="X", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=10 / 252, dt=1 / 252, stock_orders_per_step=20,
                           option_order_prob=0.5, seed=5)
    history = sim.run()

    wealth_series = [h["wealth"] for h in history]
    assert all(w == w for w in wealth_series)  # no NaNs
    assert not all(w == wealth_series[0] for w in wealth_series)
