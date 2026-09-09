import pytest

from src.order import Order
from src.order_book import OrderBook
from src.strategies import StockLiquidityProvider, DeltaHedgeStrategy
from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface
from src.market_making.risk import aggregate_greeks


def test_refresh_quotes_posts_two_sided_market_at_expected_size():
    book = OrderBook(tick_size=0.01)
    lp = StockLiquidityProvider(quantity=500, spread_ticks=2, tick_size=0.01)
    bid, ask = lp.refresh_quotes(book, mid=100.0, timestamp=0.0)

    assert bid.side == "buy" and ask.side == "sell"
    assert bid.quantity == 500 and ask.quantity == 500
    assert bid.price < 100.0 < ask.price
    snap = book.snapshot(depth=1)
    assert snap["bids"][0][1] == 500
    assert snap["asks"][0][1] == 500


def test_refresh_quotes_cancels_previous_quotes():
    book = OrderBook(tick_size=0.01)
    lp = StockLiquidityProvider(quantity=500, spread_ticks=2, tick_size=0.01)
    bid1, ask1 = lp.refresh_quotes(book, mid=100.0, timestamp=0.0)
    bid2, ask2 = lp.refresh_quotes(book, mid=101.0, timestamp=1.0)

    assert bid1.id not in book.order_map
    assert ask1.id not in book.order_map
    assert bid2.id in book.order_map
    assert ask2.id in book.order_map
    snap = book.snapshot(depth=5)
    assert len(snap["bids"]) == 1 and len(snap["asks"]) == 1


def test_large_market_order_fully_fills_against_liquidity_provider():
    """
    Without deep resting liquidity, a large hedge market order partially 
    fills. With the liquidity provider's depth present, it should fill 
    completely.
    """
    book = OrderBook(tick_size=0.01)
    lp = StockLiquidityProvider(quantity=1000, spread_ticks=2, tick_size=0.01)
    lp.refresh_quotes(book, mid=100.0, timestamp=0.0)

    hedge = Order(side="buy", price=None, quantity=400, type="market", timestamp=1.0, owner="HEDGER")
    book.add_order(hedge)

    assert hedge.quantity == 0   # fully filled, nothing left over
    assert len(book.trade_history) == 1
    assert book.trade_history[0]["qty"] == 400


def test_hedge_order_that_previously_underfilled_now_fills_completely():
    universe = Universe(stock_tick_size=0.01)
    instrument = OptionInstrument(id="TEST_100C", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)
    mm.inventory = -200   # heavily short calls -> large hedge required

    pre_hedge = aggregate_greeks(universe.current_holdings(100.0), spot=100.0, r=0.02)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    lp = StockLiquidityProvider(quantity=20000, spread_ticks=2, tick_size=0.01)

    # deliberately starve random stock flow (stock_orders_per_step=0) so the
    # ONLY source of counterparty liquidity is the provider — isolates its effect
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=1 / 252, dt=1 / 252, stock_orders_per_step=0,
                           option_order_prob=0.0, seed=3, liquidity_provider=lp)
    sim.step()

    assert sim.history[-1]["hedge_requested"] > 5000   # still a large, real hedge was needed
    assert sim.history[-1]["hedge_filled"] == sim.history[-1]["hedge_requested"]  # fully filled
    # net exposure should now be very close to zero, not just "improved"
    assert abs(sim.history[-1]["net_exposure"]) < 1.0


def test_without_liquidity_provider_hedge_can_still_underfill():
    universe = Universe(stock_tick_size=0.01)
    instrument = OptionInstrument(id="TEST_100C", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)
    mm.inventory = -200

    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.02,
                           t_end=1 / 252, dt=1 / 252, stock_orders_per_step=0,
                           option_order_prob=0.0, seed=3, liquidity_provider=None)
    sim.step()

    # no counterparty at all -> hedge requested but nothing to fill against
    assert sim.history[-1]["hedge_requested"] > 0
    assert sim.history[-1]["hedge_filled"] == 0
