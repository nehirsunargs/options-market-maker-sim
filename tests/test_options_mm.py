import pytest

from src.order import Order
from src.order_book import OrderBook
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface
from src.options import black_scholes as bs


def make_mm(**overrides):
    instrument = OptionInstrument(id="TEST_100C_30D", underlying="TEST",
                                   strike=100.0, expiry=30 / 365, right="C")
    surface = FlatVolSurface(iv=0.30)
    defaults = dict(instrument=instrument, vol_surface=surface, r=0.02,
                     quantity=10, base_spread_ticks=4, tick_size=0.01,
                     inventory_skew_per_unit=0.0005)
    defaults.update(overrides)
    return OptionMarketMaker(**defaults)


def test_refresh_quotes_posts_bid_and_ask_around_theo():
    book = OrderBook(tick_size=0.01)
    mm = make_mm()
    bid, ask = mm.refresh_quotes(book, spot=100.0, timestamp=0.0)

    assert bid is not None and ask is not None
    assert bid.side == "buy" and ask.side == "sell"
    assert bid.price < ask.price

    theo = mm.theo_price(spot=100.0)
    # with zero inventory, quotes should straddle theo (within half the spread)
    half_spread = mm.base_spread_ticks * mm.tick_size / 2
    assert abs((bid.price + ask.price) / 2 - theo) < mm.tick_size  # midpoint ~= theo
    assert theo - bid.price == pytest.approx(half_spread, abs=mm.tick_size)


def test_refresh_quotes_cancels_stale_orders_before_reposting():
    book = OrderBook(tick_size=0.01)
    mm = make_mm()
    bid1, ask1 = mm.refresh_quotes(book, spot=100.0, timestamp=0.0)
    # move spot, refresh again — old orders should be gone from the book
    bid2, ask2 = mm.refresh_quotes(book, spot=105.0, timestamp=1.0)

    assert bid1.id not in book.order_map
    assert ask1.id not in book.order_map
    assert bid2.id in book.order_map
    assert ask2.id in book.order_map
    # only the new pair should be resting
    snap = book.snapshot(depth=5)
    assert len(snap["bids"]) == 1 and len(snap["asks"]) == 1


def test_incoming_market_order_fills_mm_and_updates_inventory():
    book = OrderBook(tick_size=0.01)
    mm = make_mm()
    bid, ask = mm.refresh_quotes(book, spot=100.0, timestamp=0.0)

    # a market buy lifts the MM's offer -> MM sells -> inventory goes negative
    incoming = Order(side="buy", price=None, quantity=4, type="market", timestamp=1.0, owner="TAKER")
    book.add_order(incoming)

    mm.record_fills(book)
    assert mm.inventory == -4

    # the resting ask should have 6 left, still tracked
    assert ask.id in mm._my_orders
    assert ask.id in book.order_map


def test_full_fill_removes_order_from_tracking():
    book = OrderBook(tick_size=0.01)
    mm = make_mm(quantity=5)
    bid, ask = mm.refresh_quotes(book, spot=100.0, timestamp=0.0)

    incoming = Order(side="buy", price=None, quantity=5, type="market", timestamp=1.0, owner="TAKER")
    book.add_order(incoming)
    mm.record_fills(book)

    assert mm.inventory == -5
    assert ask.id not in mm._my_orders  # fully filled, no longer tracked
    assert bid.id in mm._my_orders      # untouched side still tracked


def test_short_inventory_skews_quotes_up():
    """
    Being short (negative inventory) should make the MM MORE eager to buy
    back -> both bid and ask shift UP relative to a flat-inventory quote.
    """
    book = OrderBook(tick_size=0.01)
    mm_flat = make_mm()
    bid_flat, ask_flat = mm_flat.refresh_quotes(book, spot=100.0, timestamp=0.0)

    book2 = OrderBook(tick_size=0.01)
    mm_short = make_mm()
    mm_short.inventory = -20   # simulate having sold 20 already
    bid_short, ask_short = mm_short.refresh_quotes(book2, spot=100.0, timestamp=0.0)

    assert bid_short.price > bid_flat.price
    assert ask_short.price > ask_flat.price


def test_long_inventory_skews_quotes_down():
    book = OrderBook(tick_size=0.01)
    mm_flat = make_mm()
    bid_flat, ask_flat = mm_flat.refresh_quotes(book, spot=100.0, timestamp=0.0)

    book2 = OrderBook(tick_size=0.01)
    mm_long = make_mm()
    mm_long.inventory = 20   # simulate having bought 20 already
    bid_long, ask_long = mm_long.refresh_quotes(book2, spot=100.0, timestamp=0.0)

    assert bid_long.price < bid_flat.price
    assert ask_long.price < ask_flat.price


def test_expired_instrument_returns_no_quotes():
    instrument = OptionInstrument(id="EXPIRED", underlying="TEST", strike=100.0, expiry=0.0, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.3))
    book = OrderBook(tick_size=0.01)
    bid, ask = mm.refresh_quotes(book, spot=100.0, timestamp=0.0)
    assert bid is None and ask is None


# ---------- DeltaHedgeStrategy ----------

def test_hedge_sells_stock_when_net_delta_positive():
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    order = hedger.generate_order(net_delta=250.0, timestamp=0.0)
    assert order.side == "sell"
    assert order.type == "market"
    assert order.quantity == 250


def test_hedge_buys_stock_when_net_delta_negative():
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    order = hedger.generate_order(net_delta=-75.0, timestamp=0.0)
    assert order.side == "buy"
    assert order.quantity == 75


def test_hedge_skips_small_imbalances():
    hedger = DeltaHedgeStrategy(min_hedge_size=10)
    order = hedger.generate_order(net_delta=3.0, timestamp=0.0)
    assert order is None
