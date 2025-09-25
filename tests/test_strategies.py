import pytest
from src.order_book import OrderBook
from src.order import Order
from src.strategies import ImmediateMarketStrategy, PassiveLimitStrategy

def test_immediate_market_strategy_produces_market_order():
    strat = ImmediateMarketStrategy(side="buy", quantity=5)
    order = strat.generate_order(timestamp=10.0)
    assert isinstance(order, Order)
    assert order.type == "market"
    assert order.side == "buy"
    assert order.quantity == 5

def test_passive_limit_strategy_produces_limit_order():
    ob = OrderBook()
    # add an ask to have a best_ask
    ob.add_order(Order(side="sell", price=101.0, quantity=10, type="limit"))
    strat = PassiveLimitStrategy(side="buy", quantity=5, offset_ticks=2)
    order = strat.generate_order(ob, timestamp=10.0)
    assert isinstance(order, Order)
    assert order.type == "limit"
    assert order.side == "buy"
    assert order.price < ob.best_ask()  # passive buy (should be below best ask)
    assert order.quantity == 5

def test_market_order_fills_against_existing_liquidity():
    ob = OrderBook()
    # seller posts at 101
    ask = Order(side="sell", price=101.0, quantity=10, type="limit")
    ob.add_order(ask)

    # market buy for 5
    strat = ImmediateMarketStrategy(side="buy", quantity=5)
    order = strat.generate_order(timestamp=1.0)
    ob.add_order(order)

    # trade history should have a fill at 101 for 5 units
    last_trade = ob.trade_history[-1]
    assert last_trade["qty"] == 5
    assert last_trade["price"] == 101.0

def test_passive_limit_order_enters_book():
    ob = OrderBook()
    # add existing best bid to anchor
    ob.add_order(Order(side="buy", price=99.0, quantity=10, type="limit"))

    strat = PassiveLimitStrategy(side="buy", quantity=5, offset_ticks=1)
    order = strat.generate_order(ob, timestamp=2.0)
    ob.add_order(order)

    snapshot = ob.snapshot(depth=5)
    # the snapshot bids list includes (price, qty)
    bids = [p for p, q in snapshot["bids"]]
    assert any(abs(order.price - p) < 1e-9 for p in bids)

