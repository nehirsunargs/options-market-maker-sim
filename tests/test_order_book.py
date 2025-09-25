from src.order import Order
from src.order_book import OrderBook

def test_simple_match():
    ob = OrderBook()
    # seller posts at 101
    a = Order(side="sell", price=101.0, quantity=10, type="limit")
    ob.add_order(a)
    # buy market order for 5
    m = Order(side="buy", price=None, quantity=5, type="market")
    ob.add_order(m)
    assert ob.trade_history[-1]["qty"] == 5
    assert ob.trade_history[-1]["price"] == 101.0
    # remaining at ask 101 (should be 5)
    snapshot = ob.snapshot(1)
    assert snapshot["asks"][0][1] == 5
