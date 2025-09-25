from .order import Order

class ImmediateMarketStrategy:
    """
    Always execute at the best available price immediately.
    """
    def __init__(self, side="buy", quantity=10):
        self.side = side
        self.quantity = quantity

    def generate_order(self, timestamp):
        """
        Return a market order to execute immediately.
        """
        return Order(side=self.side, price=None, quantity=self.quantity, type="market", timestamp=timestamp)


class PassiveLimitStrategy:
    """
    Post a limit order at best bid/ask +/- offset ticks, hoping to get filled.
    """
    def __init__(self, side="buy", quantity=10, offset_ticks=1, tick_size=0.01):
        self.side = side
        self.quantity = quantity
        self.offset_ticks = offset_ticks
        self.tick_size = tick_size

    def generate_order(self, order_book, timestamp):
        """
        Generate a passive limit order based on current book.
        """
        if self.side == "buy":
            best_bid = order_book.best_bid()
            if best_bid is None:
                price = 100.0
            else:
                price = best_bid - self.offset_ticks * self.tick_size
            return Order(side="buy", price=price, quantity=self.quantity, type="limit", timestamp=timestamp)
        else:
            best_ask = order_book.best_ask()
            if best_ask is None:
                price = 100.0
            else:
                price = best_ask + self.offset_ticks * self.tick_size
            return Order(side="sell", price=price, quantity=self.quantity, type="limit", timestamp=timestamp)
