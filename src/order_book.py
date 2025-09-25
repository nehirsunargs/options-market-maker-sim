from collections import deque
import bisect
from typing import Optional
from .order import Order

class OrderBook:
    def __init__(self, tick_size: float = 0.01):
        self.bids = {}       # price levels
        self.asks = {}
        self.bid_prices = [] # ascending list of bid prices
        self.ask_prices = [] # ascending list of ask prices
        self.order_map = {}  # order_id -> (side, price)
        self.trade_history = []  # list of dicts: {time, price, qty, buy_id, sell_id}
        self.tick_size = tick_size

    def best_bid(self) -> Optional[float]:
        return self.bid_prices[-1] if self.bid_prices else None

    def best_ask(self) -> Optional[float]:
        return self.ask_prices[0] if self.ask_prices else None

    def add_order(self, order: Order):
        """Add a limit or market order to the book and attempt to match."""
        if order.type == "market":
            self._match_market(order)
            return

        if order.side == "buy":
            # match against best asks while price crosses
            while order.quantity > 0 and self.ask_prices and order.price >= self.ask_prices[0]:
                self._match_at_price(order, self.ask_prices[0])
            # leftover goes into bids
            if order.quantity > 0:
                self._add_limit(order, self.bids, self.bid_prices, ascending=True)
        else:
            while order.quantity > 0 and self.bid_prices and order.price <= self.bid_prices[-1]:
                self._match_at_price(order, self.bid_prices[-1])
            if order.quantity > 0:
                self._add_limit(order, self.asks, self.ask_prices, ascending=True)

    def _match_market(self, order: Order):
        if order.side == "buy":
            while order.quantity > 0 and self.ask_prices:
                self._match_at_price(order, self.ask_prices[0])
        else:
            while order.quantity > 0 and self.bid_prices:
                self._match_at_price(order, self.bid_prices[-1])

    def _match_at_price(self, incoming: Order, price_level: float):
        """Match incoming order with the head of queue at price_level on opposite side."""
        if incoming.side == "buy":
            book = self.asks
            price_list = self.ask_prices
        else:
            book = self.bids
            price_list = self.bid_prices

        queue = book[price_level]
        maker = queue[0]
        traded_qty = min(incoming.quantity, maker.quantity)
        trade_price = price_level
        self.trade_history.append({
            "time": incoming.timestamp,
            "price": trade_price,
            "qty": traded_qty,
            "buy_id": incoming.id if incoming.side == "buy" else maker.id,
            "sell_id": maker.id if incoming.side == "buy" else incoming.id
        })
        incoming.quantity -= traded_qty
        maker.quantity -= traded_qty

        if maker.quantity == 0:
            queue.popleft()
            self.order_map.pop(maker.id, None)
            if not queue:
                # remove empty price level
                del book[price_level]
                # remove from price list
                idx = bisect.bisect_left(price_list, price_level)
                if idx < len(price_list) and price_list[idx] == price_level:
                    price_list.pop(idx)

    def _add_limit(self, order: Order, book: dict, price_list: list, ascending=True):
        """Add a leftover limit order into bids or asks."""
        price = order.price
        if price not in book:
            book[price] = deque()
            bisect.insort(price_list, price)  # price_list is ascending
        book[price].append(order)
        self.order_map[order.id] = (order.side, order.price)

    def cancel(self, order_id: int) -> bool:
        """Cancel order by id. Returns True if removed."""
        if order_id not in self.order_map:
            return False
        side, price = self.order_map[order_id]
        book = self.bids if side == "buy" else self.asks
        q = book.get(price)
        if not q:
            return False
        # remove the exact order from deque (O(n), fine for small sim)
        for idx, o in enumerate(q):
            if o.id == order_id:
                q.remove(o)
                self.order_map.pop(order_id, None)
                if not q:
                    # remove level
                    del book[price]
                    price_list = self.bid_prices if side == "buy" else self.ask_prices
                    i = bisect.bisect_left(price_list, price)
                    if i < len(price_list) and price_list[i] == price:
                        price_list.pop(i)
                return True
        return False

    def snapshot(self, depth=5):
        """Return top `depth` levels for bids and asks."""
        bids = []
        asks = []
        # bids: top-down (highest first)
        for p in reversed(self.bid_prices[-depth:]):
            total = sum(o.quantity for o in self.bids[p])
            bids.append((p, total))
        for p in self.ask_prices[:depth]:
            total = sum(o.quantity for o in self.asks[p])
            asks.append((p, total))
        return {"bids": bids, "asks": asks}
