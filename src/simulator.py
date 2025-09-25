import random
import math
from .order_book import OrderBook
from .generators import sample_order

class Simulator:
    def __init__(self, initial_price=100.0, lambda_rate=50.0, t_end=100.0, tick_size=0.01,
                 market_prob=0.15, seed: int = None):
        """
        lambda_rate: average number of orders per unit time (Poisson)
        t_end: total time to simulate
        """
        if seed is not None:
            random.seed(seed)
        self.order_book = OrderBook(tick_size=tick_size)
        self.mid = initial_price
        self.lambda_rate = lambda_rate
        self.t_end = t_end
        self.market_prob = market_prob
        self.tick = tick_size
        self.time = 0.0
        self.snapshots = []   # list of (t, mid, spread)
        self.trade_history = self.order_book.trade_history

    def _update_mid_from_book(self):
        b = self.order_book.best_bid()
        a = self.order_book.best_ask()
        if b is not None and a is not None:
            self.mid = 0.5 * (b + a)

    def run(self, record_interval=1.0):
        next_record = 0.0
        while self.time < self.t_end:
            # sample next interarrival time
            dt = random.expovariate(self.lambda_rate)
            self.time += dt
            # get current mid estimate from book
            self._update_mid_from_book()
            order = sample_order(self.mid, self.time, market_prob=self.market_prob, tick_size=self.tick)
            self.order_book.add_order(order)
            # update mid if trade occurred
            if self.order_book.trade_history:
                last_trade = self.order_book.trade_history[-1]
                self.mid = last_trade["price"]
            # record periodic snapshot
            if self.time >= next_record:
                b = self.order_book.best_bid()
                a = self.order_book.best_ask()
                spread = (a - b) if (a is not None and b is not None) else None
                self.snapshots.append((self.time, self.mid, spread))
                next_record += record_interval
        return {
            "trade_history": self.order_book.trade_history,
            "snapshots": self.snapshots
        }
