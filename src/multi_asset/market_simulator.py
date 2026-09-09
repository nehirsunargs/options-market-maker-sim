"""
Orchestrates a Universe on one shared clock, in fixed time steps of `dt`
(in the same units as OptionInstrument.expiry — years, so e.g. dt=1/252
is one trading day). Each step:

    1. Simulates stock order flow (mirrors simulator.Simulator's own
       Poisson-arrival loop, but scoped to one dt slice at a time so it
       can interleave with the options side).
    2. Ages every option's time-to-expiration by dt.
    3. Has each OptionMarketMaker refresh its quotes off the new spot,
       optionally lets a synthetic "taker" order arrive and cross them.
    4. Aggregates Greeks across the whole book (market_making.risk) and
       asks the DeltaHedgeStrategy to flatten net delta with a stock trade.
    5. Records a snapshot for later analysis/plotting.

This is a deliberately simple discrete-time loop rather than a fully
merged multi-stream event-driven engine (which would need a priority
queue of next-event times across every book), which is a reasonable 
simplification for a research sim, and a natural place to extend later 
if finer-grained event ordering matters.
"""

import random

from ..generators import sample_order
from ..market_making.risk import aggregate_greeks


class MarketSimulator:
    def __init__(self, universe, hedger, initial_stock_price: float, r: float,
                 t_end: float, dt: float = 1 / 252, stock_orders_per_step: float = 5.0,
                 option_order_prob: float = 0.3, market_prob: float = 0.15, seed: int = None,
                 liquidity_provider=None):
        """
        stock_orders_per_step: EXPECTED number of stock orders arriving
        during one dt slice (not an annualized rate) — this keeps the
        parameter meaningful no matter what units dt is in (a day, a
        minute, etc.), avoiding a unit mismatch between an annualized
        Poisson rate and a sub-day dt.

        liquidity_provider: optional StockLiquidityProvider (see
        strategies.py). When given, it refreshes a large two-sided quote
        in the stock book every step, right before the hedge order fires,
        so DeltaHedgeStrategy always has real depth to trade against.
        """
        if seed is not None:
            random.seed(seed)
        self.universe = universe
        self.hedger = hedger
        self.r = r
        self.t_end = t_end
        self.dt = dt
        self.stock_orders_per_step = stock_orders_per_step
        self.option_order_prob = option_order_prob
        self.market_prob = market_prob
        self.liquidity_provider = liquidity_provider

        self.time = 0.0
        self.stock_mid = initial_stock_price
        self.stock_position = 0.0  # shares held from hedge fills; option delta ALONE never
                                    # reflects hedging — this is the other half of net exposure
        self.stock_cash = 0.0      # running cash flow from hedge fills, for wealth/P&L accounting
        self.history = []   # list of dicts: t, stock_mid, greeks, inventory, hedge_trade

    def _update_stock_mid(self):
        b = self.universe.stock_book.best_bid()
        a = self.universe.stock_book.best_ask()
        if b is not None and a is not None:
            self.stock_mid = 0.5 * (b + a)
        elif self.universe.stock_book.trade_history:
            self.stock_mid = self.universe.stock_book.trade_history[-1]["price"]

    def _simulate_stock_flow(self):
        """
        Poisson arrivals within this dt slice, mirroring simulator.Simulator's
        loop. The exponential rate is stock_orders_per_step / dt so that, on
        average, stock_orders_per_step orders arrive per step regardless of
        what units dt happens to be in.
        """
        if self.stock_orders_per_step <= 0:
            return

        t_local = 0.0
        tick = self.universe.stock_book.tick_size
        rate = self.stock_orders_per_step / self.dt
        while True:
            t_local += random.expovariate(rate)
            if t_local >= self.dt:
                break
            order = sample_order(self.stock_mid, self.time + t_local,
                                  market_prob=self.market_prob, tick_size=tick)
            self.universe.stock_book.add_order(order)
            self._update_stock_mid()

    def step(self):
        self.time += self.dt

        self._simulate_stock_flow()

        for mm in self.universe.market_makers.values():
            mm.instrument.expiry = max(0.0, mm.instrument.expiry - self.dt)
            book = self.universe.option_books[mm.instrument.id]

            mm.refresh_quotes(book, spot=self.stock_mid, timestamp=self.time)

            if not mm.instrument.is_expired() and random.random() < self.option_order_prob:
                theo = mm.theo_price(self.stock_mid)
                taker = sample_order(theo, self.time, market_prob=0.5, tick_size=mm.tick_size)
                taker.owner = "TAKER"
                book.add_order(taker)

            mm.record_fills(book)

        if self.liquidity_provider is not None:
            self.liquidity_provider.refresh_quotes(self.universe.stock_book, mid=self.stock_mid, timestamp=self.time)
            self._update_stock_mid()

        holdings = self.universe.current_holdings(self.stock_mid)
        greeks = aggregate_greeks(holdings, spot=self.stock_mid, r=self.r)

        # net exposure BEFORE hedging = option delta + whatever stock we already hold
        pre_hedge_net_exposure = greeks["delta"] + self.stock_position

        hedge_order = self.hedger.generate_order(net_delta=pre_hedge_net_exposure, timestamp=self.time)
        hedge_requested = 0
        hedge_filled = 0
        if hedge_order is not None:
            hedge_requested = hedge_order.quantity
            pre_trade_idx = len(self.universe.stock_book.trade_history)
            self.universe.stock_book.add_order(hedge_order)
            # Scan only the trades this specific order caused (matched on its
            # own id), since other unrelated stock flow may also have traded
            # in between — this gives both the true filled quantity AND the
            # actual execution price(s), needed for real cash-flow accounting
            # (a market order can walk through several price levels).
            new_trades = self.universe.stock_book.trade_history[pre_trade_idx:]
            cash_delta = 0.0
            for trade in new_trades:
                notional = trade["qty"] * trade["price"]
                if trade["buy_id"] == hedge_order.id:
                    hedge_filled += trade["qty"]
                    cash_delta -= notional
                elif trade["sell_id"] == hedge_order.id:
                    hedge_filled += trade["qty"]
                    cash_delta += notional
            signed_fill = hedge_filled if hedge_order.side == "buy" else -hedge_filled
            self.stock_position += signed_fill
            self.stock_cash += cash_delta
            self._update_stock_mid()
            # recompute post-hedge OPTION greeks so the snapshot reflects the new spot —
            # note this does NOT change because of the hedge itself (hedging trades
            # stock, not options); it only moves if the hedge trade itself moved stock_mid
            greeks = aggregate_greeks(self.universe.current_holdings(self.stock_mid),
                                       spot=self.stock_mid, r=self.r)

        net_exposure = greeks["delta"] + self.stock_position

        option_mtm = sum(mm.mark_to_market(self.stock_mid) for mm in self.universe.market_makers.values())
        stock_mtm = self.stock_position * self.stock_mid + self.stock_cash
        wealth = option_mtm + stock_mtm   # total realized + unrealized P&L, starting from 0

        self.history.append({
            "t": self.time,
            "stock_mid": self.stock_mid,
            "greeks": greeks,
            "stock_position": self.stock_position,
            "net_exposure": net_exposure,   # option delta + stock position — the TRUE hedged quantity
            "wealth": wealth,               # total mark-to-market P&L (options + stock + all cash flows)
            "inventory": {iid: mm.inventory for iid, mm in self.universe.market_makers.items()},
            "hedge_requested": hedge_requested,
            "hedge_filled": hedge_filled,
            "hedged": hedge_filled > 0,
        })

    def run(self):
        while self.time < self.t_end:
            self.step()
        return self.history
