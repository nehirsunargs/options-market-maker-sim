from .order import Order
from .options import black_scholes as bs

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


class OptionMarketMaker:
    """
    Quotes a two-sided market around the Black-Scholes theo price for a
    single OptionInstrument, skewing quotes away from theo as inventory
    builds up (the standard inventory-management technique: get more eager
    to trade back toward flat, less eager to add to an existing position).

    Meant to run against one dedicated OrderBook per option contract (see
    the Universe design in multi_asset/universe.py) — this class does not
    itself know about other instruments or about hedging; it just manages
    inventory and quotes for the one book it's pointed at.
    """
    def __init__(self, instrument, vol_surface, r=0.02, quantity=10,
                 base_spread_ticks=4, tick_size=0.01, inventory_skew_per_unit=0.0005,
                 max_inventory=None):
        self.instrument = instrument
        self.vol_surface = vol_surface
        self.r = r
        self.quantity = quantity
        self.base_spread_ticks = base_spread_ticks
        self.tick_size = tick_size
        self.inventory_skew_per_unit = inventory_skew_per_unit
        self.max_inventory = max_inventory  # optional hard cap; None = unbounded

        self.inventory = 0
        self.cash = 0.0             # running cash flow from fills: -price*qty*multiplier when we buy, +when we sell
        self._my_orders = {}       # order_id -> side ("buy"/"sell"), for orders currently resting
        self._last_seen_trade_idx = 0

    def _round_to_tick(self, price):
        return max(self.tick_size, round(price / self.tick_size) * self.tick_size)

    def theo_price(self, spot):
        iv = self.vol_surface.get_iv(self.instrument.strike, self.instrument.expiry, spot)
        return bs.price_instrument(spot, self.instrument, self.r, iv)

    def mark_to_market(self, spot):
        """
        Total economic value attributable to this MM's activity in this one
        instrument: mark-to-market value of current inventory, plus all cash
        collected/paid from fills so far. Starts at 0 (no position, no
        trades) and its change over time IS this instrument's contribution
        to the book's realized P&L — this is what analytics/pnl_attribution.py
        sums across every MM (plus the stock hedge leg) to get total wealth.
        """
        if self.instrument.is_expired():
            position_value = self.inventory * self.instrument.multiplier * self.instrument.intrinsic_value(spot)
        else:
            position_value = self.inventory * self.instrument.multiplier * self.theo_price(spot)
        return position_value + self.cash

    def record_fills(self, order_book):
        """
        Scan trade_history since the last check for fills against our
        resting orders, update inventory, and stop tracking any order
        that's now fully filled (no longer present in order_book.order_map).
        """
        new_trades = order_book.trade_history[self._last_seen_trade_idx:]
        for trade in new_trades:
            qty = trade["qty"]
            notional = qty * trade["price"] * self.instrument.multiplier
            if trade["buy_id"] in self._my_orders:
                self.inventory += qty
                self.cash -= notional   # we paid to buy
                if trade["buy_id"] not in order_book.order_map:
                    del self._my_orders[trade["buy_id"]]
            if trade["sell_id"] in self._my_orders:
                self.inventory -= qty
                self.cash += notional   # we received cash from selling
                if trade["sell_id"] not in order_book.order_map:
                    del self._my_orders[trade["sell_id"]]
        self._last_seen_trade_idx = len(order_book.trade_history)

    def _cancel_resting_orders(self, order_book):
        for order_id in list(self._my_orders.keys()):
            order_book.cancel(order_id)
            del self._my_orders[order_id]

    def refresh_quotes(self, order_book, spot, timestamp):
        """
        Cancel any stale resting quotes, recompute theo off the current
        spot, and post a fresh bid/ask skewed by current inventory.
        Returns (bid_order, ask_order), or (None, None) if the option has
        expired (T <= 0 — nothing to quote).
        """
        self.record_fills(order_book)   # pick up fills against the old quotes first
        self._cancel_resting_orders(order_book)

        if self.instrument.is_expired():
            return None, None

        if self.max_inventory is not None and abs(self.inventory) >= self.max_inventory:
            # at risk limit — stop quoting the side that would add to inventory
            pass  # still quote both sides here for simplicity; risk.py enforces hard limits at the book level

        theo = self.theo_price(spot)
        half_spread = self.base_spread_ticks * self.tick_size / 2.0
        # short inventory (negative) -> skew UP (more eager to buy back)
        # long inventory (positive)  -> skew DOWN (more eager to sell down to flat)
        skew = -self.inventory_skew_per_unit * self.inventory
        mid = theo + skew

        bid_price = self._round_to_tick(mid - half_spread)
        ask_price = self._round_to_tick(mid + half_spread)
        if ask_price <= bid_price:
            ask_price = bid_price + self.tick_size

        bid = Order(side="buy", price=bid_price, quantity=self.quantity,
                    type="limit", timestamp=timestamp, owner="MM")
        ask = Order(side="sell", price=ask_price, quantity=self.quantity,
                    type="limit", timestamp=timestamp, owner="MM")

        order_book.add_order(bid)
        order_book.add_order(ask)
        self._my_orders[bid.id] = "buy"
        self._my_orders[ask.id] = "sell"
        return bid, ask


class DeltaHedgeStrategy:
    """
    Emits a market order in the underlying's OrderBook to bring net delta
    (computed elsewhere, e.g. market_making/risk.py, across every option
    position) back toward zero. This class only knows about the hedge
    instrument's book — it doesn't compute Greeks itself.
    """
    def __init__(self, quantity_rounding=1, min_hedge_size=1):
        self.quantity_rounding = quantity_rounding
        self.min_hedge_size = min_hedge_size

    def generate_order(self, net_delta, timestamp):
        """
        net_delta > 0 means net long delta (e.g. from short puts / long calls)
        -> sell stock to flatten. net_delta < 0 -> buy stock to flatten.
        Returns None if the imbalance is too small to bother hedging.
        """
        qty = round(abs(net_delta) / self.quantity_rounding) * self.quantity_rounding
        if qty < self.min_hedge_size:
            return None
        side = "sell" if net_delta > 0 else "buy"
        return Order(side=side, price=None, quantity=int(qty), type="market",
                     timestamp=timestamp, owner="HEDGER")


class StockLiquidityProvider:
    """
    A simple two-sided passive quoter for the STOCK book only. Its entire
    job is to make sure DeltaHedgeStrategy's market orders always have
    real resting liquidity to trade against.
    """
    def __init__(self, quantity=500, spread_ticks=2, tick_size=0.01):
        self.quantity = quantity
        self.spread_ticks = spread_ticks
        self.tick_size = tick_size
        self._my_orders = {}   # order_id -> side, for orders currently resting

    def _round_to_tick(self, price):
        return max(self.tick_size, round(price / self.tick_size) * self.tick_size)

    def _cancel_resting_orders(self, order_book):
        for order_id in list(self._my_orders.keys()):
            order_book.cancel(order_id)
            del self._my_orders[order_id]

    def refresh_quotes(self, order_book, mid, timestamp):
        """
        Cancel stale quotes and post a fresh, large two-sided market
        centered on `mid`. Returns (bid_order, ask_order).
        """
        self._cancel_resting_orders(order_book)

        half_spread = self.spread_ticks * self.tick_size / 2.0
        bid_price = self._round_to_tick(mid - half_spread)
        ask_price = self._round_to_tick(mid + half_spread)
        if ask_price <= bid_price:
            ask_price = bid_price + self.tick_size

        bid = Order(side="buy", price=bid_price, quantity=self.quantity,
                    type="limit", timestamp=timestamp, owner="LIQUIDITY_PROVIDER")
        ask = Order(side="sell", price=ask_price, quantity=self.quantity,
                    type="limit", timestamp=timestamp, owner="LIQUIDITY_PROVIDER")

        order_book.add_order(bid)
        order_book.add_order(ask)
        self._my_orders[bid.id] = "buy"
        self._my_orders[ask.id] = "sell"
        return bid, ask
