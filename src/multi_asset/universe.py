"""
A Universe is a registry where one OrderBook for the underlying stock, and
one dedicated OrderBook per option instrument.
It doesn't run any simulation logic itself — see market_simulator.py for
the event loop that drives it.
"""

from ..order_book import OrderBook


class Universe:
    def __init__(self, stock_tick_size: float = 0.01):
        self.stock_book = OrderBook(tick_size=stock_tick_size)
        self.option_books = {}     # instrument_id -> OrderBook
        self.market_makers = {}    # instrument_id -> OptionMarketMaker

    def add_option(self, market_maker) -> OrderBook:
        """Register a new option, giving it its own dedicated OrderBook."""
        instrument_id = market_maker.instrument.id
        if instrument_id in self.market_makers:
            raise ValueError(f"instrument {instrument_id} already registered")
        book = OrderBook(tick_size=market_maker.tick_size)
        self.option_books[instrument_id] = book
        self.market_makers[instrument_id] = market_maker
        return book

    def current_holdings(self, spot: float):
        """
        Returns [(instrument, quantity, iv), ...] for every registered
        option, using each market maker's own inventory and vol surface —
        the exact format market_making.risk.aggregate_greeks expects.
        """
        holdings = []
        for mm in self.market_makers.values():
            iv = mm.vol_surface.get_iv(mm.instrument.strike, mm.instrument.expiry, spot)
            holdings.append((mm.instrument, mm.inventory, iv))
        return holdings
