"""
Thin SQLite persistence layer for a MarketSimulator run.

Typical usage:
    db = SimulationDB("results/run.db")
    for record in market_simulator's history-as-it's-produced (or after run()):
        db.log_snapshot(record)
    db.log_new_fills("STOCK", universe.stock_book.trade_history, since=0)
    for iid, book in universe.option_books.items():
        db.log_new_fills(iid, book.trade_history, since=0)
    db.close()
"""

import sqlite3
from pathlib import Path

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class SimulationDB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path)
        self.conn.executescript(_SCHEMA_PATH.read_text())
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ---------- writing ----------

    def log_snapshot(self, record: dict):
        """
        record: one dict from MarketSimulator.history, e.g.
            {"t": ..., "stock_mid": ..., "greeks": {...}, "stock_position": ...,
             "net_exposure": ..., "wealth": ..., "inventory": {...},
             "hedge_requested": ..., "hedge_filled": ...}
        """
        g = record["greeks"]
        self.conn.execute(
            """INSERT OR REPLACE INTO snapshots
               (t, stock_mid, net_delta, net_gamma, net_vega, net_theta,
                stock_position, net_exposure, wealth, hedge_requested, hedge_filled)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (record["t"], record["stock_mid"], g["delta"], g["gamma"], g["vega"], g["theta"],
             record["stock_position"], record["net_exposure"], record["wealth"],
             record["hedge_requested"], record["hedge_filled"]),
        )
        for instrument_id, qty in record["inventory"].items():
            self.conn.execute(
                "INSERT OR REPLACE INTO inventory (t, instrument_id, quantity) VALUES (?, ?, ?)",
                (record["t"], instrument_id, qty),
            )
        self.conn.commit()

    def log_snapshots(self, records):
        for record in records:
            self.log_snapshot(record)

    def log_new_fills(self, instrument_id: str, trade_history: list, since: int = 0) -> int:
        """
        Log trade_history[since:] (an OrderBook's own trade log — see
        order_book.py) tagged with which instrument it came from. Returns
        len(trade_history), the new "since" value to pass next time, so the
        caller can log incrementally during a run instead of only at the end.
        """
        new_trades = trade_history[since:]
        self.conn.executemany(
            """INSERT INTO fills (instrument_id, t, price, qty, buy_id, sell_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(instrument_id, tr["time"], tr["price"], tr["qty"], tr["buy_id"], tr["sell_id"])
             for tr in new_trades],
        )
        self.conn.commit()
        return len(trade_history)

    def log_universe_fills(self, universe, since: dict = None) -> dict:
        """
        Convenience: log new fills across the stock book and every option
        book in one call. `since` is {instrument_id: last_logged_count},
        returns the updated dict — pass it back in next time for incremental
        logging during a long run instead of one big flush at the end.
        """
        since = dict(since) if since else {}
        since["STOCK"] = self.log_new_fills("STOCK", universe.stock_book.trade_history,
                                             since.get("STOCK", 0))
        for iid, book in universe.option_books.items():
            since[iid] = self.log_new_fills(iid, book.trade_history, since.get(iid, 0))
        return since

    # ---------- reading / analytics queries ----------

    def snapshot_series(self):
        """All snapshot rows, ordered by time, as a list of sqlite3.Row."""
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.execute("SELECT * FROM snapshots ORDER BY t")
        rows = cur.fetchall()
        self.conn.row_factory = None
        return rows

    def drawdown_series(self):
        """
        Running drawdown on `wealth` using a window function: for each
        snapshot, how far below the running peak wealth-so-far are we.
        """
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.execute("""
            SELECT t, wealth,
                   wealth - MAX(wealth) OVER (
                       ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS drawdown
            FROM snapshots
            ORDER BY t
        """)
        rows = cur.fetchall()
        self.conn.row_factory = None
        return rows

    def worst_drawdown(self):
        """The single worst (most negative) point in drawdown_series(), or None if no data."""
        rows = self.drawdown_series()
        if not rows:
            return None
        return min(rows, key=lambda r: r["drawdown"])

    def worst_gamma_exposure_window(self, window_steps: int = 5):
        """
        Rolling average |net_gamma| over `window_steps` snapshots, returning
        the window with the highest average absolute gamma exposure — i.e.
        "when was this book most convexity-loaded," a real question a risk
        desk would ask a persisted run.
        """
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.execute(f"""
            SELECT t, net_gamma,
                   AVG(ABS(net_gamma)) OVER (
                       ORDER BY t ROWS BETWEEN {window_steps - 1} PRECEDING AND CURRENT ROW
                   ) AS rolling_avg_abs_gamma
            FROM snapshots
            ORDER BY t
        """)
        rows = cur.fetchall()
        self.conn.row_factory = None
        if not rows:
            return None
        return max(rows, key=lambda r: r["rolling_avg_abs_gamma"])

    def fills_for_instrument(self, instrument_id: str):
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.execute("SELECT * FROM fills WHERE instrument_id = ? ORDER BY t", (instrument_id,))
        rows = cur.fetchall()
        self.conn.row_factory = None
        return rows
