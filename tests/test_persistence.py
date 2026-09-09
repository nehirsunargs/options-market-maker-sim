import pytest

from src.persistence.db import SimulationDB


def make_snapshot(t, stock_mid, delta=0, gamma=0, vega=0, theta=0,
                   stock_position=0, net_exposure=0, wealth=0,
                   hedge_requested=0, hedge_filled=0, inventory=None):
    return {
        "t": t, "stock_mid": stock_mid,
        "greeks": {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta},
        "stock_position": stock_position, "net_exposure": net_exposure, "wealth": wealth,
        "inventory": inventory or {}, "hedge_requested": hedge_requested, "hedge_filled": hedge_filled,
    }


def test_schema_applies_and_tables_exist():
    db = SimulationDB(":memory:")
    cur = db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {row[0] for row in cur.fetchall()}
    assert {"snapshots", "inventory", "fills"} <= tables
    db.close()


def test_log_snapshot_round_trips_correctly():
    db = SimulationDB(":memory:")
    record = make_snapshot(t=1.0, stock_mid=101.5, delta=250, gamma=30, vega=500, theta=-40,
                            stock_position=-250, net_exposure=0, wealth=12.5,
                            hedge_requested=250, hedge_filled=250,
                            inventory={"OPT1": 10, "OPT2": -5})
    db.log_snapshot(record)

    rows = db.snapshot_series()
    assert len(rows) == 1
    row = rows[0]
    assert row["t"] == 1.0
    assert row["stock_mid"] == 101.5
    assert row["net_delta"] == 250
    assert row["wealth"] == 12.5

    cur = db.conn.execute("SELECT instrument_id, quantity FROM inventory WHERE t = 1.0 ORDER BY instrument_id")
    inv = cur.fetchall()
    assert inv == [("OPT1", 10), ("OPT2", -5)]
    db.close()


def test_log_snapshots_bulk_and_ordering():
    db = SimulationDB(":memory:")
    records = [make_snapshot(t=float(i), stock_mid=100 + i, wealth=i * 2.0) for i in range(5)]
    db.log_snapshots(records)

    rows = db.snapshot_series()
    assert [r["t"] for r in rows] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [r["wealth"] for r in rows] == [0.0, 2.0, 4.0, 6.0, 8.0]
    db.close()


def test_log_new_fills_only_logs_the_new_slice():
    db = SimulationDB(":memory:")
    trade_history = [
        {"time": 0.1, "price": 100.0, "qty": 5, "buy_id": 1, "sell_id": 2},
        {"time": 0.2, "price": 100.5, "qty": 3, "buy_id": 3, "sell_id": 2},
    ]
    since = db.log_new_fills("STOCK", trade_history, since=0)
    assert since == 2

    trade_history.append({"time": 0.3, "price": 101.0, "qty": 1, "buy_id": 4, "sell_id": 3})
    since = db.log_new_fills("STOCK", trade_history, since=since)
    assert since == 3

    fills = db.fills_for_instrument("STOCK")
    assert len(fills) == 3
    assert fills[-1]["price"] == 101.0
    db.close()


def test_log_universe_fills_tracks_since_per_instrument():
    class FakeBook:
        def __init__(self, trades):
            self.trade_history = trades

    class FakeUniverse:
        def __init__(self):
            self.stock_book = FakeBook([{"time": 0.1, "price": 100.0, "qty": 1, "buy_id": 1, "sell_id": 2}])
            self.option_books = {
                "OPT1": FakeBook([{"time": 0.1, "price": 5.0, "qty": 2, "buy_id": 3, "sell_id": 4}])
            }

    universe = FakeUniverse()
    db = SimulationDB(":memory:")
    since = db.log_universe_fills(universe)
    assert since == {"STOCK": 1, "OPT1": 1}
    assert len(db.fills_for_instrument("STOCK")) == 1
    assert len(db.fills_for_instrument("OPT1")) == 1

    universe.stock_book.trade_history.append({"time": 0.2, "price": 100.5, "qty": 1, "buy_id": 5, "sell_id": 6})
    since = db.log_universe_fills(universe, since=since)
    assert since["STOCK"] == 2
    assert len(db.fills_for_instrument("STOCK")) == 2
    assert len(db.fills_for_instrument("OPT1")) == 1  # unchanged, no new option fills
    db.close()


def test_drawdown_series_computes_correct_running_drawdown():
    db = SimulationDB(":memory:")
    wealth_path = [0, 10, 5, 15, 8, 20, 3]   # peaks at 10, 15, 20; drawdowns at 5, 8, 3
    for i, w in enumerate(wealth_path):
        db.log_snapshot(make_snapshot(t=float(i), stock_mid=100.0, wealth=float(w)))

    dd = db.drawdown_series()
    drawdowns = [row["drawdown"] for row in dd]
    # peak-so-far at each point: 0,10,10,15,15,20,20 -> drawdown = wealth - peak
    assert drawdowns == pytest.approx([0, 0, -5, 0, -7, 0, -17])
    db.close()


def test_worst_drawdown_finds_the_minimum():
    db = SimulationDB(":memory:")
    wealth_path = [0, 10, 5, 15, 8, 20, 3]
    for i, w in enumerate(wealth_path):
        db.log_snapshot(make_snapshot(t=float(i), stock_mid=100.0, wealth=float(w)))

    worst = db.worst_drawdown()
    assert worst["t"] == 6.0
    assert worst["drawdown"] == pytest.approx(-17.0)
    db.close()


def test_worst_drawdown_on_empty_db_returns_none():
    db = SimulationDB(":memory:")
    assert db.worst_drawdown() is None
    db.close()


def test_worst_gamma_exposure_window_finds_highest_rolling_average():
    db = SimulationDB(":memory:")
    gammas = [1, 1, 1, 50, 60, 55, 2, 1]   # a clear spike in the middle
    for i, g in enumerate(gammas):
        db.log_snapshot(make_snapshot(t=float(i), stock_mid=100.0, gamma=float(g)))

    worst_window = db.worst_gamma_exposure_window(window_steps=3)
    # windows (avg of 3 consecutive): t=4 -> (1,50,60)/3=37, t=5 -> (50,60,55)/3=55 <- highest
    assert worst_window["t"] == 5.0
    db.close()


def test_context_manager_closes_connection():
    with SimulationDB(":memory:") as db:
        db.log_snapshot(make_snapshot(t=0.0, stock_mid=100.0))
        assert len(db.snapshot_series()) == 1
    # connection should now be closed
    with pytest.raises(Exception):
        db.conn.execute("SELECT 1")
