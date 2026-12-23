-- One row per MarketSimulator.step() call. Greeks are stored as flat
-- columns (not JSON) specifically so aggregate queries — "what was our
-- worst net_exposure this run", drawdown windows, correlating gamma with
-- realized moves — are plain SQL rather than string-parsing a blob.
CREATE TABLE IF NOT EXISTS snapshots (
    t               REAL PRIMARY KEY,
    stock_mid       REAL NOT NULL,
    net_delta       REAL NOT NULL,
    net_gamma       REAL NOT NULL,
    net_vega        REAL NOT NULL,
    net_theta       REAL NOT NULL,
    stock_position  REAL NOT NULL,
    net_exposure    REAL NOT NULL,
    wealth          REAL NOT NULL,
    hedge_requested REAL NOT NULL,
    hedge_filled    REAL NOT NULL
);

-- One row per (timestamp, instrument) — the MM's inventory in that
-- instrument at that snapshot. Normalized rather than one-column-per-strike
-- so it scales to any number of instruments without a schema change.
CREATE TABLE IF NOT EXISTS inventory (
    t             REAL NOT NULL,
    instrument_id TEXT NOT NULL,
    quantity      REAL NOT NULL,
    PRIMARY KEY (t, instrument_id)
);

-- Every matched trade, across the stock book AND every option book,
-- tagged with which instrument's book it came from. buy_id/sell_id are the
-- Order.id values from order.py — join against a separately-logged
-- "which ids belonged to the MM" table if you need to attribute fills to
-- a specific strategy; for now this is the raw execution tape.
CREATE TABLE IF NOT EXISTS fills (
    fill_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    instrument_id TEXT NOT NULL,   -- 'STOCK' or an option instrument's id
    t             REAL NOT NULL,
    price         REAL NOT NULL,
    qty           REAL NOT NULL,
    buy_id        INTEGER NOT NULL,
    sell_id       INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_inventory_instrument ON inventory (instrument_id);
CREATE INDEX IF NOT EXISTS idx_fills_instrument ON fills (instrument_id);
CREATE INDEX IF NOT EXISTS idx_fills_time ON fills (t);
