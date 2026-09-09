"""
Runs a full multi-strike, delta-hedged options book for one trading day
(in 1-minute steps) and plots the book's net Greeks over time.

Run with:
    python3 -m examples.run_multi_asset_book
"""

import matplotlib.pyplot as plt

from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy
from src.options.instrument import OptionInstrument
from src.options.vol_surface import SkewVolSurface


def build_universe(spot=100.0):
    universe = Universe(stock_tick_size=0.01)
    surface = SkewVolSurface(atm_iv=0.28, skew_slope=-0.30, smile_curvature=0.20)
    strikes = [90, 95, 100, 105, 110]
    for k in strikes:
        for right in ("C", "P"):
            instrument = OptionInstrument(id=f"DEMO_{k}{right}", underlying="DEMO",
                                           strike=float(k), expiry=21 / 252, right=right)
            mm = OptionMarketMaker(instrument=instrument, vol_surface=surface, r=0.03,
                                    quantity=10, base_spread_ticks=6, tick_size=0.01,
                                    inventory_skew_per_unit=0.0008)
            universe.add_option(mm)
    return universe


def main():
    universe = build_universe()
    hedger = DeltaHedgeStrategy(min_hedge_size=1)

    # 1 trading day, 1-minute steps: dt in years = 1 / (252 trading days * 390 minutes/day)
    dt = 1 / (252 * 390)
    sim = MarketSimulator(universe, hedger, initial_stock_price=100.0, r=0.03,
                           t_end=390 * dt, dt=dt, stock_orders_per_step=8.0,
                           option_order_prob=0.25, seed=42)
    history = sim.run()

    t = [h["t"] * 252 * 390 for h in history]   # back to "minutes elapsed" for readability
    stock_mid = [h["stock_mid"] for h in history]
    option_delta = [h["greeks"]["delta"] for h in history]
    stock_position = [h["stock_position"] for h in history]
    net_exposure = [h["net_exposure"] for h in history]   # option_delta + stock_position
    gamma = [h["greeks"]["gamma"] for h in history]
    vega = [h["greeks"]["vega"] for h in history]
    theta = [h["greeks"]["theta"] / 252 for h in history]  # per trading day

    print(f"Final stock price: {stock_mid[-1]:.2f}")
    # NOTE: option delta alone is NOT "post-hedge" — hedging trades stock, which
    # never appears in aggregate_greeks (options only, by design). The quantity
    # that actually reflects hedging is net_exposure = option delta + stock_position.
    print(f"Final option delta (unhedged, options only): {option_delta[-1]:.2f}")
    print(f"Final stock position (from hedge fills): {stock_position[-1]:.2f}")
    print(f"Final net exposure (option delta + stock position): {net_exposure[-1]:.2f}")
    print(f"Final inventory by strike: {history[-1]['inventory']}")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    axes[0, 0].plot(t, stock_mid)
    axes[0, 0].set_title("Stock mid-price")

    axes[0, 1].plot(t, option_delta, label="Option delta (unhedged)", linewidth=0.9)
    axes[0, 1].plot(t, stock_position, label="Stock position (hedge)", linewidth=0.9)
    axes[0, 1].plot(t, net_exposure, label="Net exposure (post-hedge)", color="black", linewidth=1.3)
    axes[0, 1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 1].set_title("Option delta vs stock hedge vs true net exposure")
    axes[0, 1].legend(fontsize=7)

    axes[1, 0].plot(t, gamma, color="tab:green")
    axes[1, 0].set_title("Net gamma")

    axes[1, 1].plot(t, vega, color="tab:orange")
    axes[1, 1].set_title("Net vega")

    axes[2, 0].plot(t, theta, color="tab:red")
    axes[2, 0].set_title("Net theta (per day)")
    axes[2, 0].set_xlabel("Minutes elapsed")

    inv_by_strike = {iid: [h["inventory"][iid] for h in history] for iid in history[0]["inventory"]}
    for iid, series in inv_by_strike.items():
        axes[2, 1].plot(t, series, label=iid, linewidth=0.8)
    axes[2, 1].set_title("MM inventory by instrument")
    axes[2, 1].set_xlabel("Minutes elapsed")
    axes[2, 1].legend(fontsize=6, ncol=2)

    plt.tight_layout()
    plt.savefig("results/multi_asset_book.png", dpi=120)
    print("Saved results/multi_asset_book.png")
    plt.show()


if __name__ == "__main__":
    main()
