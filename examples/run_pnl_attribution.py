"""
Run with:
    python3 -m examples.run_pnl_attribution
"""

import matplotlib.pyplot as plt

from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy, StockLiquidityProvider
from src.options.instrument import OptionInstrument
from src.options.vol_surface import SkewVolSurface
from src.persistence.db import SimulationDB
from src.analytics.pnl_attribution import attribute_pnl, summarize


def build_universe():
    universe = Universe(stock_tick_size=0.01)
    surface = SkewVolSurface(atm_iv=0.28, skew_slope=-0.35, smile_curvature=0.25)
    for strike in (90, 95, 100, 105, 110):
        instrument = OptionInstrument(id=f"DEMO_{strike}C", underlying="DEMO",
                                       strike=float(strike), expiry=30 / 365, right="C")
        mm = OptionMarketMaker(instrument=instrument, vol_surface=surface, r=0.02,
                                quantity=10, base_spread_ticks=4, tick_size=0.01,
                                inventory_skew_per_unit=0.0008)
        universe.add_option(mm)
    return universe


def run_once(liquidity_provider, seed=11):
    universe = build_universe()
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=20 / 252, dt=1 / 252, stock_orders_per_step=40,
                           option_order_prob=0.6, seed=seed, liquidity_provider=liquidity_provider)
    history = sim.run()
    return universe, sim, history


def main():
    # --- BEFORE: no liquidity provider (the original thin-liquidity scenario) ---
    universe_before, sim_before, history_before = run_once(liquidity_provider=None)
    attribution_before = attribute_pnl(history_before, dt=sim_before.dt)
    summary_before = summarize(attribution_before)

    # --- AFTER: with a liquidity provider guaranteeing real depth for the hedge ---
    lp = StockLiquidityProvider(quantity=5000, spread_ticks=2, tick_size=0.01)
    universe, sim, history = run_once(liquidity_provider=lp)

    # --- persist the AFTER run ---
    db = SimulationDB("results/pnl_run.db")
    db.log_snapshots(history)
    db.log_universe_fills(universe)

    # --- real SQL queries against the persisted run ---
    worst_dd = db.worst_drawdown()
    worst_gamma_window = db.worst_gamma_exposure_window(window_steps=3)
    print(f"Worst drawdown: {worst_dd['drawdown']:.2f} at t={worst_dd['t']:.4f}")
    print(f"Highest 3-step avg |gamma| window centered near t={worst_gamma_window['t']:.4f} "
          f"(rolling avg |gamma| = {worst_gamma_window['rolling_avg_abs_gamma']:.1f})")
    print(f"Total fills logged: STOCK={len(db.fills_for_instrument('STOCK'))}, "
          f"DEMO_100C={len(db.fills_for_instrument('DEMO_100C'))}")

    # --- P&L attribution ---
    attribution = attribute_pnl(history, dt=sim.dt)
    summary = summarize(attribution)

    print("\n--- BEFORE (no liquidity provider) ---")
    print(f"Actual total P&L:      {summary_before['total_actual_pnl']:.2f}")
    print(f"Predicted (gamma+theta): {summary_before['total_predicted_pnl']:.2f}")
    print(f"  Gamma component:      {summary_before['total_gamma_component']:.2f}")
    print(f"  Theta component:      {summary_before['total_theta_component']:.2f}")
    print(f"Residual: {summary_before['total_residual']:.2f}")

    print("\n--- AFTER (with liquidity provider) ---")
    print(f"Actual total P&L:      {summary['total_actual_pnl']:.2f}")
    print(f"Predicted (gamma+theta): {summary['total_predicted_pnl']:.2f}")
    print(f"  Gamma component:      {summary['total_gamma_component']:.2f}")
    print(f"  Theta component:      {summary['total_theta_component']:.2f}")
    print(f"Residual: {summary['total_residual']:.2f}")

    # --- plot: before vs after ---
    t_before = [x * 252 for x in attribution_before["t"]]
    t_after = [x * 252 for x in attribution["t"]]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(t_before, attribution_before["actual_pnl"], label="Actual P&L (no liquidity provider)", color="tab:red")
    axes[0].plot(t_before, attribution_before["predicted_pnl"], label="Predicted", linestyle="--", color="tab:red", alpha=0.5)
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].set_title("BEFORE: thin stock liquidity — hedge underfills, residual = slippage cost")
    axes[0].legend()

    axes[1].plot(t_after, attribution["actual_pnl"], label="Actual P&L (with liquidity provider)", color="tab:green")
    axes[1].plot(t_after, attribution["predicted_pnl"], label="Predicted", linestyle="--", color="tab:green", alpha=0.5)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_title("AFTER: liquidity provider added — hedge fills completely")
    axes[1].set_xlabel("Trading day")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("results/pnl_attribution.png", dpi=120)
    print("\nSaved results/pnl_attribution.png")
    db.close()
    plt.show()


if __name__ == "__main__":
    main()
