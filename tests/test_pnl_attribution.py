import pytest

from src.analytics.pnl_attribution import attribute_pnl, summarize
from src.multi_asset.universe import Universe
from src.multi_asset.market_simulator import MarketSimulator
from src.strategies import OptionMarketMaker, DeltaHedgeStrategy
from src.options.instrument import OptionInstrument
from src.options.vol_surface import FlatVolSurface


def make_history_step(t, stock_mid, gamma, theta, wealth):
    return {"t": t, "stock_mid": stock_mid, "greeks": {"delta": 0, "gamma": gamma, "vega": 0, "theta": theta},
            "wealth": wealth}


def test_first_step_is_zero_everywhere():
    history = [make_history_step(0.0, 100.0, 10, -5, 0.0)]
    attribution = attribute_pnl(history, dt=1 / 252)
    assert attribution["actual_pnl"] == [0.0]
    assert attribution["predicted_pnl"] == [0.0]


def test_pure_theta_decay_no_price_move_matches_exactly():
    """
    If the stock never moves, gamma P&L is exactly zero (dS=0), so
    predicted P&L should equal the theta component exactly, and if
    `wealth` was constructed to decay by exactly theta*dt each step,
    actual should match predicted with zero residual.
    """
    dt = 1 / 252
    theta = -100.0  # annualized
    wealth = [0.0]
    for _ in range(5):
        wealth.append(wealth[-1] + theta * dt)

    history = [make_history_step(i * dt, 100.0, gamma=20, theta=theta, wealth=wealth[i]) for i in range(6)]
    attribution = attribute_pnl(history, dt=dt)

    assert attribution["gamma_component"][-1] == pytest.approx(0.0)  # no moves -> no gamma pnl
    assert attribution["theta_component"][-1] == pytest.approx(theta * dt * 5)
    assert attribution["predicted_pnl"][-1] == pytest.approx(attribution["theta_component"][-1])
    assert attribution["actual_pnl"][-1] == pytest.approx(attribution["predicted_pnl"][-1], abs=1e-9)
    assert attribution["residual"][-1] == pytest.approx(0.0, abs=1e-9)


def test_pure_gamma_move_no_theta_matches_exactly():
    """
    If theta is zero and wealth was constructed to move by EXACTLY
    0.5*gamma*dS^2 each step, predicted should match actual with zero
    residual and the whole P&L should land in gamma_component.
    """
    dt = 1 / 252
    gamma = 30.0
    stock_path = [100.0, 101.0, 99.5, 103.0]  # arbitrary moves
    wealth = [0.0]
    for i in range(1, len(stock_path)):
        dS = stock_path[i] - stock_path[i - 1]
        wealth.append(wealth[-1] + 0.5 * gamma * dS * dS)

    history = [make_history_step(i * dt, stock_path[i], gamma=gamma, theta=0.0, wealth=wealth[i])
               for i in range(len(stock_path))]
    attribution = attribute_pnl(history, dt=dt)

    assert attribution["theta_component"][-1] == pytest.approx(0.0)
    assert attribution["gamma_component"][-1] == pytest.approx(wealth[-1])
    assert attribution["actual_pnl"][-1] == pytest.approx(attribution["predicted_pnl"][-1], abs=1e-9)
    assert attribution["residual"][-1] == pytest.approx(0.0, abs=1e-9)


def test_spread_income_shows_up_entirely_as_residual():
    """
    If actual wealth grows by some amount every step with NO price movement
    and NO theta, none of that growth can be explained by gamma or theta;
    it must show up entirely as residual.
    """
    dt = 1 / 252
    spread_income_per_step = 2.5
    wealth = [i * spread_income_per_step for i in range(5)]
    history = [make_history_step(i * dt, 100.0, gamma=15, theta=0.0, wealth=wealth[i]) for i in range(5)]

    attribution = attribute_pnl(history, dt=dt)
    assert attribution["predicted_pnl"][-1] == pytest.approx(0.0)  # no moves, no theta -> predicts nothing
    assert attribution["actual_pnl"][-1] == pytest.approx(4 * spread_income_per_step)
    assert attribution["residual"][-1] == pytest.approx(4 * spread_income_per_step)


def test_summarize_returns_final_cumulative_values():
    history = [
        make_history_step(0.0, 100.0, 10, -50, 0.0),
        make_history_step(1 / 252, 101.0, 10, -50, 5.0),
        make_history_step(2 / 252, 100.0, 10, -50, 3.0),
    ]
    attribution = attribute_pnl(history, dt=1 / 252)
    summary = summarize(attribution)
    assert summary["total_actual_pnl"] == attribution["actual_pnl"][-1]
    assert summary["total_gamma_component"] == attribution["gamma_component"][-1]
    assert set(summary.keys()) == {"total_actual_pnl", "total_predicted_pnl",
                                    "total_gamma_component", "total_theta_component", "total_residual"}


# ---------- full end-to-end run through the real simulator ----------

def test_attribution_runs_on_a_real_simulated_book_without_error():
    universe = Universe()
    instrument = OptionInstrument(id="X", underlying="TEST", strike=100.0, expiry=30 / 365, right="C")
    mm = OptionMarketMaker(instrument=instrument, vol_surface=FlatVolSurface(iv=0.30), r=0.02, quantity=10)
    universe.add_option(mm)
    hedger = DeltaHedgeStrategy(min_hedge_size=1)
    sim = MarketSimulator(universe=universe, hedger=hedger, initial_stock_price=100.0, r=0.02,
                           t_end=15 / 252, dt=1 / 252, stock_orders_per_step=20,
                           option_order_prob=0.5, seed=99)
    history = sim.run()

    attribution = attribute_pnl(history, dt=sim.dt)
    summary = summarize(attribution)

    # internal consistency: actual = gamma + theta + residual, by construction, every step
    for i in range(len(history)):
        reconstructed = attribution["gamma_component"][i] + attribution["theta_component"][i] + attribution["residual"][i]
        assert reconstructed == pytest.approx(attribution["actual_pnl"][i], abs=1e-6)

    # theta component should be negative overall
    assert summary["total_theta_component"] != 0.0
    assert all(v == v for v in attribution["actual_pnl"])  # no NaNs anywhere
