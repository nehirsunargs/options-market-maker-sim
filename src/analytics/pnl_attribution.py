"""
Decomposes a simulated P&L series into the classic gamma-scalping
approximation for a delta-hedged position over one small time step dt,
given a stock move dS:

    step_pnl ~ 0.5 * Gamma * dS^2 + Theta * dt

This predicts P&L from the hedging argument alone. Actual wealth (see
MarketSimulator) also includes bid-ask spread income from fills and any
slippage from hedging in discrete steps instead of continuously. So:

    actual_pnl - predicted_pnl = spread income + hedging slippage
                                  + higher-order Greek effects not modeled here

For a market maker, that residual is often the more important number of
the two. It's the income from making markets, separate from the
volatility bet the classical formula describes, and in a well-run book
it's usually larger.
"""


def attribute_pnl(history: list, dt: float) -> dict:
    """
    history: MarketSimulator.history (list of per-step dicts with "t",
    "wealth", and "greeks" containing "gamma"/"theta").

    Returns a dict of parallel lists (all length len(history), first entry
    zero since there's no prior step to diff against):
        t, actual_pnl, predicted_pnl, gamma_component, theta_component, residual
    where actual_pnl/predicted_pnl/gamma_component/theta_component/residual
    are all CUMULATIVE sums (i.e. running total realized so far), so the
    last element of each is the whole run's total.

    Greeks used for step i's prediction are those from the END of step i-1
    (i.e. what the book's exposure was BEFORE the move that happens during
    step i) — using step i's own (post-move) Greeks would be predicting the
    move with information only available after it happened.
    """
    n = len(history)
    t = [h["t"] for h in history]
    actual_pnl = [0.0] * n
    predicted_pnl = [0.0] * n
    gamma_component = [0.0] * n
    theta_component = [0.0] * n
    residual = [0.0] * n

    for i in range(1, n):
        dS = history[i]["stock_mid"] - history[i - 1]["stock_mid"]
        gamma_prev = history[i - 1]["greeks"]["gamma"]
        theta_prev = history[i - 1]["greeks"]["theta"]   # annualized; theta_prev * dt = per-step decay

        step_gamma_pnl = 0.5 * gamma_prev * dS * dS
        step_theta_pnl = theta_prev * dt
        step_predicted = step_gamma_pnl + step_theta_pnl
        step_actual = history[i]["wealth"] - history[i - 1]["wealth"]

        gamma_component[i] = gamma_component[i - 1] + step_gamma_pnl
        theta_component[i] = theta_component[i - 1] + step_theta_pnl
        predicted_pnl[i] = predicted_pnl[i - 1] + step_predicted
        actual_pnl[i] = actual_pnl[i - 1] + step_actual
        residual[i] = actual_pnl[i] - predicted_pnl[i]

    return {
        "t": t,
        "actual_pnl": actual_pnl,
        "predicted_pnl": predicted_pnl,
        "gamma_component": gamma_component,
        "theta_component": theta_component,
        "residual": residual,
    }


def summarize(attribution: dict) -> dict:
    """Final cumulative values — the headline numbers for a run."""
    return {
        "total_actual_pnl": attribution["actual_pnl"][-1],
        "total_predicted_pnl": attribution["predicted_pnl"][-1],
        "total_gamma_component": attribution["gamma_component"][-1],
        "total_theta_component": attribution["theta_component"][-1],
        "total_residual": attribution["residual"][-1],
    }
