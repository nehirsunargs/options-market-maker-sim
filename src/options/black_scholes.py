"""
Black-Scholes-Merton pricing and Greeks for vanilla European options,
plus an implied-vol solver.

Convention used throughout:
    S     = spot price of the underlying
    K     = strike price
    T     = time to expiration, in years (must be > 0)
    r     = continuously-compounded risk-free rate (annualized, e.g. 0.05)
    sigma = annualized volatility (e.g. 0.30 for 30%)
    q     = continuous dividend yield (annualized). Defaults to 0.

All Greeks are returned "per 1.00 of the input," e.g. vega is the price
change for a 1.00 (100 percentage point) change in sigma — divide by 100
yourself if you want "per 1 vol point" (the market convention), and by
365 if you want theta "per calendar day" instead of "per year."
"""

import math
from .instrument import OptionInstrument


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0):
    if T <= 0 or sigma <= 0:
        raise ValueError(f"T and sigma must be > 0 (got T={T}, sigma={sigma})")
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def price(S: float, K: float, T: float, r: float, sigma: float, right: str, q: float = 0.0) -> float:
    """Black-Scholes-Merton price of a vanilla European call or put."""
    if T <= 0:
        # expired — value is pure intrinsic
        return max(S - K, 0.0) if right.upper().startswith("C") else max(K - S, 0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if right.upper().startswith("C"):
        return S * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * _norm_cdf(-d2) - S * math.exp(-q * T) * _norm_cdf(-d1)


def price_instrument(spot: float, instrument: OptionInstrument, r: float, sigma: float, q: float = 0.0) -> float:
    """Convenience wrapper that reads strike/expiry/right off an OptionInstrument."""
    return price(spot, instrument.strike, instrument.expiry, r, sigma, instrument.right, q)


def greeks(S: float, K: float, T: float, r: float, sigma: float, right: str, q: float = 0.0) -> dict:
    """
    Returns {delta, gamma, vega, theta, rho} as a dict.

    - delta: call in [0, e^-qT], put in [-e^-qT, 0]
    - gamma, vega: identical for call and put (put-call parity: d(C-P)/dS=1, d(C-P)/dsigma=0)
    - theta: returned in "per year" units (negative = value decaying). Divide by 365 for "per day."
    - vega:  returned "per 1.00 of sigma". Divide by 100 for the market convention "per vol point."
    """
    is_call = right.upper().startswith("C")

    if T <= 0:
        # expired option has zero gamma/vega/theta; delta is a step function at the strike
        intrinsic_delta = (1.0 if S > K else 0.0) if is_call else (-1.0 if S < K else 0.0)
        return {"delta": intrinsic_delta, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_t = math.sqrt(T)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t

    if is_call:
        delta = disc_q * _norm_cdf(d1)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt_t)
            - r * K * disc_r * _norm_cdf(d2)
            + q * S * disc_q * _norm_cdf(d1)
        )
        rho = K * T * disc_r * _norm_cdf(d2)
    else:
        delta = -disc_q * _norm_cdf(-d1)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * sqrt_t)
            + r * K * disc_r * _norm_cdf(-d2)
            - q * S * disc_q * _norm_cdf(-d1)
        )
        rho = -K * T * disc_r * _norm_cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def greeks_instrument(spot: float, instrument: OptionInstrument, r: float, sigma: float, q: float = 0.0) -> dict:
    """Convenience wrapper that reads strike/expiry/right off an OptionInstrument."""
    return greeks(spot, instrument.strike, instrument.expiry, r, sigma, instrument.right, q)


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    right: str,
    q: float = 0.0,
    initial_guess: float = 0.3,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """
    Back out implied vol from a market price via Newton-Raphson (using vega
    as the derivative), falling back to bisection if Newton misbehaves
    (e.g. vega ~ 0 far OTM, or it steps into a negative sigma).

    Raises ValueError if the market price is outside the arbitrage-free
    bounds for the option (e.g. below intrinsic value), since no sigma
    can produce it.
    """
    intrinsic = max(S - K, 0.0) if right.upper().startswith("C") else max(K - S, 0.0)
    if market_price < intrinsic - 1e-9:
        raise ValueError(
            f"market_price ({market_price}) is below intrinsic value ({intrinsic}) — "
            "no implied vol exists for this input, check for a stale/bad quote."
        )

    sigma = initial_guess
    for _ in range(max_iter):
        try:
            model_price = price(S, K, T, r, sigma, right, q)
            vega = greeks(S, K, T, r, sigma, right, q)["vega"]
        except ValueError:
            break

        diff = model_price - market_price
        if abs(diff) < tol:
            return sigma
        if vega < 1e-8:
            break  # Newton step would be unstable — fall through to bisection
        sigma -= diff / vega
        if sigma <= 0:
            break  # stepped into an invalid region — fall through to bisection

    # Bisection fallback: robust, slower, guaranteed to converge on a monotonic function
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        model_price = price(S, K, T, r, mid, right, q)
        if abs(model_price - market_price) < tol:
            return mid
        if model_price > market_price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
