# Sums Greeks across every option position in a book into net delta,
# gamma, vega, and theta. This is what a hedger or risk dashboard should
# actually watch instead of tracking each strike/expiry individually.

from ..options import black_scholes as bs


def aggregate_greeks(holdings, spot: float, r: float) -> dict:
    """
    holdings: iterable of (instrument, quantity, iv) tuples.
    quantity is the signed number of contracts held (negative = short).

    Returns net delta/gamma/vega/theta across all holdings, scaled by
    quantity * multiplier. Delta is scaled to be directly comparable to
    a share count, so DeltaHedgeStrategy can use it as-is. Expired
    instruments are skipped.
    """
    total = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    for instrument, quantity, iv in holdings:
        if quantity == 0 or instrument.is_expired():
            continue
        g = bs.greeks_instrument(spot, instrument, r, iv)
        scale = quantity * instrument.multiplier
        for key in total:
            total[key] += scale * g[key]
    return total


def greeks_by_instrument(holdings, spot: float, r: float) -> dict:
    """
    Same as aggregate_greeks, but broken down per instrument instead of
    summed. Used for plotting Greek exposure by strike.
    """
    breakdown = {}
    for instrument, quantity, iv in holdings:
        if quantity == 0 or instrument.is_expired():
            breakdown[instrument.id] = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
            continue
        g = bs.greeks_instrument(spot, instrument, r, iv)
        scale = quantity * instrument.multiplier
        breakdown[instrument.id] = {key: scale * val for key, val in g.items()}
    return breakdown