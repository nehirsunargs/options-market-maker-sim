"""
Vol surface abstractions: given a strike (and later, an expiry), return the
implied vol to use for pricing that option.
"""

from dataclasses import dataclass


class VolSurface:
    def get_iv(self, strike: float, expiry: float, spot: float) -> float:
        raise NotImplementedError


@dataclass
class FlatVolSurface(VolSurface):
    """The Black-Scholes textbook assumption: one vol for every strike/expiry."""
    iv: float = 0.30

    def get_iv(self, strike: float, expiry: float, spot: float) -> float:
        return self.iv


@dataclass
class SkewVolSurface(VolSurface):
    """
    A simple parametric equity skew: IV rises for low strikes (OTM puts),
    is lowest near the money, and rises gently for high strikes (OTM calls).

    moneyness m = strike / spot
        iv(m) = atm_iv + skew_slope * (m - 1) + smile_curvature * (m - 1)^2

    With skew_slope < 0, IV increases as m falls below 1 (OTM puts richer)
    and decreases (more slowly) as m rises above 1 — the classic smirk.
    `term_slope` optionally raises IV for longer-dated expiries (contango).
    """
    atm_iv: float = 0.22
    skew_slope: float = -0.35
    smile_curvature: float = 0.25
    term_slope: float = 0.03   # iv added per year of expiry, crude term structure
    min_iv: float = 0.03

    def get_iv(self, strike: float, expiry: float, spot: float) -> float:
        m = strike / spot
        iv = self.atm_iv + self.skew_slope * (m - 1) + self.smile_curvature * (m - 1) ** 2
        iv += self.term_slope * expiry
        return max(iv, self.min_iv)
