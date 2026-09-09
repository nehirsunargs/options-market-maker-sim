from dataclasses import dataclass


@dataclass
class OptionInstrument:
    """
    A vanilla European option on some underlying, tradable as its own
    instrument_id in a Universe of OrderBooks (see multi_asset/universe.py).

    `expiry` is time to expiration in YEARS and is expected to be mutated
    (decremented) by the simulation clock as time passes."
    """
    id: str            # e.g. "AAPL_150C_30D" — used as the OrderBook key
    underlying: str    # e.g. "AAPL" — key into the stock's OrderBook / vol surface
    strike: float
    expiry: float      # years remaining, > 0. Mutated in place as the sim clock advances.
    right: str          # "C" or "P" (case-insensitive)
    multiplier: int = 100  # shares per contract, for P&L scaling

    def is_call(self) -> bool:
        return self.right.upper().startswith("C")

    def is_put(self) -> bool:
        return not self.is_call()

    def moneyness(self, spot: float) -> float:
        """K / S — >1 means the strike is above spot (OTM call / ITM put)."""
        return self.strike / spot

    def is_expired(self) -> bool:
        return self.expiry <= 0.0

    def intrinsic_value(self, spot: float) -> float:
        if self.is_call():
            return max(spot - self.strike, 0.0)
        return max(self.strike - spot, 0.0)

    def __repr__(self) -> str:
        return f"OptionInstrument({self.id}, K={self.strike}, T={self.expiry:.4f}, {self.right})"
