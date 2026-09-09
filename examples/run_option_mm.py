"""
Sanity-check the pricing math before wiring it into the OrderBook.

Sweeps spot price across a range for a single option and plots theo price
+ Greeks side by side. If gamma/vega don't peak at the strike, or delta
doesn't run smoothly from ~0 to ~1, something's wrong upstream of anything
resembling a market maker.

Run with:
    python3 -m examples.run_option_mm
"""

import numpy as np
import matplotlib.pyplot as plt

from src.options import black_scholes as bs
from src.options.instrument import OptionInstrument
from src.options.vol_surface import SkewVolSurface


def main():
    strike = 100.0
    expiry = 30 / 365   # 30 days to expiration, in years
    r = 0.03

    call = OptionInstrument(id="DEMO_100C_30D", underlying="DEMO", strike=strike, expiry=expiry, right="C")
    put = OptionInstrument(id="DEMO_100P_30D", underlying="DEMO", strike=strike, expiry=expiry, right="P")
    surface = SkewVolSurface(atm_iv=0.30, skew_slope=-0.35, smile_curvature=0.25)

    spots = np.linspace(70, 130, 200)
    call_price, put_price = [], []
    call_delta, put_delta = [], []
    gamma, vega, call_theta, put_theta = [], [], [], []

    for S in spots:
        iv = surface.get_iv(strike=strike, expiry=expiry, spot=S)
        call_price.append(bs.price_instrument(S, call, r, iv))
        put_price.append(bs.price_instrument(S, put, r, iv))

        cg = bs.greeks_instrument(S, call, r, iv)
        pg = bs.greeks_instrument(S, put, r, iv)
        call_delta.append(cg["delta"])
        put_delta.append(pg["delta"])
        gamma.append(cg["gamma"])          # identical for call/put by parity
        vega.append(cg["vega"])            # identical for call/put by parity
        call_theta.append(cg["theta"] / 365)   # per-day
        put_theta.append(pg["theta"] / 365)

    print(f"Straddle price at spot={strike}: "
          f"{call_price[len(spots)//2] + put_price[len(spots)//2]:.4f}")
    approx = 0.8 * strike * surface.get_iv(strike, expiry, strike) * (expiry ** 0.5)
    print(f"0.8*S*sigma*sqrt(T) rule-of-thumb estimate: {approx:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].plot(spots, call_price, label="Call")
    axes[0, 0].plot(spots, put_price, label="Put")
    axes[0, 0].axvline(strike, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 0].set_title("Price vs Spot")
    axes[0, 0].legend()

    axes[0, 1].plot(spots, call_delta, label="Call delta")
    axes[0, 1].plot(spots, put_delta, label="Put delta")
    axes[0, 1].axvline(strike, color="gray", linestyle="--", linewidth=0.8)
    axes[0, 1].set_title("Delta vs Spot")
    axes[0, 1].legend()

    axes[1, 0].plot(spots, gamma, label="Gamma", color="tab:green")
    ax2 = axes[1, 0].twinx()
    ax2.plot(spots, vega, label="Vega", color="tab:orange")
    axes[1, 0].axvline(strike, color="gray", linestyle="--", linewidth=0.8)
    axes[1, 0].set_title("Gamma (left) & Vega (right) vs Spot — both should peak at strike")
    axes[1, 0].set_ylabel("Gamma")
    ax2.set_ylabel("Vega")

    axes[1, 1].plot(spots, call_theta, label="Call theta/day")
    axes[1, 1].plot(spots, put_theta, label="Put theta/day")
    axes[1, 1].axvline(strike, color="gray", linestyle="--", linewidth=0.8)
    axes[1, 1].set_title("Theta per day vs Spot")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("results/greeks_sweep.png", dpi=120)
    print("Saved results/greeks_sweep.png")
    plt.show()


if __name__ == "__main__":
    main()
