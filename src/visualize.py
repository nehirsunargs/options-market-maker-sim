import matplotlib.pyplot as plt
import pandas as pd

def plot_mid_and_spread(snapshots):
    # snapshots, list of (t, mid, spread)
    df = pd.DataFrame(snapshots, columns=["t", "mid", "spread"]).set_index("t")
    fig, ax = plt.subplots(2, 1, figsize=(10,6), sharex=True)
    df["mid"].plot(ax=ax[0], title="Mid Price")
    df["spread"].plot(ax=ax[1], title="Spread (ask-bid)")
    plt.tight_layout()
    plt.show()
