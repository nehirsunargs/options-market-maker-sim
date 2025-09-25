from src.simulator import Simulator
from src.visualize import plot_mid_and_spread

def run_demo():
    sim = Simulator(initial_price=100.0, lambda_rate=40.0, t_end=200.0, market_prob=0.18, seed=42)
    result = sim.run(record_interval=0.5)
    print("Trades:", len(result["trade_history"]))
    plot_mid_and_spread(result["snapshots"])

if __name__ == "__main__":
    run_demo()
