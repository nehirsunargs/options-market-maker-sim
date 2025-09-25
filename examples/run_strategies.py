import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.simulator import Simulator
from src.strategies import ImmediateMarketStrategy, PassiveLimitStrategy
from src.visualize import plot_mid_and_spread

def run():
    sim = Simulator(initial_price=100.0, lambda_rate=40.0, t_end=100.0, market_prob=0.15, seed=42)
    # run base simulation
    result = sim.run(record_interval=0.5)

    # submit strategy orders at time t_end + 1
    t_now = sim.time + 1.0
    market_strategy = ImmediateMarketStrategy(side="buy", quantity=20)
    passive_strategy = PassiveLimitStrategy(side="buy", quantity=20, offset_ticks=2)

    # generate and add orders
    ob = sim.order_book
    ob.add_order(market_strategy.generate_order(timestamp=t_now))
    ob.add_order(passive_strategy.generate_order(ob, timestamp=t_now))

    print("After strategies:")
    print(ob.snapshot(depth=5))

    # visualize mid-price and spread
    plot_mid_and_spread(result["snapshots"])

if __name__ == "__main__":
    run()
