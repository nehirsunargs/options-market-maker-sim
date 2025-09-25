import random
from .order import Order

def sample_side():
    return "buy" if random.random() < 0.5 else "sell"

def sample_quantity(avg=10):
    # skewed toward small
    return max(1, int(random.expovariate(1.0/avg)))

def sample_limit_price(mid_price, tick_size=0.01, sigma_ticks=5):
    # normal around mid_price, then round to tick
    price = random.gauss(mid_price, sigma_ticks * tick_size)
    price = max(0.01, round(price / tick_size) * tick_size)
    return price

def sample_order(mid_price, timestamp, market_prob=0.2, tick_size=0.01):
    side = sample_side()
    is_market = random.random() < market_prob
    qty = sample_quantity()
    if is_market:
        return Order(side=side, price=None, quantity=qty, type="market", timestamp=timestamp)
    else:
        price = sample_limit_price(mid_price, tick_size)
        return Order(side=side, price=price, quantity=qty, type="limit", timestamp=timestamp)
