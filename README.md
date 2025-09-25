# `lob-simulator`

A compact **event-driven Limit Order Book (LOB) simulator** in Python for experimenting with market microstructure and execution strategies.
This project models Poisson order arrivals, supports limit and market orders, and allows strategy testing with simple visualizations of mid-price and spread.

---

## **Features**

* Event-driven LOB simulator with price/time priority matching.
* Supports limit and market orders, partial fills, and FIFO queues.
* Built-in order arrival generators (Poisson arrivals, Gaussian price deviations).
* Strategy framework (`ImmediateMarketStrategy`, `PassiveLimitStrategy`).
* Snapshots for mid-price and spread over time.
* Visualization of market dynamics using matplotlib.

---

## **How It Works**

1. **OrderBook** (`order_book.py`)

   * Maintains bids and asks as deques keyed by price.
   * Supports:

     * Adding limit/market orders
     * Partial fills and FIFO matching
     * Canceling orders
   * Keeps `trade_history` for analysis.

2. **Order Generator** (`generators.py`)

   * Creates synthetic orders using:

     * Poisson arrival times
     * Market/limit order probabilities
     * Price perturbations around the current mid-price

3. **Simulator** (`simulator.py`)

   * Runs an event-driven loop:

     * Generate orders
     * Match in `OrderBook`
     * Record snapshots of mid-price and spread at intervals

4. **Strategies** (`strategies.py`)

   * **ImmediateMarketStrategy**: executes orders immediately at best available price.
   * **PassiveLimitStrategy**: places limit orders near current best bid/ask to provide liquidity.

5. **Visualization** (`visualize.py`)

   * Plots snapshots over time:

     * Mid-price evolution
     * Spread (ask - bid)

---

## **Running the Simulator**

Run the example with strategies and visualization:

```bash
python3 -m examples.run_strategies
```

This will:

* Run a short simulation with Poisson order arrivals
* Submit both market and passive strategy orders
* Print a snapshot of the top 5 bids and asks
* Generate plots of mid-price and spread

---

## **Sample Output**

**After strategies snapshot:**

```
{'bids': [(99.64, 6), (99.63, 14), (99.62, 39), (99.60000000000001, 13), (99.59, 2)],
 'asks': [(99.71000000000001, 8), (99.73, 167), (99.74000000000001, 145), (99.75, 111), (99.76, 114)]}
```

**Visualizations**
![Mid-price and Spread over Time](results/Figure_1.png)

---

## **Testing**

Run unit and integration tests:

```bash
python3 -m pytest tests/
```

Tests include:

* Matching logic correctness
* Partial fills and FIFO behavior
* Strategy order generation and book insertion

---

## **How to Use**

* Modify `lambda_rate` to change order arrival frequency
* Adjust `market_prob` to control aggressiveness of orders
* Use `PassiveLimitStrategy.offset_ticks` to test passive order positioning
* Analyze `trade_history` or `snapshots` for execution cost, slippage, and liquidity dynamics

---

## **Future Extensions**

* Support additional order types (iceberg, fill-or-kill)
* Reconstruct LOB from real market data
* Implement VWAP/TWAP execution strategies
* Add interactive dashboard using Streamlit or Dash
