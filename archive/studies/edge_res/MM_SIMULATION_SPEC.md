# Conservative UM market-maker simulation

This is a **trade-through proxy**, not a queue/fill reconstruction. UM archives used here have aggregate trades and relative depth, but no historical best bid/ask, order updates, queue position, or maker fills.

At each one-minute decision time, fair value is the last observed aggregate-trade price. The strategy posts a bid and ask at explicit fractional offsets. A buy fill is inferred only if a later aggregate trade price is at or below the posted bid; a sell fill is inferred only if a later aggregate trade price is at or above the posted ask. Each side fills at most once per quote interval and every inferred fill pays the configured maker fee. Quotes expire at the next decision time. Inventory is marked at the final trade price; terminal inventory is forcibly closed at a configured taker-cost penalty.

This model can compare strategies under identical pessimistic assumptions. It cannot estimate real fill probability, queue priority, latency, or live PnL. Results must be labelled simulated proxy results.

Walk-forward tuning uses chronological train/validation/test folds. Parameters are selected only on train/validation and reported on untouched tests. Candidate signal: `hvn_lvn_location`; baseline uses no signal.
