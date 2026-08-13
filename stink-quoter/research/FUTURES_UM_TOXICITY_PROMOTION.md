# Binance USD-M toxicity — promotion note

**REJECT — no paper strategy and no deployment.**

The best fold-fitted simple score improved the entry-pack `live_like` result
from -$10.42 to +$1.13 and retained 89% of calibrated baseline net, but failed
the fold floor, +25%/+50% fee, pair LOO, bootstrap, threshold perturbation, and
exact live-service parity gates. It also underperformed the prior fee hurdle
(+$3.18 live-like, -$5.13 DD).

Historical Binance Vision `bookDepth` is sampled cumulative ±1–5% depth, not
BBO/L2/queue data. Forward collection of synchronized Binance UM aggTrade,
bookTicker, reconciled depth updates, Kraken book/ticker, and own-order clocks
is the next step. Do not enable the cleaner from these historical results.

No service, process, gateway, configuration, or live order was changed.
