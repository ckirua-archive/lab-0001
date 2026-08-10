# Raw-VWAP Market-Neutral Cross-Sectional Factor Study

## Protocol

- Assets: BTC, ETH, SOL, HYPE; five-minute bars built from local Kraken raw trades.
- Portfolio: dollar neutral (weights sum to zero) and normalized to gross exposure of 1.0 at every rebalance.
- Causality: features through completed bar $t$ produce a target executed at raw VWAP of $t+1$; that target earns the $t+1$ to $t+2$ return. There is no same-bar execution.
- Costs: 5.0 bps per leg per unit notional traded. Each fold starts flat and pays a final liquidation cost.
- Models were specified before evaluation and use no fitted parameters or fold-outcome selection. Folds are chronological, disjoint, and independently started flat.
- Acceptance rule (fixed): a model is accepted only if all three net-return folds are positive (and therefore its median fold return is positive).

## Results

| Model | Fold | Period (UTC) | Net PnL | Max drawdown | Turnover | Rebalances | Leg trades | Costs |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| short_horizon_reversal | 1 | 2026-01-29T17:35:00+00:00 to 2026-02-19T03:50:00+00:00 | -68.46% | -68.93% | 2615.21x | 5583 | 20765 | 7806.9 bps |
| short_horizon_reversal | 2 | 2026-02-19T03:50:00+00:00 to 2026-03-12T05:30:00+00:00 | -71.16% | -71.18% | 2716.52x | 5583 | 20897 | 7951.4 bps |
| short_horizon_reversal | 3 | 2026-03-12T05:30:00+00:00 to 2026-03-31T23:55:00+00:00 | -70.63% | -70.64% | 2647.76x | 5583 | 20779 | 7398.4 bps |
| **short_horizon_reversal conclusion** |  |  | mean -70.08% | worst -71.18% |  |  |  | **REJECT: fails the all-fold stability rule** |
| trend_and_flow | 1 | 2026-01-29T17:35:00+00:00 to 2026-02-19T03:50:00+00:00 | -48.02% | -49.34% | 1441.53x | 5583 | 20217 | 5515.3 bps |
| trend_and_flow | 2 | 2026-02-19T03:50:00+00:00 to 2026-03-12T05:30:00+00:00 | -61.29% | -61.34% | 1655.53x | 5583 | 20555 | 5229.7 bps |
| trend_and_flow | 3 | 2026-03-12T05:30:00+00:00 to 2026-03-31T23:55:00+00:00 | -58.57% | -58.92% | 1510.16x | 5583 | 20469 | 4988.9 bps |
| **trend_and_flow conclusion** |  |  | mean -55.96% | worst -61.34% |  |  |  | **REJECT: fails the all-fold stability rule** |
| multi_timeframe_momentum | 1 | 2026-01-29T17:35:00+00:00 to 2026-02-19T03:50:00+00:00 | -65.82% | -66.31% | 2121.23x | 5583 | 20631 | 6725.8 bps |
| multi_timeframe_momentum | 2 | 2026-02-19T03:50:00+00:00 to 2026-03-12T05:30:00+00:00 | -72.49% | -72.63% | 2320.63x | 5583 | 20812 | 6405.8 bps |
| multi_timeframe_momentum | 3 | 2026-03-12T05:30:00+00:00 to 2026-03-31T23:55:00+00:00 | -71.60% | -71.84% | 2205.17x | 5583 | 20682 | 6319.4 bps |
| **multi_timeframe_momentum conclusion** |  |  | mean -69.97% | worst -72.63% |  |  |  | **REJECT: fails the all-fold stability rule** |

## Conclusion

REJECT: no fixed model achieved positive net PnL in every chronological fold after stated costs.

Costs are a raw-VWAP execution proxy: the study charges a fixed per-leg taker-like fee on every gross notional change, but does not claim that the next-bar VWAP fully captures queue position, spread, market impact, or fill risk.
