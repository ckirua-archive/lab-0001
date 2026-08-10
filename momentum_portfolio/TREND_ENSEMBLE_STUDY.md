# Multi-Timeframe Trend Ensemble Study

## Assumptions and Causal Protocol
- **Data:** local Kraken BTC, ETH, SOL, and HYPE raw trades, aggregated by the existing loader to five-minute price-VWAP bars.
- **Timing:** each decision uses only the just-completed bar and preceding history. A target is set every 24 bars (two hours), turnover cost is charged, and only the next five-minute price-VWAP return is earned.
- **Trend permission:** HMA fast/slow and EWMA fast/slow log-price slopes supply four multi-timeframe votes. This is slope state, not an EMA crossover.
- **Entry trigger:** a trend-permitted asset also requires positive 24-bar VWAP displacement and positive 12-bar signed aggressor-flow confirmation. Flow is never used as a standalone ranking signal.
- **Ranking:** bounded, volatility-normalized continuous score: 75% HMA/EWMA slopes, 15% VWAP displacement, 10% flow. The score picks at most one long asset; otherwise the portfolio is cash.
- **Turnover:** retain an eligible holding unless a challenger clears a fixed score buffer. This and the two-hour schedule constrain turnover.
- **Costs:** 10 bps per unit of one-way turnover, an all-in fee/spread/slippage assumption; no market impact is modeled.
- **Evaluation:** three chronological, contiguous, disjoint folds after warmup. Each fold resets to cash. All configurations were fixed before evaluation; no fold is used to tune or select a model.

## Fixed Configurations

| Configuration | HMA windows | EWMA spans | Trend votes | Min VWAP displacement | Min flow | Min score | Switch buffer |
|---|---|---|---:|---:|---:|---:|---:|
| balanced_3_of_4 | 24/144 | 48/288 | 3/4 | 0.05% | 1.00% | 0.12 | 0.10 |
| slow_trend_3_of_4 | 48/288 | 96/384 | 3/4 | 0.05% | 1.00% | 0.10 | 0.12 |
| strict_4_of_4 | 24/144 | 48/288 | 4/4 | 0.10% | 2.00% | 0.18 | 0.08 |
| fast_slow_consensus | 12/96 | 24/192 | 3/4 | 0.03% | 1.50% | 0.14 | 0.15 |

## Net-of-Cost Results

| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Trades | Asset switches | Rebalances | Turnover | Estimated costs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| balanced_3_of_4 | 1 | 2026-01-30 to 2026-02-19 | -2.98% | -20.61% | 123 | 29 | 232 | 152.00 | 15.20% |
| balanced_3_of_4 | 2 | 2026-02-19 to 2026-03-12 | -13.05% | -18.64% | 129 | 24 | 232 | 153.00 | 15.30% |
| balanced_3_of_4 | 3 | 2026-03-12 to 2026-03-31 | -23.23% | -25.40% | 130 | 29 | 232 | 159.00 | 15.90% |
| slow_trend_3_of_4 | 1 | 2026-01-30 to 2026-02-19 | 1.64% | -17.12% | 106 | 22 | 232 | 128.00 | 12.80% |
| slow_trend_3_of_4 | 2 | 2026-02-19 to 2026-03-12 | -16.84% | -20.78% | 120 | 18 | 232 | 138.00 | 13.80% |
| slow_trend_3_of_4 | 3 | 2026-03-12 to 2026-03-31 | -23.56% | -25.36% | 121 | 22 | 232 | 143.00 | 14.30% |
| strict_4_of_4 | 1 | 2026-01-30 to 2026-02-19 | 3.91% | -13.39% | 75 | 13 | 232 | 88.00 | 8.80% |
| strict_4_of_4 | 2 | 2026-02-19 to 2026-03-12 | -5.55% | -9.21% | 86 | 10 | 232 | 96.00 | 9.60% |
| strict_4_of_4 | 3 | 2026-03-12 to 2026-03-31 | -14.87% | -16.87% | 96 | 11 | 232 | 107.00 | 10.70% |
| fast_slow_consensus | 1 | 2026-01-30 to 2026-02-19 | -2.78% | -21.09% | 118 | 24 | 232 | 142.00 | 14.20% |
| fast_slow_consensus | 2 | 2026-02-19 to 2026-03-12 | -17.47% | -21.41% | 132 | 19 | 232 | 151.00 | 15.10% |
| fast_slow_consensus | 3 | 2026-03-12 to 2026-03-31 | -20.47% | -27.77% | 145 | 30 | 232 | 175.00 | 17.50% |

## Acceptance Rule and Conclusion

A configuration is accepted only if every one of its three net-of-cost chronological folds is positive and no fold's maximum drawdown is worse than 20%.

REJECT: no fixed ensemble configuration was positive in every chronological fold with worst-fold drawdown no deeper than 20%.
