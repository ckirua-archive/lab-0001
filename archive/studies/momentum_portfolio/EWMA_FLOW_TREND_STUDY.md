# EWMA Flow Trend Study

## Protocol and Assumptions
- **Data:** local Kraken BTC, ETH, SOL, and HYPE raw trades, aligned and aggregated to five-minute price-VWAP bars through `raw_vwap_model.load()`.
- **Timing:** each decision happens after a completed five-minute bar, only every 24 bars (two hours). It trades at that boundary and receives only following-bar returns. All states are causal; the VWAP anchor deliberately excludes the just-closed bar.
- **Trend state:** direction requires positive slopes for a 12-bar EWMA measured over 6 bars, 48-bar EWMA over 24 bars, and 144-bar EWMA over 72 bars. Strength is their fixed 50%/30%/20% weighted per-bar log slope. This is a multi-horizon slope state, **not an EMA crossover**.
- **Entry confirmation:** signed 12-bar aggressor-volume imbalance and positive displacement from a prior 24-bar VWAP must both pass the configuration gate. They only permit entries in an established trend; selection is by volatility-adjusted trend strength, never raw flow ranking.
- **Risk-off and sizing:** hold cash when fewer than the configured number of assets have positive multi-horizon trend direction, or when no asset passes all gates. A 48-bar completed-return volatility ceiling filters entries; weight is `min(max weight, target volatility / realized volatility)`.
- **Costs:** 10 bps per unit of one-way turnover, including a terminal cash liquidation for each independently realizable fold. This proxies fees, spread, and slippage; market impact is not modeled.
- **Evaluation:** three chronological, contiguous and disjoint return folds after a 144-bar (12-hour) indicator warmup. Positions reset to cash at fold boundaries. Every configuration below was fixed before evaluation; no holdout or fold is used for model selection.

## Fixed Configurations

| Configuration | Min trend / bar | Min VWAP displacement | Min signed flow | Max 5m vol | Target 5m vol | Max weight | Trend breadth |
|---|---:|---:|---:|---:|---:|---:|---:|
| broad_trend_confirmation | 0.000% | 0.020% | 1.50% | 2.50% | 0.70% | 100% | 2 |
| moderate_trend_confirmation | 0.002% | 0.050% | 3.00% | 2.00% | 0.50% | 100% | 2 |
| selective_low_volatility_trend | 0.003% | 0.080% | 4.00% | 1.20% | 0.40% | 75% | 3 |

## Net-of-Cost Fold Results

| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Turnover | Terminal turnover | Trades | Rebalances | Risk-off rebalances | Entry-eligible rebalances | Mean invested weight | Estimated costs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_trend_confirmation | 1 | 2026-01-29 to 2026-02-18 | 2.32% | -9.21% | 62.00 | 0.00 | 51 | 235 | 192 | 36 | 15.3% | 6.20% |
| broad_trend_confirmation | 2 | 2026-02-18 to 2026-03-12 | -8.21% | -12.15% | 84.00 | 0.00 | 67 | 235 | 185 | 45 | 19.2% | 8.40% |
| broad_trend_confirmation | 3 | 2026-03-12 to 2026-03-31 | -5.56% | -8.40% | 66.00 | 0.00 | 57 | 235 | 191 | 36 | 15.3% | 6.60% |
| moderate_trend_confirmation | 1 | 2026-01-29 to 2026-02-18 | -0.00% | -10.60% | 58.00 | 0.00 | 50 | 235 | 192 | 34 | 14.5% | 5.80% |
| moderate_trend_confirmation | 2 | 2026-02-18 to 2026-03-12 | -7.54% | -11.51% | 83.42 | 0.00 | 67 | 235 | 185 | 45 | 19.1% | 8.34% |
| moderate_trend_confirmation | 3 | 2026-03-12 to 2026-03-31 | -3.68% | -6.58% | 61.59 | 0.00 | 53 | 235 | 191 | 34 | 14.4% | 6.16% |
| selective_low_volatility_trend | 1 | 2026-01-29 to 2026-02-18 | 1.95% | -6.57% | 24.00 | 0.00 | 29 | 235 | 213 | 18 | 5.8% | 2.40% |
| selective_low_volatility_trend | 2 | 2026-02-18 to 2026-03-12 | -5.75% | -8.68% | 46.32 | 0.00 | 53 | 235 | 201 | 33 | 10.5% | 4.63% |
| selective_low_volatility_trend | 3 | 2026-03-12 to 2026-03-31 | -4.17% | -5.85% | 34.27 | 0.00 | 41 | 235 | 205 | 26 | 8.3% | 3.43% |

## Acceptance Rule and Result

A fixed configuration is accepted only if all three net-of-cost chronological folds are positive **and** no fold has maximum drawdown below -20%.

REJECT: no fixed configuration achieved positive net return in all three chronological folds with worst-fold drawdown no deeper than 20%.

This fixed-rule backtest is evidence only for these historical folds, not a claim of deployable performance.
