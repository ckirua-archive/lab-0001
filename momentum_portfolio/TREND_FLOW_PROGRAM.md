# Trend-Flow Program

## Decision

**No strategy is accepted.** All 16 configurations were fixed before their respective evaluations and were rejected under the same conjunctive rule: every net-of-cost chronological fold must be positive **and** the worst fold maximum drawdown (MDD) must be no worse than -20%. These are multi-timeframe trend-permission and entry models—not moving-average crossover rules. HMA and EWMA states use completed-bar slopes; flow and VWAP act as entry gates (or a bounded ensemble-score component), never as a standalone raw-flow ranking signal.

## Common raw-trade input and evaluation basis

| Item | Evidence used by all studies |
|---|---|
| Universe | Local Kraken raw trades for BTC, ETH, SOL, and HYPE. |
| Bar construction | Existing `raw_vwap_model.load()` aggregation to common five-minute raw-/price-VWAP bars; the HMA output also identifies volume and signed-volume flow observations. |
| Sample | 17,036 common five-minute bars, 2026-01-28T15:05:00Z–2026-03-31T23:55:00Z. |
| Decision/execution | State is computed only after a completed bar from that bar and earlier history. Targets are set every 24 bars (two hours), pay 10 bps per unit of one-way turnover, and earn only following-bar VWAP returns. HMA states this explicitly as execution at the raw VWAP of $t+1$ with returns from $t+1$ onward. |
| Fold discipline | Each study uses three chronological, contiguous, disjoint return folds after its indicator warmup; folds start from cash. HMA and EWMA explicitly charge the forced/terminal cash exit. No fold or holdout was used to fit, select, or tune a configuration. |
| Cost scope | The 10 bps assumption proxies fees, spread, and slippage; market impact is not modeled where stated (EWMA and ensemble). |

The differing warmups produce different fold boundaries, so the tables below are within-study results, not a like-for-like cross-study ranking.

## Fixed model families and configurations

### HMA trend-pullback (nine configurations)

**Permission and entry.** On log raw-VWAP, price must be above both trailing HMAs; each HMA must have a positive two-hour slope and the state must persist for the current and prior two decision points. This computes no HMA crossover. An eligible asset enters after either a qualifying one-hour VWAP pullback recovers to the preceding one-hour VWAP, or preceding 15-minute signed flow is at least 0.10 while price remains within the threshold below VWAP. Five-minute flow is signed volume / total volume, with preceding three-bar mean confirmation. The portfolio is long-only, equal-weights every triggered permitted asset, or holds cash.

| Configuration | Fast / slow HMA | Pullback threshold |
|---|---:|---:|
| `hma_2h_8h_pullback_25bps` | 24 / 96 bars (2h / 8h) | 25 bps |
| `hma_2h_8h_pullback_50bps` | 24 / 96 bars (2h / 8h) | 50 bps |
| `hma_2h_8h_pullback_100bps` | 24 / 96 bars (2h / 8h) | 100 bps |
| `hma_4h_16h_pullback_25bps` | 48 / 192 bars (4h / 16h) | 25 bps |
| `hma_4h_16h_pullback_50bps` | 48 / 192 bars (4h / 16h) | 50 bps |
| `hma_4h_16h_pullback_100bps` | 48 / 192 bars (4h / 16h) | 100 bps |
| `hma_6h_24h_pullback_25bps` | 72 / 288 bars (6h / 24h) | 25 bps |
| `hma_6h_24h_pullback_50bps` | 72 / 288 bars (6h / 24h) | 50 bps |
| `hma_6h_24h_pullback_100bps` | 72 / 288 bars (6h / 24h) | 100 bps |

HMA folds: 2026-01-29T22:45Z–2026-02-19T08:00Z; 2026-02-19T08:00Z–2026-03-12T07:05Z; 2026-03-12T07:05Z–2026-03-31T23:50Z. Values are net return / MDD.

| Configuration | Fold 1 | Fold 2 | Fold 3 | Mean return | Positive folds | Worst MDD | Total turnover | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hma_2h_8h_pullback_25bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | REJECT |
| `hma_2h_8h_pullback_50bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | REJECT |
| `hma_2h_8h_pullback_100bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | REJECT |
| `hma_4h_16h_pullback_25bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | REJECT |
| `hma_4h_16h_pullback_50bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | REJECT |
| `hma_4h_16h_pullback_100bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | REJECT |
| `hma_6h_24h_pullback_25bps` | -0.75% / -0.75% | -2.43% / -2.57% | -1.63% / -1.63% | -1.60% | 0/3 | -2.57% | 19.00x | REJECT |
| `hma_6h_24h_pullback_50bps` | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | 17.00x | REJECT |
| `hma_6h_24h_pullback_100bps` | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | 17.00x | REJECT |

### EWMA flow trend (three configurations)

**Permission and entry.** Direction requires positive slopes for 12-bar/6-bar-lookback, 48-bar/24-bar-lookback, and 144-bar/72-bar-lookback EWMAs; strength is their fixed 50%/30%/20% weighted per-bar log slope. This is not an EMA crossover. A positive trend needs both a completed 12-bar signed aggressor-flow imbalance and positive displacement from a prior 24-bar VWAP anchor. Candidates are selected by volatility-adjusted trend strength, not raw flow; one long asset is held or the portfolio is cash. A 48-bar realized-volatility ceiling filters entries, and weight is capped at the configured maximum after target-volatility scaling.

| Configuration | Min trend/bar | Min VWAP displacement | Min signed flow | Max 5m vol | Target 5m vol | Max weight | Breadth |
|---|---:|---:|---:|---:|---:|---:|---:|
| `broad_trend_confirmation` | 0.000% | 0.020% | 1.50% | 2.50% | 0.70% | 100% | 2 |
| `moderate_trend_confirmation` | 0.002% | 0.050% | 3.00% | 2.00% | 0.50% | 100% | 2 |
| `selective_low_volatility_trend` | 0.003% | 0.080% | 4.00% | 1.20% | 0.40% | 75% | 3 |

EWMA folds: 2026-01-29T03:35Z–2026-02-18T19:10Z; 2026-02-18T19:10Z–2026-03-12T01:25Z; 2026-03-12T01:25Z–2026-03-31T23:55Z. Values are net return / MDD.

| Configuration | Fold 1 | Fold 2 | Fold 3 | Mean return | Positive folds | Worst MDD | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `broad_trend_confirmation` | 2.32% / -9.21% | -8.21% / -12.15% | -5.56% / -8.40% | -3.82% | 1/3 | -12.15% | REJECT |
| `moderate_trend_confirmation` | -0.00% / -10.60% | -7.54% / -11.51% | -3.68% / -6.58% | -3.74% | 0/3 | -11.51% | REJECT |
| `selective_low_volatility_trend` | 1.95% / -6.57% | -5.75% / -8.68% | -4.17% / -5.85% | -2.66% | 1/3 | -8.68% | REJECT |

### HMA/EWMA trend ensemble (four configurations)

**Permission and entry.** HMA fast/slow and EWMA fast/slow log-price slopes are four trend votes; a candidate must meet the configured minimum. It also needs positive 24-bar VWAP displacement and 12-bar signed aggressor-flow ratio. This is slope-state voting, not an EMA crossover, and neither raw flow nor a crossover ranks assets. A bounded volatility-normalized score is 75% HMA/EWMA slopes, 15% VWAP displacement, and 10% flow. It selects at most one long asset; otherwise cash. An eligible holding is retained unless a challenger clears the fixed score buffer.

| Configuration | HMA windows | EWMA spans | Votes | Min VWAP displacement | Min flow | Min score | Switch buffer |
|---|---:|---:|---:|---:|---:|---:|---:|
| `balanced_3_of_4` | 24 / 144 | 48 / 288 | 3/4 | 0.05% | 1.00% | 0.12 | 0.10 |
| `slow_trend_3_of_4` | 48 / 288 | 96 / 384 | 3/4 | 0.05% | 1.00% | 0.10 | 0.12 |
| `strict_4_of_4` | 24 / 144 | 48 / 288 | 4/4 | 0.10% | 2.00% | 0.18 | 0.08 |
| `fast_slow_consensus` | 12 / 96 | 24 / 192 | 3/4 | 0.03% | 1.50% | 0.14 | 0.15 |

Ensemble folds: 2026-01-30T01:35Z–2026-02-19T10:10Z; 2026-02-19T10:10Z–2026-03-12T08:05Z; 2026-03-12T08:05Z–2026-03-31T23:55Z. Values are net return / MDD.

| Configuration | Fold 1 | Fold 2 | Fold 3 | Mean return | Positive folds | Worst MDD | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `balanced_3_of_4` | -2.98% / -20.61% | -13.05% / -18.64% | -23.23% / -25.40% | -13.08% | 0/3 | -25.40% | REJECT |
| `slow_trend_3_of_4` | 1.64% / -17.12% | -16.84% / -20.78% | -23.56% / -25.36% | -12.92% | 1/3 | -25.36% | REJECT |
| `strict_4_of_4` | 3.91% / -13.39% | -5.55% / -9.21% | -14.87% / -16.87% | -5.50% | 1/3 | -16.87% | REJECT |
| `fast_slow_consensus` | -2.78% / -21.09% | -17.47% / -21.41% | -20.47% / -27.77% | -13.58% | 0/3 | -27.77% | REJECT |

## Acceptance assessment and next evidence

- **HMA:** all nine configurations satisfy the MDD limit but have zero positive folds; all reject.
- **EWMA:** all three configurations satisfy the MDD limit, but the broad and selective configurations have only one positive fold and the moderate configuration has none; all reject.
- **Ensemble:** `strict_4_of_4` stays within the MDD limit but has only one positive fold. The other three fail the positive-fold requirement and also breach the MDD limit; all reject.
- **Program conclusion:** no configuration meets both acceptance conditions. The studies are evidence only for their historical folds, not evidence of deployable performance.

**Next evidence-required research direction:** pre-specify a *non-crossover*, raw-trade entry hypothesis that is materially different from further HMA/EWMA-window or threshold selection, then evaluate it on new chronological data using the same completed-bar/next-bar-VWAP execution, cash-reset folds, and turnover-cost protocol. No evidence in these three studies supports selecting another configuration from their evaluated grids.
