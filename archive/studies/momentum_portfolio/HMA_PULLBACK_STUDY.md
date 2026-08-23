# HMA Trend-Pullback Study

## Objective

Test whether a multi-timeframe Hull moving-average (HMA) trend *state* can act only as a causal permission layer for raw-trade portfolio entries. This is not moving-average crossover research: no HMA-to-HMA relation, crossover, or HMA rank is calculated.

## Fixed protocol and assumptions

- Universe: BTC, ETH, SOL, HYPE; local Kraken raw trades aggregated to five-minute raw-VWAP observations by `raw_vwap_model.load()`.
- Dataset: 17036 common five-minute bars from 2026-01-28T15:05:00Z through 2026-03-31T23:55:00Z.
- At completed bar t, all HMA/VWAP/flow features use t or earlier completed bars only. Target weights execute at raw VWAP of t+1 and earn returns only from t+1 onward.
- HMA calculation: Each HMA is the standard trailing WMA(sqrt(n)) of twice the trailing WMA(n/2) minus the trailing WMA(n), applied to log raw-VWAP price; all WMA windows end at the completed decision bar.
- Flow definition: Five-minute flow is signed trade volume divided by total trade volume; confirmation is its preceding three-bar arithmetic mean.
- Rebalance cadence: 120 minutes. Turnover cost: 10 bps for each unit of absolute weight change; entering from cash and each fold's forced exit are charged.
- Trend permission: Price must exceed both log-price HMAs; both HMAs must have positive two-hour slope; this state must persist at the current and prior two two-hour decision points. No HMA crossover is calculated or used.
- Entry timing: Permitted assets enter only after either a one-hour VWAP pullback of at least the fixed threshold recovers to the preceding one-hour VWAP, or 15-minute preceding signed flow is at least 0.10 while price remains within the threshold below VWAP.
- Portfolio construction: Long-only; equal-weight every permitted asset with an entry trigger at each rebalance, otherwise cash. HMA values are not ranks or timing scores.
- Evaluation: three contiguous chronological folds, each independently starts from cash. All nine configurations and the acceptance rule were fixed before evaluation. No configuration is selected, fitted, or tuned on a holdout fold.

## Fixed configurations

| Configuration | Fast HMA | Slow HMA | Pullback threshold |
|---|---:|---:|---:|
| hma_2h_8h_pullback_25bps | 2h (24 bars) | 8h (96 bars) | 25 bps |
| hma_2h_8h_pullback_50bps | 2h (24 bars) | 8h (96 bars) | 50 bps |
| hma_2h_8h_pullback_100bps | 2h (24 bars) | 8h (96 bars) | 100 bps |
| hma_4h_16h_pullback_25bps | 4h (48 bars) | 16h (192 bars) | 25 bps |
| hma_4h_16h_pullback_50bps | 4h (48 bars) | 16h (192 bars) | 50 bps |
| hma_4h_16h_pullback_100bps | 4h (48 bars) | 16h (192 bars) | 100 bps |
| hma_6h_24h_pullback_25bps | 6h (72 bars) | 24h (288 bars) | 25 bps |
| hma_6h_24h_pullback_50bps | 6h (72 bars) | 24h (288 bars) | 50 bps |
| hma_6h_24h_pullback_100bps | 6h (72 bars) | 24h (288 bars) | 100 bps |

## Chronological folds

| Fold | Decision start | Forced-close bar |
|---|---|---|
| 1 | 2026-01-29T22:45:00Z | 2026-02-19T08:00:00Z |
| 2 | 2026-02-19T08:00:00Z | 2026-03-12T07:05:00Z |
| 3 | 2026-03-12T07:05:00Z | 2026-03-31T23:50:00Z |

## Results after turnover costs

| Configuration | Fold 1 return / MDD | Fold 2 return / MDD | Fold 3 return / MDD | Mean return | Positive folds | Worst MDD | Turnover | Decisions | Weight changes | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hma_2h_8h_pullback_25bps | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | 696 | 10 | REJECT |
| hma_2h_8h_pullback_50bps | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | 696 | 10 | REJECT |
| hma_2h_8h_pullback_100bps | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | 10.00x | 696 | 10 | REJECT |
| hma_4h_16h_pullback_25bps | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | 696 | 11 | REJECT |
| hma_4h_16h_pullback_50bps | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | 696 | 11 | REJECT |
| hma_4h_16h_pullback_100bps | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | 12.00x | 696 | 11 | REJECT |
| hma_6h_24h_pullback_25bps | -0.75% / -0.75% | -2.43% / -2.57% | -1.63% / -1.63% | -1.60% | 0/3 | -2.57% | 19.00x | 696 | 19 | REJECT |
| hma_6h_24h_pullback_50bps | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | 17.00x | 696 | 17 | REJECT |
| hma_6h_24h_pullback_100bps | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | 17.00x | 696 | 17 | REJECT |

## Acceptance rule

Accept a fixed configuration only if net return is positive in all three chronological folds and its worst fold maximum drawdown is no worse than -20% after 10 bps per unit of turnover, including forced close.

**REJECT: no fixed configuration had positive net return in all three chronological folds with worst-fold drawdown no deeper than 20%.**

Turnover and rebalances are reported for every fixed configuration across all folds. Fold returns and drawdowns are net of the stated turnover costs; `entry_asset_events`, `pullback_entry_asset_events`, and `flow_confirmation_asset_events` in the companion JSON retain the entry-path audit trail.
