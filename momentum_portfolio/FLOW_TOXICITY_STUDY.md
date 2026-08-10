# Flow Toxicity Study

## Protocol
- Source: local Kraken raw trades aggregated to five-minute **price VWAP** bars for BTC, ETH, SOL, and HYPE.
- Decision timing: each hourly rebalance observes the just-closed bar and causal history only, trades at that decision boundary, then earns the following five-minute VWAP return.
- State: a price-VWAP displacement is confirmed by 12-bar signed aggressor flow and current volume surprise. Toxicity is `abs(flow ratio) × max(volume surprise, 1)`; high one-sided flow during unusual volume suppresses entries.
- Portfolio: long at most one eligible asset or cash. The selected position is sized by flow strength times volume strength, so flow/volume state both gates and sizes entries rather than merely ranking a raw flow value.
- Costs: 15 bps per unit of one-way turnover as an all-in fee/spread/slippage proxy; market impact is not modeled.
- Evaluation: three chronological, contiguous, disjoint return folds after a 48-bar warmup; positions reset to cash at fold boundaries.

## Fixed Configurations

| Configuration | Min VWAP displacement | Min signed flow | Min volume surprise | Max toxicity | Max weight |
|---|---:|---:|---:|---:|---:|
| moderate_confirmation | 0.05% | 3.00% | 0.80x | 0.55 | 100% |
| high_volume_confirmation | 0.05% | 4.00% | 1.00x | 0.50 | 100% |
| low_toxicity_only | 0.05% | 2.00% | 0.80x | 0.18 | 100% |
| small_toxicity_aware | 0.10% | 5.00% | 1.00x | 0.35 | 50% |

## Net-of-Cost Results

| Configuration | Fold | Period (UTC) | Net return | Max drawdown | Trades | Rebalances | Total turnover | Estimated costs |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| moderate_confirmation | 1 | 2026-01-28 to 2026-02-18 | -11.90% | -11.98% | 129 | 472 | 41.10 | 6.16% |
| moderate_confirmation | 2 | 2026-02-18 to 2026-03-11 | -7.68% | -7.83% | 100 | 472 | 34.97 | 5.24% |
| moderate_confirmation | 3 | 2026-03-11 to 2026-03-31 | -7.56% | -7.91% | 115 | 472 | 37.79 | 5.67% |
| high_volume_confirmation | 1 | 2026-01-28 to 2026-02-18 | -7.37% | -7.55% | 89 | 472 | 24.23 | 3.63% |
| high_volume_confirmation | 2 | 2026-02-18 to 2026-03-11 | -3.45% | -3.83% | 73 | 472 | 21.81 | 3.27% |
| high_volume_confirmation | 3 | 2026-03-11 to 2026-03-31 | -4.17% | -4.60% | 86 | 472 | 23.86 | 3.58% |
| low_toxicity_only | 1 | 2026-01-28 to 2026-02-18 | -1.72% | -2.03% | 52 | 472 | 5.69 | 0.85% |
| low_toxicity_only | 2 | 2026-02-18 to 2026-03-11 | -1.05% | -1.19% | 40 | 472 | 5.35 | 0.80% |
| low_toxicity_only | 3 | 2026-03-11 to 2026-03-31 | -1.12% | -1.23% | 38 | 472 | 5.19 | 0.78% |
| small_toxicity_aware | 1 | 2026-01-28 to 2026-02-18 | -1.64% | -2.29% | 56 | 472 | 5.68 | 0.85% |
| small_toxicity_aware | 2 | 2026-02-18 to 2026-03-11 | -1.53% | -1.55% | 52 | 472 | 4.74 | 0.71% |
| small_toxicity_aware | 3 | 2026-03-11 to 2026-03-31 | -1.75% | -1.87% | 51 | 472 | 4.18 | 0.63% |

## Conclusion

REJECT: no configuration delivered positive net returns in every chronological fold with worst-fold drawdown no deeper than 20%.

Acceptance requires every net-of-cost chronological fold to be positive and no fold drawdown to exceed 20%. This is a fixed-rule experiment, not evidence of a deployable strategy beyond these folds.
