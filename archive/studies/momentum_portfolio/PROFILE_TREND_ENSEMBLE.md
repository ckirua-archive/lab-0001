# Causal 300-Tick Profile + Trend Ensemble

## Decision

REJECT: no fixed profile-trend ensemble was positive in all three net-of-cost folds with worst-fold drawdown no deeper than -20%.

Acceptance requires one fixed configuration to have positive net return in all three chronological folds and worst-fold maximum drawdown no deeper than -20%.

## Data, Causality, and Execution

- Local Kraken raw trades for BTC, ETH, SOL, HYPE: 17,036 common five-minute bars from 2026-01-28T15:05:00Z through 2026-03-31T23:55:00Z.
- Five-minute price is raw-trade VWAP; volume and signed aggressor volume are aggregated from those same prints.
- A decision using completed bar $t$ executes at raw VWAP $t+1$ and earns only $t+1$ to $t+2$. There is no same-bar execution.
- The portfolio holds at most one asset or cash, decides every 24 five-minute bars, and retains an eligible incumbent unless a challenger clears the fixed switching buffer.
- Each chronological fold starts from cash and ends liquidated. Costs are 10 bps per unit of one-way turnover, including entries, exits, two-unit asset switches, and terminal liquidation.

## Causal Profile Construction

- `build_tick_bars(trades, 300)` creates information bars and drops the incomplete trailing group. Each profile uses the latest 96 completed 300-tick bars.
- For a five-minute decision bar timestamped $t$, only tick bars with `end_ts < t + 300 seconds` enter the profile. Thus no tick bar finishing in a later decision interval can map backward.
- `profile_from_info_bars` constructs volume by typical-price bin and identifies the five strongest local HVNs plus causal LVNs.
- Profile ATR is the mean high-low range of the latest 48 completed tick bars. Bin width is `max(0.35 × profile ATR, decision VWAP × 0.0005)`.
- Features are signed distance to nearest HVN and LVN in bin-width units, nearest-HVN volume prominence, HVN acceptance (near-node distance weighted by prominence), and price location from -1 at profile low to +1 at profile high.

## Ensemble Design

Four multi-horizon votes are lagged slopes of fast/slow HMA and fast/slow recursive EWMA on log raw-VWAP. This is explicitly not a moving-average crossover. HMA/EWMA slopes supply 60% of continuous score, VWAP displacement 12%, signed flow 8%, and profile location/acceptance/fill-area state 20%. Every entry still requires at least three positive momentum votes, positive VWAP displacement, and positive signed flow; profile structure acts alongside momentum rather than replacing it. Every profile variant has an individually matched fixed control with identical horizons, momentum/VWAP/flow gates, score floor, and switching buffer but no profile contribution or profile gate.

## Profile Feature Coverage

Coverage is measured on common five-minute feature rows after the ensemble warmup and before the two terminal rows reserved for next-bar execution.

| Asset | Finite rows | Coverage | Median bin width | Median profile ATR | Median HVN distance (bins) | Median LVN distance (bins) | Median HVN prominence |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 16,650 | 100.00% | 59.4716 | 169.919 | 0.01 | -0.00 | 2.01 |
| ETH | 16,650 | 100.00% | 4.23431 | 12.098 | 0.04 | -0.02 | 1.91 |
| SOL | 16,650 | 100.00% | 0.199135 | 0.568958 | -0.12 | -0.02 | 1.96 |
| HYPE | 16,136 | 96.91% | 0.218531 | 0.624375 | -0.03 | -0.05 | 1.67 |

## Fixed Configurations

| Configuration | HMA | EWMA | Votes | Min VWAP disp. | Min flow | Min score | Min profile | Min HVN acceptance | Min LVN dist. | Profile weights H/L/P | Switch buffer |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| balanced_profile_vote_no_profile_control | 24/144 | 48/288 | 3/4 | 0.030% | 0.50% | 0.10 | n/a | n/a | n/a | 0/0/0 | 0.10 |
| hvn_acceptance_tilt_no_profile_control | 24/144 | 48/288 | 3/4 | 0.030% | 0.50% | 0.11 | n/a | n/a | n/a | 0/0/0 | 0.12 |
| lvn_fill_support_no_profile_control | 24/144 | 48/288 | 3/4 | 0.050% | 1.00% | 0.12 | n/a | n/a | n/a | 0/0/0 | 0.12 |
| strict_profile_consensus_no_profile_control | 48/288 | 96/384 | 4/4 | 0.050% | 1.00% | 0.14 | n/a | n/a | n/a | 0/0/0 | 0.15 |
| balanced_profile_vote | 24/144 | 48/288 | 3/4 | 0.030% | 0.50% | 0.10 | -0.30 | 0.00 | -3.00 | 0.08/0.06/0.06 | 0.10 |
| hvn_acceptance_tilt | 24/144 | 48/288 | 3/4 | 0.030% | 0.50% | 0.11 | -0.15 | 0.12 | -3.00 | 0.14/0.03/0.03 | 0.12 |
| lvn_fill_support | 24/144 | 48/288 | 3/4 | 0.050% | 1.00% | 0.12 | -0.10 | 0.00 | -0.25 | 0.05/0.10/0.05 | 0.12 |
| strict_profile_consensus | 48/288 | 96/384 | 4/4 | 0.050% | 1.00% | 0.14 | -0.05 | 0.05 | -1.00 | 0.08/0.06/0.06 | 0.15 |

H/L/P denotes HVN state, LVN fill-area state, and profile location. Profile variants assign them 20% in total; the remaining 80% is momentum/VWAP/flow state. Each no-profile control keeps every non-profile setting of its named profile variant.

## Net-of-Cost Fold Results

| Configuration | Fold | Signal period (UTC) | Return | MDD | Trades | Switches | Turnover | Invested | Pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| balanced_profile_vote_no_profile_control | 1 | 2026-01-30 to 2026-02-19 | -5.98% | -22.59% | 119 | 25 | 144.0 | 43.7% | no |
| balanced_profile_vote_no_profile_control | 2 | 2026-02-19 to 2026-03-12 | -12.51% | -17.45% | 131 | 23 | 154.0 | 43.8% | no |
| balanced_profile_vote_no_profile_control | 3 | 2026-03-12 to 2026-03-31 | -22.67% | -26.04% | 135 | 33 | 168.0 | 44.2% | no |
| hvn_acceptance_tilt_no_profile_control | 1 | 2026-01-30 to 2026-02-19 | -5.19% | -22.59% | 118 | 24 | 142.0 | 43.7% | no |
| hvn_acceptance_tilt_no_profile_control | 2 | 2026-02-19 to 2026-03-12 | -12.74% | -17.45% | 130 | 22 | 152.0 | 43.4% | no |
| hvn_acceptance_tilt_no_profile_control | 3 | 2026-03-12 to 2026-03-31 | -22.67% | -26.04% | 135 | 33 | 168.0 | 44.2% | no |
| lvn_fill_support_no_profile_control | 1 | 2026-01-30 to 2026-02-19 | -6.49% | -25.08% | 118 | 22 | 140.0 | 41.9% | no |
| lvn_fill_support_no_profile_control | 2 | 2026-02-19 to 2026-03-12 | -12.27% | -17.46% | 129 | 23 | 152.0 | 42.1% | no |
| lvn_fill_support_no_profile_control | 3 | 2026-03-12 to 2026-03-31 | -26.21% | -27.92% | 129 | 27 | 156.0 | 41.2% | no |
| strict_profile_consensus_no_profile_control | 1 | 2026-01-30 to 2026-02-19 | 5.17% | -13.84% | 71 | 7 | 78.0 | 22.5% | yes |
| strict_profile_consensus_no_profile_control | 2 | 2026-02-19 to 2026-03-12 | -4.04% | -11.71% | 86 | 10 | 96.0 | 24.2% | no |
| strict_profile_consensus_no_profile_control | 3 | 2026-03-12 to 2026-03-31 | -13.88% | -14.64% | 85 | 9 | 94.0 | 24.8% | no |
| balanced_profile_vote | 1 | 2026-01-30 to 2026-02-19 | -10.34% | -20.32% | 122 | 30 | 152.0 | 43.2% | no |
| balanced_profile_vote | 2 | 2026-02-19 to 2026-03-12 | -14.01% | -18.66% | 127 | 21 | 148.0 | 42.9% | no |
| balanced_profile_vote | 3 | 2026-03-12 to 2026-03-31 | -19.81% | -25.80% | 131 | 35 | 166.0 | 43.8% | no |
| hvn_acceptance_tilt | 1 | 2026-01-30 to 2026-02-19 | -8.26% | -13.83% | 97 | 9 | 106.0 | 26.4% | no |
| hvn_acceptance_tilt | 2 | 2026-02-19 to 2026-03-12 | -5.80% | -9.72% | 92 | 12 | 104.0 | 26.1% | no |
| hvn_acceptance_tilt | 3 | 2026-03-12 to 2026-03-31 | -10.71% | -13.81% | 120 | 18 | 138.0 | 33.0% | no |
| lvn_fill_support | 1 | 2026-01-30 to 2026-02-19 | 1.89% | -13.08% | 102 | 18 | 120.0 | 30.3% | yes |
| lvn_fill_support | 2 | 2026-02-19 to 2026-03-12 | -3.91% | -10.80% | 114 | 20 | 134.0 | 33.0% | no |
| lvn_fill_support | 3 | 2026-03-12 to 2026-03-31 | -18.83% | -21.14% | 95 | 15 | 110.0 | 26.9% | no |
| strict_profile_consensus | 1 | 2026-01-30 to 2026-02-19 | -4.92% | -8.27% | 41 | 3 | 44.0 | 12.1% | no |
| strict_profile_consensus | 2 | 2026-02-19 to 2026-03-12 | -1.83% | -5.25% | 57 | 5 | 62.0 | 14.3% | no |
| strict_profile_consensus | 3 | 2026-03-12 to 2026-03-31 | -3.53% | -6.58% | 57 | 5 | 62.0 | 14.3% | no |

## Incremental Profile Result Versus Matched Control

| Profile configuration | Fold 1 return delta | Fold 2 return delta | Fold 3 return delta | Mean return delta | Improved folds |
|---|---:|---:|---:|---:|---:|
| balanced_profile_vote | -4.36% | -1.50% | +2.85% | -1.00% | 1/3 |
| hvn_acceptance_tilt | -3.07% | +6.94% | +11.95% | +5.28% | 2/3 |
| lvn_fill_support | +8.39% | +8.36% | +7.38% | +8.04% | 3/3 |
| strict_profile_consensus | -10.09% | +2.20% | +10.34% | +0.82% | 2/3 |

PROFILE IMPROVEMENT: the following variants beat their individually matched no-profile controls in every fold: lvn_fill_support.

## Configuration Summary

| Configuration | Mean return | Positive folds | Worst fold MDD | Accepted |
|---|---:|---:|---:|---|
| balanced_profile_vote | -14.72% | 0/3 | -25.80% | REJECT |
| hvn_acceptance_tilt | -8.26% | 0/3 | -13.83% | REJECT |
| lvn_fill_support | -6.95% | 1/3 | -21.14% | REJECT |
| strict_profile_consensus | -3.43% | 0/3 | -8.27% | REJECT |

## Conclusion

REJECT: no fixed profile-trend ensemble was positive in all three net-of-cost folds with worst-fold drawdown no deeper than -20%.

PROFILE IMPROVEMENT: the following variants beat their individually matched no-profile controls in every fold: lvn_fill_support.
