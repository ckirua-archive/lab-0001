# Causal LVN Trend Study

## Objective

Test whether causal low-volume-node (LVN) location and recovery improves a persistent multi-timeframe raw-trade momentum program. HMA/EWMA upward state remains the trend permission layer; LVNs only time pullback/recovery entries. No moving-average crossover is used.

## Data, profile construction, and causality

- Universe: BTC, ETH, SOL, HYPE. Dataset: 17036 common five-minute bars from 2026-01-28T15:05:00Z through 2026-03-31T23:55:00Z.
- Source: Local Kraken raw trades loaded with load_trades(..., source='local'); each tape is independently aggregated to raw-trade five-minute VWAP/volume/aggressor flow and complete 300-trade bars.
- Profile construction: For a five-minute decision bar t, only 300-trade bars with end_ts strictly earlier than t's close are eligible. The most recent fixed lookback is profiled by typical price and base volume with profile_from_info_bars. Bin width is 0.50 times that same completed window's mean high-low range (with only a numerical price-scale floor). LVNs are profile local minima/inter-HVN valleys inside the observed typical-price span; padded edge levels are removed.
- Causal mapping: Every contributing 300-tick bar is complete before the close of the later five-minute decision bar. No partial tick bar or profile from a later decision is used.
- Complete 300-tick bars by asset: BTC 19,188, ETH 8,005, SOL 7,075, HYPE 1,247.

## Fixed signal and portfolio protocol

- Trend: Long entry requires price above a trailing 48-bar HMA and a trailing recursive 192-bar EWMA, with each average's own 24-bar slope positive for the current and prior two 24-bar decision steps. No HMA/EWMA comparison or crossover is calculated. Existing positions may remain while the non-persistent current upward state holds.
- LVN recovery: Within the preceding 12 completed five-minute VWAP bars, price must first be above an LVN by the configured recovery distance, then trade within the configured proximity band around it; decision-bar VWAP must subsequently finish at least the recovery distance above that LVN. Flow variants additionally require the trailing three-bar signed aggressor imbalance to be at least +0.05.
- Execution and restraint: Signals use completed decision bar t or earlier data and execute no earlier than raw five-minute VWAP at t+1. Portfolios rebalance at most every 24 bars (two hours). Incumbents are retained without a fresh LVN trigger while current trend remains valid; loss of current trend exits that asset, and no active assets means 100% cash.
- Portfolio: Long-only equal weight across surviving incumbents and new qualifying entries; no leverage. Each chronological fold starts from cash and force-closes at its end.
- Costs: 10 bps per unit of one-way absolute weight change, including entries, reallocations, exits, and each forced fold close.
- Evaluation: All eight configurations were fixed as the Cartesian family of two profile lookbacks, two proximity/recovery rules, and optional flow confirmation before evaluation; no fold-specific fitting or selection is performed.

## Fixed configurations

| Configuration | Profile lookback | Proximity | Recovery | Flow confirmation |
|---|---:|---:|---:|---|
| lvn_48tickbars_tight_noflow | 48 × 300-tick bars | 0.50 ATR-bin widths | 0.50 ATR-bin widths | none |
| lvn_48tickbars_tight_flow | 48 × 300-tick bars | 0.50 ATR-bin widths | 0.50 ATR-bin widths | 3-bar flow ≥ +0.05 |
| lvn_48tickbars_wide_strong_noflow | 48 × 300-tick bars | 1.00 ATR-bin widths | 1.00 ATR-bin widths | none |
| lvn_48tickbars_wide_strong_flow | 48 × 300-tick bars | 1.00 ATR-bin widths | 1.00 ATR-bin widths | 3-bar flow ≥ +0.05 |
| lvn_96tickbars_tight_noflow | 96 × 300-tick bars | 0.50 ATR-bin widths | 0.50 ATR-bin widths | none |
| lvn_96tickbars_tight_flow | 96 × 300-tick bars | 0.50 ATR-bin widths | 0.50 ATR-bin widths | 3-bar flow ≥ +0.05 |
| lvn_96tickbars_wide_strong_noflow | 96 × 300-tick bars | 1.00 ATR-bin widths | 1.00 ATR-bin widths | none |
| lvn_96tickbars_wide_strong_flow | 96 × 300-tick bars | 1.00 ATR-bin widths | 1.00 ATR-bin widths | 3-bar flow ≥ +0.05 |

## Chronological folds

| Fold | Starts from cash | Forced-close bar |
|---|---|---|
| 1 | 2026-01-29T13:25:00Z | 2026-02-19T01:00:00Z |
| 2 | 2026-02-19T01:00:00Z | 2026-03-12T04:05:00Z |
| 3 | 2026-03-12T04:05:00Z | 2026-03-31T23:50:00Z |

## Profile feature coverage

Coverage is measured only at scheduled decision/asset slots used by the three folds. A complete profile has the full configured number of already-completed 300-tick bars. `LVN slots` additionally require at least one non-edge LVN. Recoveries are price-path events before optional flow filtering.

| Configuration | Complete profiles | LVN slots | Price-path recoveries | Positive-flow recoveries | Final triggers |
|---|---:|---:|---:|---:|---:|
| lvn_48tickbars_tight_noflow | 2794/2808 (99.5%) | 2779 (99.0%) | 550 | 313 | 550 |
| lvn_48tickbars_tight_flow | 2794/2808 (99.5%) | 2779 (99.0%) | 550 | 313 | 313 |
| lvn_48tickbars_wide_strong_noflow | 2794/2808 (99.5%) | 2779 (99.0%) | 572 | 333 | 572 |
| lvn_48tickbars_wide_strong_flow | 2794/2808 (99.5%) | 2779 (99.0%) | 572 | 333 | 333 |
| lvn_96tickbars_tight_noflow | 2780/2808 (99.0%) | 2779 (99.0%) | 545 | 329 | 545 |
| lvn_96tickbars_tight_flow | 2780/2808 (99.0%) | 2779 (99.0%) | 545 | 329 | 329 |
| lvn_96tickbars_wide_strong_noflow | 2780/2808 (99.0%) | 2779 (99.0%) | 626 | 368 | 626 |
| lvn_96tickbars_wide_strong_flow | 2780/2808 (99.0%) | 2779 (99.0%) | 626 | 368 | 368 |

## Results after turnover costs

| Configuration | Fold 1 return / MDD / turnover / entries | Fold 2 return / MDD / turnover / entries | Fold 3 return / MDD / turnover / entries | Mean return | Positive folds | Worst MDD | Total turnover | Weight changes | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lvn_48tickbars_tight_noflow | 0.53% / -3.48% / 5.00x / 3 | 0.14% / -0.63% / 2.00x / 3 | 0.00% / 0.00% / 0.00x / 0 | 0.22% | 2/3 | -3.48% | 7.00x | 7 | REJECT |
| lvn_48tickbars_tight_flow | 0.50% / -3.50% / 4.00x / 2 | 0.38% / -0.69% / 2.00x / 2 | 0.00% / 0.00% / 0.00x / 0 | 0.29% | 2/3 | -3.50% | 6.00x | 6 | REJECT |
| lvn_48tickbars_wide_strong_noflow | 3.40% / -2.59% / 5.00x / 3 | 5.19% / -0.82% / 3.67x / 3 | -3.13% / -4.46% / 4.00x / 2 | 1.82% | 2/3 | -4.46% | 12.67x | 13 | REJECT |
| lvn_48tickbars_wide_strong_flow | 3.38% / -2.47% / 4.00x / 2 | 3.00% / -0.63% / 2.67x / 3 | -3.13% / -4.46% / 4.00x / 2 | 1.08% | 2/3 | -4.46% | 10.67x | 11 | REJECT |
| lvn_96tickbars_tight_noflow | 0.05% / -2.38% / 4.00x / 2 | 5.64% / -0.82% / 3.00x / 2 | -0.20% / -0.77% / 2.00x / 1 | 1.83% | 2/3 | -2.38% | 9.00x | 9 | REJECT |
| lvn_96tickbars_tight_flow | 1.14% / -0.56% / 2.00x / 1 | 0.26% / -1.00% / 2.00x / 1 | -0.20% / -0.77% / 2.00x / 1 | 0.40% | 2/3 | -1.00% | 6.00x | 6 | REJECT |
| lvn_96tickbars_wide_strong_noflow | -1.63% / -2.38% / 6.00x / 3 | 5.19% / -0.82% / 3.67x / 3 | -3.32% / -4.65% / 6.00x / 3 | 0.08% | 1/3 | -4.65% | 15.67x | 16 | REJECT |
| lvn_96tickbars_wide_strong_flow | -0.55% / -2.17% / 4.00x / 2 | 3.00% / -0.63% / 2.67x / 3 | -3.32% / -4.65% / 6.00x / 3 | -0.29% | 1/3 | -4.65% | 12.67x | 13 | REJECT |

## Acceptance decision

Accept only if all three chronological fold returns are positive after 10 bps per unit one-way turnover and worst fold maximum drawdown is no deeper than -20%.

**REJECT: no fixed LVN trend configuration passed all three folds after costs.**

Every fold return and drawdown above is net of the stated turnover charge. Turnover, entries, weight-change counts, and risk-off-to-cash events for every fold remain in the companion JSON for auditability.
