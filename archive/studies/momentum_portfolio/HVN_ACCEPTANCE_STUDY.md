# HVN Acceptance/Rejection Trend Study

## Objective

Test whether causal 300-tick HVN structure improves a multi-timeframe raw-trade momentum program. HMA/EWMA slopes define trend; the profile only supplies location, acceptance, and rejection/risk-off information. No moving-average crossover is calculated.

## Data and causal protocol

- Universe: BTC, ETH, SOL, HYPE. Dataset: 17036 common five-minute rows from 2026-01-28T15:05:00Z through 2026-03-31T23:55:00Z.
- Source and bar construction: Local Kraken raw trades for BTC, ETH, SOL, and HYPE. Raw prints are grouped into Unix-aligned five-minute intervals. Price is raw-trade VWAP, volume is summed base volume, and flow is buyer-minus-seller initiated volume divided by total volume.
- Profile construction: For each asset, build_tick_bars(raw_trades, 300) drops the incomplete trailing tick bar. Each profile uses typical-price volume from the preceding 48 completed 300-tick bars, profile_from_info_bars, three strongest local-max HVNs, and a causal bin width max(1 quote unit, 0.25 times the mean high-low range of those same 48 bars).
- Leakage control: A profile ending at time u maps only to five-minute decision rows whose interval start is strictly later than u. searchsorted(..., side='left') excludes tick bars ending on the decision boundary. No in-progress tick bar, later tick bar, or future-derived bin width is used.
- HVN acceptance/rejection: Each HVN is an area extending 10 bps on either side. A breakout closes above the upper edge after the prior close was not above it; acceptance requires the next completed five-minute close to remain above the lower edge of that same HVN. A held position goes risk-off when a later completed close rejects below that lower edge.
- Trend: HMA and EWMA slopes over their fixed lags must both be positive; 1-hour log momentum must be positive and price must exceed each average. HMA and EWMA are never compared with each other: no moving-average crossover condition exists.
- Optional flow/VWAP gate: Confirmed variants require the completed decision price to be at or above the preceding 60-minute raw VWAP and the trailing 15-minute signed-flow mean to be at least 0.05.
- Execution: Signals from completed five-minute decision bar t execute at raw VWAP of t+1. Existing weights alone earn the t-to-t+1 raw-VWAP return, so neither entries nor exits receive same-bar execution.
- Portfolio: Long-only equal weight among active assets, otherwise cash. Trend controls enter on trend permission; matched HVN variants additionally require breakout acceptance and retain the accepted HVN as their rejection/risk-off level.
- Costs and folds: 10 bps per unit of one-way turnover; Three contiguous chronological folds; each independently starts from cash and force-closes at its last raw-VWAP observation.
- Predefinition: All eight fixed configurations (four controls and four matched HVN variants) are evaluated unchanged in every fold; no fold selects or tunes a rule.

## Profile construction and coverage

`build_tick_bars(..., 300)` forms non-overlapping 300-print bars and drops each asset's incomplete tail. At each five-minute row, the runner finds the last tick bar ending strictly before that row's interval start. It forms the profile only from the 48 completed bars ending there. The ATR-like bin width and volume histogram therefore share the same causal window.

| Asset | Raw trades | Completed 300-tick bars | Mapped decision rows | Mapping coverage | First mapped decision |
|---|---:|---:|---:|---:|---|
| BTC | 5756665 | 19188 | 17036 | 100.00% | 2026-01-28T15:05:00Z |
| ETH | 2401627 | 8005 | 17036 | 100.00% | 2026-01-28T15:05:00Z |
| SOL | 2122616 | 7075 | 17036 | 100.00% | 2026-01-28T15:05:00Z |
| HYPE | 374392 | 1247 | 16480 | 96.74% | 2026-01-30T16:50:00Z |

Coverage below is restricted to the common evaluation period. `Near HVN` means the decision raw VWAP is inside any fixed ±10 bps HVN area; breakout and accepted-hold counts are raw profile events before trend/confirmation gates.

| Asset | Evaluation rows | Valid profile rows | Profile coverage | Near-HVN rows / coverage | Breakouts | Accepted holds |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 16478 | 16478 | 100.00% | 6366 / 38.63% | 1710 | 1648 |
| ETH | 16478 | 16478 | 100.00% | 4006 / 24.31% | 1239 | 1171 |
| SOL | 16478 | 16478 | 100.00% | 1096 / 6.65% | 435 | 418 |
| HYPE | 16478 | 16478 | 100.00% | 532 / 3.23% | 275 | 250 |

## Fixed configurations

The four controls quantify the corresponding trend program without profile timing. Each HVN row changes only the entry and risk-off layers: it enters after one-bar acceptance of a crossed HVN and exits on rejection below the accepted area's lower edge or loss of trend.

| Configuration | Type | HMA | EWMA | Slope lag | Flow + preceding VWAP | Matched control |
|---|---|---:|---:|---:|---|---|
| trend_control_hma2h_ewma8h | trend_control | 2h (24) | 8h (96) | 30m | no | — |
| hvn_accept_hma2h_ewma8h | hvn_acceptance | 2h (24) | 8h (96) | 30m | no | trend_control_hma2h_ewma8h |
| trend_control_hma2h_ewma8h_flow_vwap | trend_control | 2h (24) | 8h (96) | 30m | yes | — |
| hvn_accept_hma2h_ewma8h_flow_vwap | hvn_acceptance | 2h (24) | 8h (96) | 30m | yes | trend_control_hma2h_ewma8h_flow_vwap |
| trend_control_hma4h_ewma16h | trend_control | 4h (48) | 16h (192) | 60m | no | — |
| hvn_accept_hma4h_ewma16h | hvn_acceptance | 4h (48) | 16h (192) | 60m | no | trend_control_hma4h_ewma16h |
| trend_control_hma4h_ewma16h_flow_vwap | trend_control | 4h (48) | 16h (192) | 60m | yes | — |
| hvn_accept_hma4h_ewma16h_flow_vwap | hvn_acceptance | 4h (48) | 16h (192) | 60m | yes | trend_control_hma4h_ewma16h_flow_vwap |

## Chronological folds

| Fold | Start from cash | Forced close |
|---|---|---|
| 1 | 2026-01-30T17:00:00Z | 2026-02-19T20:15:00Z |
| 2 | 2026-02-19T20:20:00Z | 2026-03-12T12:55:00Z |
| 3 | 2026-03-12T13:00:00Z | 2026-03-31T23:55:00Z |

## Results after costs

| Configuration | Fold 1 return / MDD / turnover / trades | Fold 2 return / MDD / turnover / trades | Fold 3 return / MDD / turnover / trades | Mean return | Positive folds | Worst MDD | Total turnover | Total trades | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| trend_control_hma2h_ewma8h | -76.80% / -77.02% / 1236.00x / 839 | -69.94% / -70.05% / 1164.33x / 829 | -69.19% / -69.22% / 1203.67x / 820 | -71.98% | 0/3 | -77.02% | 3604.00x | 2488 | REJECT |
| hvn_accept_hma2h_ewma8h | -43.04% / -43.44% / 419.67x / 236 | -30.84% / -31.80% / 432.33x / 252 | -33.86% / -34.25% / 389.33x / 228 | -35.91% | 0/3 | -43.44% | 1241.33x | 716 | REJECT |
| trend_control_hma2h_ewma8h_flow_vwap | -72.87% / -73.38% / 1070.83x / 701 | -66.25% / -66.34% / 1049.17x / 707 | -65.55% / -65.57% / 1029.50x / 659 | -68.22% | 0/3 | -73.38% | 3149.50x | 2067 | REJECT |
| hvn_accept_hma2h_ewma8h_flow_vwap | -37.78% / -37.93% / 345.00x / 192 | -25.34% / -26.44% / 355.33x / 196 | -29.31% / -29.56% / 307.00x / 174 | -30.81% | 0/3 | -37.93% | 1007.33x | 562 | REJECT |
| trend_control_hma4h_ewma16h | -55.12% / -57.66% / 719.00x / 454 | -53.06% / -53.80% / 791.33x / 533 | -59.13% / -59.13% / 827.67x / 538 | -55.77% | 0/3 | -59.13% | 2338.00x | 1525 | REJECT |
| hvn_accept_hma4h_ewma16h | -23.03% / -23.03% / 223.67x / 121 | -19.04% / -19.64% / 285.50x / 162 | -25.30% / -25.37% / 259.83x / 147 | -22.46% | 0/3 | -25.37% | 769.00x | 430 | REJECT |
| trend_control_hma4h_ewma16h_flow_vwap | -51.57% / -54.70% / 601.33x / 374 | -47.68% / -48.63% / 679.17x / 436 | -53.49% / -53.49% / 690.83x / 428 | -50.91% | 0/3 | -54.70% | 1971.33x | 1238 | REJECT |
| hvn_accept_hma4h_ewma16h_flow_vwap | -19.58% / -19.94% / 185.00x / 100 | -18.09% / -18.79% / 234.50x / 127 | -22.26% / -22.69% / 209.83x / 115 | -19.98% | 0/3 | -22.69% | 629.33x | 342 | REJECT |

## Incremental profile comparison

This comparison is diagnostic, not an extra acceptance gate. Positive deltas mean the HVN acceptance/rejection version outperformed its otherwise matched trend control after identical turnover costs.

| HVN configuration | Fold return deltas vs control | Mean delta | Lower turnover | Beat control in all folds |
|---|---:|---:|---|---|
| hvn_accept_hma2h_ewma8h | +33.76% / +39.10% / +35.33% | +36.06% | yes | yes |
| hvn_accept_hma2h_ewma8h_flow_vwap | +35.09% / +40.91% / +36.24% | +37.41% | yes | yes |
| hvn_accept_hma4h_ewma16h | +32.10% / +34.02% / +33.83% | +33.32% | yes | yes |
| hvn_accept_hma4h_ewma16h_flow_vwap | +32.00% / +29.59% / +31.22% | +30.94% | yes | yes |

## Acceptance decision

Accept a fixed HVN configuration only when all three fold returns are positive after 10 bps per unit one-way turnover and its worst fold maximum drawdown is no deeper than -20%.

**REJECT: no HVN-acceptance configuration had positive after-cost return in all three chronological folds with worst-fold drawdown no deeper than -20%.**

Profile variants with positive mean-return delta versus their controls: hvn_accept_hma2h_ewma8h, hvn_accept_hma2h_ewma8h_flow_vwap, hvn_accept_hma4h_ewma16h, hvn_accept_hma4h_ewma16h_flow_vwap. This does not override the three-positive-fold acceptance rule.

The companion JSON retains every fold's return, maximum drawdown, turnover, turnover cost, trades, rejection exits, trend exits, and weight-change events, plus causal profile-source counts and feature coverage.
