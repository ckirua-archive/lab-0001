# Buffered Defensive-Rail Replay

## Predeclared single experiment

This is exactly the next experiment declared in `PROFILE_MOMENTUM_PROGRAM.md` lines 196–204. It evaluates one fixed configuration, not a sweep, and does not select a different buffer after observing folds.

- **Frozen alpha and profile:** corrected `overlay_defensive` upstream score; 48 fully completed 300-trade bars; the edge gate -0.25 and tilt 0.35 are applied only after all 288 causal signal-payoff outcomes have matured.
- **Frozen sizing:** 24% annual volatility target, correlation strength 1.00, 12% inventory step, and -6%/-12% soft/hard drawdown thresholds with a 25% drawdown floor.
- **Scheduled target buffers:** 28.5% single asset, 66.5% gross, and 28.5% absolute net on the fixed 576-bar decision clock.
- **Unchanged acceptance rails:** 30% single asset, 70% gross, and 30% absolute net. Every market-mark and post-cost breach remains recorded. It queues only risk reduction for the next VWAP and never increases or reverses another leg.
- **Execution/accounting:** every event uses an explicit five-minute close timestamp. Old dollar holdings own the move into each next-close VWAP. The ledger carries cash plus signed dollar holdings, which drift between trades; a 10 bps fee reduces cash/equity without silently shrinking holdings, and exposures are recomputed post-cost. Final-close liquidation is mandatory and charged.
- **Complete ledger:** the JSON `result.folds[].equity_points` starts with the fold's $100 cash close and records every subsequent market mark and cost-bearing post-cost point, including cash, dollar holdings, weights, and equity. The same fold object records all violations, queued reductions, fills, post-cost drawdown points, and terminal liquidation.

## Frozen configuration

| Ann. vol | Profile | Schedule | Corr. | Edge gate / tilt | Inventory step | Soft / hard DD | Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24% | 48 × 300 trades | 576 bars | 1.00 | -0.25 / 0.35 | 12% | -6% / -12% | 10 bps |

| Limit | Acceptance rail | Scheduled target buffer |
|---|---:|---:|
| Single asset | 30.0% | 28.5% |
| Gross | 70.0% | 66.5% |
| Absolute net | 30.0% | 28.5% |

## Corrected three chronological folds after all costs

| Fold | Period UTC | Return | MDD | Turnover | Terminal turnover / cost | Total cost | Trades | Peak gross | Peak abs net | Peak asset | Violations | Queued reductions |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-01-30T18:40:00Z to 2026-02-19T21:30:00Z | 4.50% | -3.88% | 4.8463 | 0.2852 / $0.0298 | $0.5035 | 11 | 0.5592 | 0.2998 | 0.2998 | 0 | 0 |
| 2 | 2026-02-19T21:30:00Z to 2026-03-12T13:35:00Z | 5.04% | -1.91% | 2.6031 | 0.2194 / $0.0231 | $0.2666 | 9 | 0.2969 | 0.2969 | 0.2969 | 0 | 0 |
| 3 | 2026-03-12T13:35:00Z to 2026-04-01T00:00:00Z | 0.42% | -2.37% | 4.3458 | 0.5697 / $0.0572 | $0.4340 | 16 | 0.5818 | 0.2945 | 0.3018 | 16 | 10 |

## Recorded rail violations

Every violation follows; `Excess` is observed exposure minus the unchanged acceptance rail.

| Fold | ID | Timestamp | Phase | Rail | Observed | Limit | Excess | Reduction queue |
|---:|---:|---|---|---|---:|---:|---:|---:|
| 3 | 1 | 2026-03-13T13:25:00Z | market_mark | single_asset | 0.30027028 | 0.30000000 | 0.00027028 | 1 |
| 3 | 2 | 2026-03-13T13:30:00Z | market_mark | single_asset | 0.30007736 | 0.30000000 | 0.00007736 | 2 |
| 3 | 3 | 2026-03-13T13:30:00Z | post_cost | single_asset | 0.30000002 | 0.30000000 | 0.00000002 | 2 |
| 3 | 4 | 2026-03-13T13:35:00Z | market_mark | single_asset | 0.30089630 | 0.30000000 | 0.00089630 | 3 |
| 3 | 5 | 2026-03-13T13:35:00Z | post_cost | single_asset | 0.30000050 | 0.30000000 | 0.00000050 | 3 |
| 3 | 6 | 2026-03-13T13:50:00Z | market_mark | single_asset | 0.30027392 | 0.30000000 | 0.00027392 | 4 |
| 3 | 7 | 2026-03-13T13:55:00Z | market_mark | single_asset | 0.30066585 | 0.30000000 | 0.00066585 | 5 |
| 3 | 8 | 2026-03-13T13:55:00Z | post_cost | single_asset | 0.30000020 | 0.30000000 | 0.00000020 | 5 |
| 3 | 9 | 2026-03-13T14:00:00Z | market_mark | single_asset | 0.30062051 | 0.30000000 | 0.00062051 | 6 |
| 3 | 10 | 2026-03-13T14:00:00Z | post_cost | single_asset | 0.30000022 | 0.30000000 | 0.00000022 | 6 |
| 3 | 11 | 2026-03-13T14:15:00Z | market_mark | single_asset | 0.30002305 | 0.30000000 | 0.00002305 | 7 |
| 3 | 12 | 2026-03-13T14:25:00Z | market_mark | single_asset | 0.30087533 | 0.30000000 | 0.00087533 | 8 |
| 3 | 13 | 2026-03-13T14:30:00Z | market_mark | single_asset | 0.30175537 | 0.30000000 | 0.00175537 | 9 |
| 3 | 14 | 2026-03-13T14:30:00Z | post_cost | single_asset | 0.30000053 | 0.30000000 | 0.00000053 | 9 |
| 3 | 15 | 2026-03-13T14:35:00Z | market_mark | single_asset | 0.30026765 | 0.30000000 | 0.00026765 | 10 |
| 3 | 16 | 2026-03-13T14:35:00Z | post_cost | single_asset | 0.30000008 | 0.30000000 | 0.00000008 | 10 |

## Queued risk reductions

| Fold | Queue | Kind | Queued at / phase | Scheduled fill | Status | Target gross | Target abs net | Target asset | Turnover | Cost |
|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 3 | 1 | rail_breach | 2026-03-13T13:25:00Z / market_mark | 2026-03-13T13:30:00Z | executed | 0.52620017 | 0.07379983 | 0.30000000 | 0.00007736 | $0.000008 |
| 3 | 2 | rail_breach | 2026-03-13T13:30:00Z / market_mark | 2026-03-13T13:35:00Z | executed | 0.52609597 | 0.07390403 | 0.30000000 | 0.00167969 | $0.000166 |
| 3 | 3 | rail_breach | 2026-03-13T13:35:00Z / market_mark | 2026-03-13T13:40:00Z | executed | 0.52609635 | 0.07390365 | 0.30000000 | 0.00000000 | $0.000000 |
| 3 | 4 | rail_breach | 2026-03-13T13:50:00Z / market_mark | 2026-03-13T13:55:00Z | executed | 0.52617018 | 0.07382982 | 0.30000000 | 0.00066585 | $0.000066 |
| 3 | 5 | rail_breach | 2026-03-13T13:55:00Z / market_mark | 2026-03-13T14:00:00Z | executed | 0.52584429 | 0.07415571 | 0.30000000 | 0.00074562 | $0.000073 |
| 3 | 6 | rail_breach | 2026-03-13T14:00:00Z / market_mark | 2026-03-13T14:05:00Z | executed | 0.52584446 | 0.07415554 | 0.30000000 | 0.00000000 | $0.000000 |
| 3 | 7 | rail_breach | 2026-03-13T14:15:00Z / market_mark | 2026-03-13T14:20:00Z | executed | 0.52579439 | 0.07420561 | 0.30000000 | 0.00013231 | $0.000013 |
| 3 | 8 | rail_breach | 2026-03-13T14:25:00Z / market_mark | 2026-03-13T14:30:00Z | executed | 0.52600587 | 0.07399413 | 0.30000000 | 0.00175537 | $0.000173 |
| 3 | 9 | rail_breach | 2026-03-13T14:30:00Z / market_mark | 2026-03-13T14:35:00Z | executed | 0.52595958 | 0.07404042 | 0.30000000 | 0.00026765 | $0.000026 |
| 3 | 10 | rail_breach | 2026-03-13T14:35:00Z / market_mark | 2026-03-13T14:40:00Z | executed | 0.52529544 | 0.07470456 | 0.30000000 | 0.00000000 | $0.000000 |

## Post-cost drawdown points

| Fold | Timestamp | Order | Cost | Equity | Drawdown |
|---:|---|---|---:|---:|---:|
| 1 | 2026-01-30T18:45:00Z | scheduled | $0.037214 | $99.962786 | -0.037214% |
| 1 | 2026-02-01T20:45:00Z | scheduled | $0.051185 | $103.415436 | -0.346128% |
| 1 | 2026-02-03T21:15:00Z | scheduled | $0.023809 | $105.846946 | -0.672165% |
| 1 | 2026-02-05T21:50:00Z | scheduled | $0.012298 | $104.934039 | -1.528846% |
| 1 | 2026-02-07T22:35:00Z | scheduled | $0.014325 | $104.919714 | -1.542289% |
| 1 | 2026-02-10T00:50:00Z | scheduled | $0.043980 | $105.220844 | -1.259705% |
| 1 | 2026-02-12T01:30:00Z | scheduled | $0.083832 | $103.072119 | -3.276091% |
| 1 | 2026-02-14T03:55:00Z | scheduled | $0.087512 | $103.967520 | -2.435838% |
| 1 | 2026-02-16T10:40:00Z | scheduled | $0.082618 | $104.157406 | -2.257646% |
| 1 | 2026-02-18T18:15:00Z | scheduled | $0.036942 | $105.033135 | -1.435853% |
| 1 | 2026-02-19T21:30:00Z | terminal_liquidation | $0.029809 | $104.497947 | -1.938079% |
| 2 | 2026-02-19T21:35:00Z | scheduled | $0.028500 | $99.971500 | -0.028500% |
| 2 | 2026-02-22T06:05:00Z | scheduled | $0.029596 | $101.037473 | -0.598340% |
| 2 | 2026-02-26T15:40:00Z | scheduled | $0.028796 | $101.008677 | -0.626669% |
| 2 | 2026-02-28T20:10:00Z | scheduled | $0.050945 | $101.300294 | -1.342981% |
| 2 | 2026-03-02T20:55:00Z | scheduled | $0.024928 | $103.711996 | -0.699756% |
| 2 | 2026-03-07T04:50:00Z | scheduled | $0.029558 | $103.682438 | -0.728056% |
| 2 | 2026-03-09T10:45:00Z | scheduled | $0.029391 | $103.819662 | -1.020013% |
| 2 | 2026-03-11T12:25:00Z | scheduled | $0.021787 | $103.797875 | -1.040784% |
| 2 | 2026-03-12T13:35:00Z | terminal_liquidation | $0.023052 | $105.039874 | -0.152757% |
| 3 | 2026-03-12T13:40:00Z | scheduled | $0.051059 | $99.948941 | -0.051059% |
| 3 | 2026-03-13T13:30:00Z | rail_breach | $0.000008 | $98.595907 | -1.427808% |
| 3 | 2026-03-13T13:35:00Z | rail_breach | $0.000166 | $98.585377 | -1.438334% |
| 3 | 2026-03-13T13:55:00Z | rail_breach | $0.000066 | $98.501165 | -1.522527% |
| 3 | 2026-03-13T14:00:00Z | rail_breach | $0.000073 | $98.455688 | -1.567993% |
| 3 | 2026-03-13T14:20:00Z | rail_breach | $0.000013 | $98.483801 | -1.539886% |
| 3 | 2026-03-13T14:30:00Z | rail_breach | $0.000173 | $98.317521 | -1.706126% |
| 3 | 2026-03-13T14:35:00Z | rail_breach | $0.000026 | $98.232285 | -1.791342% |
| 3 | 2026-03-14T14:20:00Z | scheduled | $0.034250 | $99.715069 | -0.308914% |
| 3 | 2026-03-16T14:50:00Z | scheduled | $0.028865 | $100.122444 | -0.908064% |
| 3 | 2026-03-18T15:00:00Z | scheduled | $0.046896 | $100.075548 | -0.954477% |
| 3 | 2026-03-20T15:15:00Z | scheduled | $0.045053 | $99.960886 | -1.068304% |
| 3 | 2026-03-22T16:40:00Z | scheduled | $0.056168 | $99.904718 | -1.123894% |
| 3 | 2026-03-24T17:00:00Z | scheduled | $0.057362 | $99.210411 | -2.104289% |
| 3 | 2026-03-30T22:15:00Z | scheduled | $0.056550 | $99.153861 | -2.160089% |
| 3 | 2026-04-01T00:00:00Z | terminal_liquidation | $0.057240 | $100.424923 | -0.905871% |

## Exact pass/fail gate

**Single gate:** all three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations. Any violation rejects the configuration even when corrected at the next VWAP.

- All three net returns > 0: **PASS**
- Worst MDD ≥ -20% (-3.88%): **PASS**
- Zero exposure violations (16 observed): **FAIL**
- **Overall: FAIL**

CORRECTED RESULT — REJECT: the single buffered defensive-rail configuration failed the exact predeclared gate; no alternative buffer was selected.
