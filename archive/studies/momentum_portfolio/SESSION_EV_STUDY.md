# Causal Session EV Study

## Conclusion

REJECT: no variant was positive after costs in every fold while keeping worst-fold drawdown at or above -20%.

## Protocol

- Data: BTC, ETH, SOL, HYPE local Kraken raw trades; 17,036 common five-minute VWAP bars from 2026-01-28T15:05:00+00:00 to 2026-03-31T23:55:00+00:00.
- Fixed UTC sessions: Asia 00:00–08:00, Europe 08:00–13:00, US 13:00–21:00, overnight 21:00–24:00 (left-inclusive, right-exclusive).
- Fixed signal: long only near an HVN/LVN from the prior 48 completed 300-trade bars; 12/48/144-bar momentum must all be positive and 12-bar signed flow nonnegative. The highest fixed momentum score is held, or cash.
- Causality: a completed-bar signal executes at the next five-minute VWAP. Session EV samples are next-12-bar returns less 20 bps standardized round-trip cost, and must mature before fold start. Estimates are frozen throughout the scored fold.
- Shrinkage: session mean is shrunk toward prior global EV with 40 prior samples. Scaling is nonnegative and capped at 1; risk-off goes to cash when the one-sided 80% lower bound is not positive. Sessions never reverse the fixed signal.
- Portfolio: $100 starting equity per fold; maximum gross and single-asset exposure 0.75; 10 bps per unit one-way turnover; final liquidation charged.
- Evaluation: first quarter reserved for causal history, then three contiguous chronological folds. Acceptance requires every fold positive after costs and worst-fold drawdown no worse than -20%.

## Variant Results

| Variant | Fold 1 | Fold 2 | Fold 3 | Mean fold | Positive | Worst drawdown | Turnover | Accept |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| no_session_scaling | -2.83% | -12.88% | -18.80% | -11.50% | 0/3 | -19.18% | 403.50 | REJECT |
| shrinkage_session_scaling | -0.73% | -5.44% | -5.53% | -3.90% | 0/3 | -7.05% | 122.49 | REJECT |
| session_risk_off | 0.00% | 0.00% | 0.00% | 0.00% | 0/3 | 0.00% | 0.00 | REJECT |

## Prior Session EV and Calibration

All sample counts below are active fixed-signal opportunities, not five-minute bars. `EV ± SE` is the frozen shrunk estimate, while `risk σ` is the shrunk opportunity-return standard deviation; realized EV is scored only on opportunities fully maturing inside the fold.

| Fold | Session | Prior n | Global n | EV ± SE | Risk σ | 80% lower | Scale | Risk-off | Scored n | Realized EV | Error |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | asia | 29 | 83 | -0.21% ± 0.10% | 0.85% | -0.33% | 0.262 | yes | 24 | -0.21% | -0.01% |
| 1 | europe | 18 | 83 | -0.24% ± 0.11% | 0.92% | -0.37% | 0.260 | yes | 27 | -0.39% | -0.16% |
| 1 | us | 28 | 83 | -0.26% ± 0.11% | 0.94% | -0.39% | 0.256 | yes | 41 | 0.26% | 0.52% |
| 1 | overnight | 8 | 83 | -0.30% ± 0.10% | 0.85% | -0.42% | 0.251 | yes | 15 | -0.20% | 0.09% |
| 1 | **calibration summary** |  |  | MAE 0.19% |  | RMSE 0.27% |  | 80% coverage 75.00% |  |  |  |
| 2 | asia | 53 | 190 | -0.17% ± 0.07% | 0.83% | -0.26% | 0.257 | yes | 30 | -0.12% | 0.05% |
| 2 | europe | 45 | 190 | -0.24% ± 0.08% | 0.90% | -0.34% | 0.251 | yes | 26 | -0.06% | 0.18% |
| 2 | us | 69 | 190 | -0.03% ± 0.08% | 0.98% | -0.13% | 0.528 | yes | 46 | -0.24% | -0.21% |
| 2 | overnight | 23 | 190 | -0.21% ± 0.07% | 0.81% | -0.30% | 0.251 | yes | 17 | -0.27% | -0.06% |
| 2 | **calibration summary** |  |  | MAE 0.13% |  | RMSE 0.15% |  | 80% coverage 75.00% |  |  |  |
| 3 | asia | 83 | 309 | -0.16% ± 0.06% | 0.86% | -0.24% | 0.255 | yes | 30 | -0.15% | 0.00% |
| 3 | europe | 71 | 309 | -0.20% ± 0.06% | 0.86% | -0.28% | 0.251 | yes | 21 | -0.53% | -0.32% |
| 3 | us | 115 | 309 | -0.09% ± 0.07% | 0.96% | -0.18% | 0.315 | yes | 30 | -0.35% | -0.26% |
| 3 | overnight | 40 | 309 | -0.23% ± 0.06% | 0.84% | -0.31% | 0.250 | yes | 10 | -0.35% | -0.12% |
| 3 | **calibration summary** |  |  | MAE 0.18% |  | RMSE 0.22% |  | 80% coverage 50.00% |  |  |  |

## Per-Session Strategy Coverage and Risk

Returns/drawdowns are session-attributed compound event returns. Coverage reports signal decisions, deployed decisions, and exposed bars; turnover and trade events include changes executed in that session.

| Variant | Fold | Session | Bars | Signal/decisions | Deployed/decisions | Exposed bars | Return | Drawdown | Turnover | Trades |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_session_scaling | 1 | asia | 1350 (32.0%) | 24/113 (21.2%) | 24/113 (21.2%) | 276/1350 (20.4%) | -1.30% | -2.81% | 31.500 | 39 |
| no_session_scaling | 1 | europe | 902 (21.4%) | 27/76 (35.5%) | 27/76 (35.5%) | 327/902 (36.3%) | -5.56% | -6.63% | 29.250 | 28 |
| no_session_scaling | 1 | us | 1461 (34.6%) | 41/121 (33.9%) | 41/121 (33.9%) | 483/1461 (33.1%) | 8.51% | -5.15% | 47.250 | 47 |
| no_session_scaling | 1 | overnight | 511 (12.1%) | 15/42 (35.7%) | 15/42 (35.7%) | 198/511 (38.7%) | -3.93% | -4.15% | 18.000 | 17 |
| no_session_scaling | 2 | asia | 1335 (31.6%) | 30/112 (26.8%) | 30/112 (26.8%) | 378/1335 (28.3%) | -3.19% | -7.06% | 40.500 | 46 |
| no_session_scaling | 2 | europe | 843 (20.0%) | 26/69 (37.7%) | 26/69 (37.7%) | 311/843 (36.9%) | 0.22% | -2.65% | 30.750 | 34 |
| no_session_scaling | 2 | us | 1486 (35.2%) | 46/124 (37.1%) | 46/124 (37.1%) | 534/1486 (35.9%) | -7.08% | -10.01% | 60.750 | 63 |
| no_session_scaling | 2 | overnight | 560 (13.3%) | 17/47 (36.2%) | 17/47 (36.2%) | 205/560 (36.6%) | -3.36% | -4.98% | 25.500 | 23 |
| no_session_scaling | 3 | asia | 1386 (32.9%) | 30/115 (26.1%) | 30/115 (26.1%) | 329/1386 (23.7%) | -2.39% | -4.33% | 37.500 | 42 |
| no_session_scaling | 3 | europe | 879 (20.8%) | 21/74 (28.4%) | 21/74 (28.4%) | 266/879 (30.3%) | -7.72% | -8.13% | 30.000 | 33 |
| no_session_scaling | 3 | us | 1426 (33.8%) | 30/119 (25.2%) | 30/119 (25.2%) | 357/1426 (25.0%) | -7.50% | -7.99% | 39.000 | 43 |
| no_session_scaling | 3 | overnight | 527 (12.5%) | 11/44 (25.0%) | 11/44 (25.0%) | 146/527 (27.7%) | -2.55% | -3.02% | 13.500 | 17 |
| shrinkage_session_scaling | 1 | asia | 1350 (32.0%) | 24/113 (21.2%) | 24/113 (21.2%) | 276/1350 (20.4%) | -0.35% | -0.75% | 8.235 | 39 |
| shrinkage_session_scaling | 1 | europe | 902 (21.4%) | 27/76 (35.5%) | 27/76 (35.5%) | 327/902 (36.3%) | -1.47% | -1.77% | 7.618 | 29 |
| shrinkage_session_scaling | 1 | us | 1461 (34.6%) | 41/121 (33.9%) | 41/121 (33.9%) | 483/1461 (33.1%) | 2.13% | -1.35% | 12.128 | 47 |
| shrinkage_session_scaling | 1 | overnight | 511 (12.1%) | 15/42 (35.7%) | 15/42 (35.7%) | 198/511 (38.7%) | -1.00% | -1.06% | 4.544 | 19 |
| shrinkage_session_scaling | 2 | asia | 1335 (31.6%) | 30/112 (26.8%) | 30/112 (26.8%) | 378/1335 (28.3%) | -0.81% | -1.85% | 10.401 | 46 |
| shrinkage_session_scaling | 2 | europe | 843 (20.0%) | 26/69 (37.7%) | 26/69 (37.7%) | 311/843 (36.9%) | 0.06% | -0.67% | 7.721 | 35 |
| shrinkage_session_scaling | 2 | us | 1486 (35.2%) | 46/124 (37.1%) | 46/124 (37.1%) | 534/1486 (35.9%) | -3.62% | -5.24% | 31.436 | 63 |
| shrinkage_session_scaling | 2 | overnight | 560 (13.3%) | 17/47 (36.2%) | 17/47 (36.2%) | 205/560 (36.6%) | -1.14% | -1.58% | 7.638 | 23 |
| shrinkage_session_scaling | 3 | asia | 1386 (32.9%) | 30/115 (26.1%) | 30/115 (26.1%) | 329/1386 (23.7%) | -0.61% | -1.12% | 9.559 | 42 |
| shrinkage_session_scaling | 3 | europe | 879 (20.8%) | 21/74 (28.4%) | 21/74 (28.4%) | 266/879 (30.3%) | -1.99% | -2.10% | 7.538 | 33 |
| shrinkage_session_scaling | 3 | us | 1426 (33.8%) | 30/119 (25.2%) | 30/119 (25.2%) | 357/1426 (25.0%) | -2.36% | -2.53% | 12.097 | 43 |
| shrinkage_session_scaling | 3 | overnight | 527 (12.5%) | 11/44 (25.0%) | 11/44 (25.0%) | 146/527 (27.7%) | -0.68% | -0.78% | 3.571 | 18 |
| session_risk_off | 1 | asia | 1350 (32.0%) | 24/113 (21.2%) | 0/113 (0.0%) | 0/1350 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 1 | europe | 902 (21.4%) | 27/76 (35.5%) | 0/76 (0.0%) | 0/902 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 1 | us | 1461 (34.6%) | 41/121 (33.9%) | 0/121 (0.0%) | 0/1461 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 1 | overnight | 511 (12.1%) | 15/42 (35.7%) | 0/42 (0.0%) | 0/511 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 2 | asia | 1335 (31.6%) | 30/112 (26.8%) | 0/112 (0.0%) | 0/1335 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 2 | europe | 843 (20.0%) | 26/69 (37.7%) | 0/69 (0.0%) | 0/843 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 2 | us | 1486 (35.2%) | 46/124 (37.1%) | 0/124 (0.0%) | 0/1486 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 2 | overnight | 560 (13.3%) | 17/47 (36.2%) | 0/47 (0.0%) | 0/560 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 3 | asia | 1386 (32.9%) | 30/115 (26.1%) | 0/115 (0.0%) | 0/1386 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 3 | europe | 879 (20.8%) | 21/74 (28.4%) | 0/74 (0.0%) | 0/879 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 3 | us | 1426 (33.8%) | 30/119 (25.2%) | 0/119 (0.0%) | 0/1426 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |
| session_risk_off | 3 | overnight | 527 (12.5%) | 11/44 (25.0%) | 0/44 (0.0%) | 0/527 (0.0%) | 0.00% | 0.00% | 0.000 | 0 |

## Interpretation

The baseline isolates the fixed profile-momentum signal. Shrinkage may change only its long exposure, while risk-off may replace it with cash; neither can take the opposite side. The decision is therefore based on out-of-sample fold stability after explicit turnover costs, not on whichever UTC session happened to look best inside a scored fold.
