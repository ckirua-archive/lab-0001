# Futures fill calibration

**Scope:** fit `FillProfile.calibrated` from live trades; rescore current live config on train/holdout. Live deploy untouched.

**Generated:** unix 1786323232 (71.4s)

## Live sample

- Source: `logs/futures_trades.jsonl`
- N trades: **6** (maker entry=4, taker entry=2)
- Empiric maker share: 66.7%
- Median entry fee: 2.00 bps
- time_to_fill samples: 0 (field not yet in ledger — arm_ts telemetry pending)

**Fit note:** N=6 < 30: conservative priors (maker_touch_p=0.7, taker_cross_p=1.0); do not claim precision

## Calibrated params

| knob | value | source |
|------|------:|--------|
| arm_delay_bars | 0 | prior |
| post_only_reject | True | fixed |
| taker_cross_fill | False | fixed (probabilistic path) |
| maker_touch_p | 0.7 | prior |
| taker_cross_p | 1.0 | prior |

Sim default `FILL_PROFILES["calibrated"]` matches these priors when N is small.

## Live config rescore (train / holdout)

| split / profile | net / maxDD (fills, fees) |
|-----------------|--------------------------:|
| train/optimistic | 79.54 / -1.23 (fills=1154, fees=30.09) |
| train/live_like | -5.64 / -6.63 (fills=999, fees=37.59) |
| train/calibrated | 75.71 / -1.23 (fills=1154, fees=33.91) |
| holdout/optimistic | 41.17 / -2.11 (fills=876, fees=23.95) |
| holdout/live_like | -24.15 / -24.57 (fills=778, fees=30.53) |
| holdout/calibrated | 37.80 / -2.14 (fills=876, fees=27.32) |

## Sensitivity (`maker_touch_p` ∈ {0.5, 0.7, 0.9})

| maker_touch_p | train net/maxDD | holdout net/maxDD |
|--------------:|----------------:|------------------:|
| 0.5 | 73.14 / -1.23 (fills=1154, fees=36.49) | 35.71 / -2.16 (fills=876, fees=29.40) |
| 0.7 | 75.71 / -1.23 (fills=1154, fees=33.91) | 37.80 / -2.14 (fills=876, fees=27.32) |
| 0.9 | 78.41 / -1.23 (fills=1154, fees=31.21) | 40.15 / -2.12 (fills=876, fees=24.96) |

## Top line vs `live_like`

- **Train calibrated:** net $75.71, maxDD $-1.23, fills=1154 (live_like net $-5.64)
- **Holdout calibrated:** net $37.80, maxDD $-2.14, fills=876 (live_like net $-24.15)

## Notes

- Probabilistic path: on touch, fill as maker with `maker_touch_p`; if miss and bar trades through, fill as taker with `taker_cross_p` (not blunt `taker_cross_fill`).
- Until N≥30 and arm_ts/time_to_fill telemetry accumulates, treat calibrated as a **prior + sensitivity** band, not a precise live forecast.
- Gate profile is now `calibrated` when registered in sim (gate_fill_profile → `calibrated`).

## Churn follow-up (Phase 3)

See [`FUTURES_CHURN_SWEEP.md`](FUTURES_CHURN_SWEEP.md): `min_rest_bars` ∈ {0,3,5} and `depth_improve_bps` under calibrated on live10 (+ trim6). **No cell beat this holdout baseline** ($37.80 net / $-2.14 maxDD); resting-arm paths were worse. Live churn flags not applied.
