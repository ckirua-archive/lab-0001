# Futures fill calibration

**Scope:** fit `FillProfile.calibrated` from live trades; rescore current live config on train/holdout. Live deploy untouched.

**Generated:** unix 1786440607 (0.0s)

## Live sample

- Source: `logs/futures_trades.jsonl`
- N trades: **13** (maker entry=7, taker entry=5)
- Empiric maker share: 58.3%
- Median entry fee: 2.00 bps
- time_to_fill samples: 6 (median 2.1s)

**Fit note:** N=13 < 30: conservative priors (maker_touch_p=0.7, taker_cross_p=1.0); do not claim precision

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

## Live N refresh

- N trades now **13** (was 6 in first prior fit).
- Empiric maker share **58.3%** vs calibrated prior maker_touch_p=**0.7**.
- Still N < 30 → **do not promote empiric**; params unchanged; holdout Δ vs old calibrated = **0**.
- Arm/ttf telemetry present on recent closes (n_ttf=6, median 2.1s).
