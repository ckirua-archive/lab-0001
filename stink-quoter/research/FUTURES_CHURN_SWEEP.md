# Futures churn sweep (sim)

**Scope:** multipair `min_rest_bars` / `depth_improve_bps` under `fill_profile=calibrated`. Live deploy untouched; no `live_engine` churn yet.

**Generated:** unix 1786323625 (208.8s)

## Grid

- min_rest_bars ∈ [0, 3, 5]
- depth_improve_bps ∈ [0.0, 5.0, 10.0]
- Plus explicit `legacy_min_rest=0` (fill-first, no resting slot) and `rest_min=0_improve=0` (resting with free rearm).
- Baseline gate: calibrated holdout net $37.80 / maxDD -2.14 (fill calibration).

## Book: live10

Symbols (10): PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD

| label | min_rest | improve_bps | resting | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|---------:|------------:|:-------:|-------------:|---------------:|------:|-----:|-------------:|:----:|
| legacy_min_rest=0 | 0 | 0 | False | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | — |
| rest_min=0_improve=0 | 0 | 0 | True | 30.68 / -4.32 | 7.22 / -3.38 | 792 | 24.84 | -30.58 | N |
| rest_min=0_improve=5 | 0 | 5 | True | 29.89 / -4.31 | 7.35 / -3.30 | 793 | 24.86 | -30.45 | N |
| rest_min=0_improve=10 | 0 | 10 | True | 29.80 / -4.31 | 7.66 / -3.29 | 792 | 24.83 | -30.14 | N |
| rest_min=3_improve=0 | 3 | 0 | True | 22.63 / -4.81 | 4.56 / -4.80 | 780 | 24.44 | -33.24 | N |
| rest_min=3_improve=5 | 3 | 5 | True | 22.83 / -4.81 | 4.07 / -4.80 | 778 | 24.39 | -33.73 | N |
| rest_min=3_improve=10 | 3 | 10 | True | 22.83 / -4.81 | 4.01 / -4.80 | 778 | 24.39 | -33.79 | N |
| rest_min=5_improve=0 | 5 | 0 | True | 25.10 / -3.08 | 1.97 / -3.64 | 785 | 24.64 | -35.83 | N |
| rest_min=5_improve=5 | 5 | 5 | True | 24.67 / -3.08 | 1.42 / -3.64 | 783 | 24.59 | -36.38 | N |
| rest_min=5_improve=10 | 5 | 10 | True | 24.67 / -3.08 | 1.57 / -3.50 | 784 | 24.60 | -36.23 | N |

- **Best holdout net:** `legacy_min_rest=0` ($37.88) — reference, not a candidate
- **Gate passers vs calibrated baseline:** none

## Book: trim6

Symbols (6): PF_XBTUSD, PF_ETHUSD, PF_XRPUSD, PF_ADAUSD, PF_ZECUSD, PF_SUIUSD

| label | min_rest | improve_bps | resting | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|---------:|------------:|:-------:|-------------:|---------------:|------:|-----:|-------------:|:----:|
| legacy_min_rest=0 | 0 | 0 | False | 57.99 / -1.23 | 18.63 / -1.44 | 508 | 15.84 | -19.17 | N |
| rest_min=0_improve=0 | 0 | 0 | True | 37.06 / -2.19 | 3.42 / -3.39 | 490 | 15.36 | -34.38 | N |
| rest_min=0_improve=5 | 0 | 5 | True | 36.93 / -2.19 | 3.44 / -3.39 | 489 | 15.33 | -34.36 | N |
| rest_min=0_improve=10 | 0 | 10 | True | 36.93 / -2.19 | 3.32 / -3.39 | 489 | 15.33 | -34.48 | N |
| rest_min=3_improve=0 | 3 | 0 | True | 31.62 / -2.23 | 1.10 / -3.94 | 484 | 15.20 | -36.70 | N |
| rest_min=3_improve=5 | 3 | 5 | True | 31.10 / -2.23 | 1.10 / -3.94 | 484 | 15.20 | -36.70 | N |
| rest_min=3_improve=10 | 3 | 10 | True | 31.10 / -2.23 | 0.98 / -3.94 | 484 | 15.20 | -36.82 | N |
| rest_min=5_improve=0 | 5 | 0 | True | 29.55 / -2.97 | 0.75 / -3.90 | 479 | 15.07 | -37.05 | N |
| rest_min=5_improve=5 | 5 | 5 | True | 29.55 / -2.97 | 0.80 / -3.90 | 479 | 15.07 | -37.00 | N |
| rest_min=5_improve=10 | 5 | 10 | True | 29.55 / -2.97 | 0.79 / -3.91 | 478 | 15.03 | -37.01 | N |

- **Best holdout net:** `legacy_min_rest=0` ($18.63)
- **Gate passers vs calibrated baseline:** none

## Promotion note

No resting-arm churn cell beat calibrated holdout baseline ($37.80 net / $-2.14 maxDD); best resting `rest_min=0_improve=0` holdout $7.22 vs legacy $37.88. Do not implement live_engine churn yet.

Candidate live flags (only if gate passes later): `min_rest_bars`, `depth_improve_bps` on futures `decide` / broker reconcile — **not applied to systemd in this experiment.**

