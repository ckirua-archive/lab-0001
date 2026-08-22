# HYPE ATR / z OLS regressions (research)

This is the regression the EV memo did **not** run. Bins + Pearson/Spearman stay in `ATR_EV_LEVELS.md`. Not a live or paper flip. **Do not** take an in-sample R² as a grid step.

## Tape

- Source: `hl_candleSnapshot` coin `HYPE` 1m
- Window: `2026-08-18T08:27:00+00:00` → `2026-08-21T21:47:00+00:00` (5121 raw bars, 5037 ready, 85.3 h)
- Close: `59.510` → `76.077`
- Split: train `2026-08-18T08:51:00+00:00` → `2026-08-20T19:35:00+00:00` (n=3525); purge 60 bars; holdout `2026-08-20T20:36:00+00:00` → `2026-08-21T20:47:00+00:00` (n=1452)

## Method

- Features at bar **close** only: `z = (close - HMA n=21) / WilderATR p=14`, `atr_pct = atr/close`, `|z|`, `sign(z)`, `z_lag1` (previous bar).
- Targets: simple `r_h = close[t+h]/close[t] - 1` at `h ∈ [5, 15, 60]` minutes.
- Specs: `r ~ z`; `r ~ z + atr_pct`; `r ~ |z|`; `r ~ sign(z)·|z|` (equals `z` when finite); plus cheap `r ~ sign(z)` and `r ~ z + z_lag1`.
- OLS with intercept. **Headline SEs are Newey–West HAC** (Bartlett, lags = horizon). iid SEs are shown only to illustrate overlap inflation. Overlapping 15m/60m returns are not iid.
- Fit on train (first 70%). Holdout: OOS R² from **train** β, predicted-sign hit rate, and a separate holdout refit for sign(β) and OOS t.
- A slope is “OOS linear EV” only if holdout-refit HAC |t| ≥ 2.0 **and** sign matches train. In-sample R² cannot promote a grid step.

## Verdict

No OOS linear EV: no required spec has holdout-refit HAC |t|≥2 with the same sign as train. Max OOS R² on r~z is -0.0067. Train vs holdout β_z sign flips. Agrees with Spearman ≈ 0 on holdout. Train R² is in-sample only.

**Grid implication:** Does **not** change the bin-memo verdict: do not set grid step = 2×ATR or 3×ATR. Do not promote a width from an in-sample R² either. Width stays a fill-frequency / inventory knob.

## r ~ z  (headline)

β > 0 leans trend-follow; β < 0 leans fade. t is HAC. OOS R² uses train β on holdout.

| h | train n | train β_z | SE_HAC | train t_HAC | train t_iid | train R² | HO n | HO β_z | HO t_HAC | OOS R² | sign match | ŷ-hit | sig-hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 3525 | 0.000522 (+5.217 bp) | 0.000337 | 1.55 | 7.43 | 0.0154 | 1452 | -0.000073 (-0.729 bp) | -0.35 | -0.0235 | no | 0.484 | 0.471 |
| 15 | 3525 | 0.000499 (+4.994 bp) | 0.000349 | 1.43 | 3.66 | 0.0038 | 1452 | 0.000214 (+2.142 bp) | 0.62 | -0.0067 | yes | 0.537 | 0.482 |
| 60 | 3525 | 0.000401 (+4.007 bp) | 0.000323 | 1.24 | 1.50 | 0.0006 | 1452 | -0.000271 (-2.706 bp) | -0.78 | -0.0364 | no | 0.531 | 0.500 |

iid t on overlapping horizons is inflated vs HAC — do not quote it.

## r ~ z + atr_pct

| h | train β_z | t_HAC | train β_atr% | t_HAC | train R² | HO β_z | t_HAC | HO β_atr% | t_HAC | OOS R² | z sign | atr% sign |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.000521 (+5.207 bp) | 1.56 | 0.119373 (+1193.729 bp) | 0.60 | 0.0171 | -0.000080 (-0.798 bp) | -0.39 | -0.329143 (-3291.428 bp) | -1.16 | -0.0303 | no | no |
| 15 | 0.000498 (+4.978 bp) | 1.45 | 0.180661 (+1806.609 bp) | 0.85 | 0.0048 | 0.000198 (+1.982 bp) | 0.58 | -0.759872 (-7598.724 bp) | -1.16 | -0.0157 | yes | no |
| 60 | 0.000399 (+3.995 bp) | 1.23 | 0.137349 (+1373.490 bp) | 0.19 | 0.0008 | -0.000257 (-2.568 bp) | -0.74 | 0.655832 (+6558.321 bp) | 0.59 | -0.0385 | no | yes |

## Trend vs reversion: r ~ |z| and r ~ sign(z)·|z|

`sign(z)·|z|` equals `z`. β_z > 0 is trend; β_z < 0 is fade. `r ~ |z|` is unsigned (always-long r vs displacement).

| spec | h | train β | train t_HAC | train R² | HO β | HO t_HAC | OOS R² | sign match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abs_z | 5 | 0.000743 (+7.427 bp) | 1.12 | 0.0121 | 0.000100 (+1.004 bp) | 0.32 | -0.0099 | yes |
| abs_z | 15 | 0.000550 (+5.502 bp) | 0.90 | 0.0018 | -0.000255 (-2.553 bp) | -0.48 | -0.0098 | no |
| abs_z | 60 | 0.001003 (+10.029 bp) | 1.09 | 0.0016 | -0.001653 (-16.532 bp) | -1.70 | -0.0424 | no |
| signed_abs_z | 5 | 0.000522 (+5.217 bp) | 1.55 | 0.0154 | -0.000073 (-0.729 bp) | -0.35 | -0.0235 | no |
| signed_abs_z | 15 | 0.000499 (+4.994 bp) | 1.43 | 0.0038 | 0.000214 (+2.142 bp) | 0.62 | -0.0067 | yes |
| signed_abs_z | 60 | 0.000401 (+4.007 bp) | 1.24 | 0.0006 | -0.000271 (-2.706 bp) | -0.78 | -0.0364 | no |

## Predicted-sign when |z| is large (holdout, r ~ z)

| h | |z|> | n | ŷ-hit | sig-hit | mean ŷ-signed bp | mean sig-signed bp | mean r bp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 1 | 499 | 0.465 | 0.465 | -2.04 | -2.04 | 2.79 |
| 5 | 1.5 | 201 | 0.485 | 0.485 | 1.73 | 1.73 | 2.20 |
| 5 | 2 | 71 | 0.529 | 0.529 | 11.67 | 11.67 | 0.45 |
| 15 | 1 | 499 | 0.557 | 0.479 | 5.42 | 4.22 | 1.67 |
| 15 | 1.5 | 201 | 0.567 | 0.517 | 8.10 | 12.78 | -1.19 |
| 15 | 2 | 71 | 0.592 | 0.592 | 20.33 | 20.33 | 7.31 |
| 60 | 1 | 499 | 0.507 | 0.503 | 2.49 | -1.97 | 2.49 |
| 60 | 1.5 | 201 | 0.478 | 0.502 | -12.07 | 0.81 | -12.07 |
| 60 | 2 | 71 | 0.437 | 0.563 | -24.38 | 17.96 | -24.38 |

ŷ-hit uses the full train prediction (intercept can dominate). sig-hit uses `β_z·z` only. mean r is always-long — not a strategy.

## Correlation check (OLS should agree with Spearman ≈ 0 OOS)

| split | h | n | Pearson | p | Spearman | p |
| --- | --- | --- | --- | --- | --- | --- |
| train | 5 | 3525 | 0.124 | 0.000 | 0.033 | 0.050 |
| train | 15 | 3525 | 0.062 | 0.000 | 0.050 | 0.003 |
| train | 60 | 3525 | 0.025 | 0.133 | -0.000 | 0.981 |
| holdout | 5 | 1452 | -0.018 | 0.488 | -0.051 | 0.054 |
| holdout | 15 | 1452 | 0.032 | 0.223 | -0.009 | 0.738 |
| holdout | 60 | 1452 | -0.022 | 0.393 | -0.019 | 0.478 |

## Cheap extras (`r ~ sign(z)`, `r ~ z + z_lag1`)

| spec | h | coef | train β | train t_HAC | HO t_HAC | train R² | OOS R² | sign match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sign_z | 5 | sign_z | 0.000245 (+2.451 bp) | 1.73 | -1.05 | 0.0025 | -0.0102 | no |
| sign_z | 15 | sign_z | 0.000071 (+0.714 bp) | 0.34 | -0.15 | 0.0001 | -0.0062 | no |
| sign_z | 60 | sign_z | 0.000064 (+0.642 bp) | 0.18 | -1.29 | 0.0000 | -0.0343 | no |
| z_lag | 5 | z | 0.000352 (+3.518 bp) | 1.08 | -0.07 | 0.0165 | -0.0254 | no |
| z_lag | 5 | z_lag1 | 0.000218 (+2.183 bp) | 0.87 | -0.42 | 0.0165 | -0.0254 | no |
| z_lag | 15 | z | 0.000628 (+6.279 bp) | 1.36 | -0.06 | 0.0040 | -0.0080 | no |
| z_lag | 15 | z_lag1 | -0.000165 (-1.650 bp) | -0.63 | 1.18 | 0.0040 | -0.0080 | no |
| z_lag | 60 | z | 0.000497 (+4.971 bp) | 1.33 | -0.82 | 0.0007 | -0.0365 | no |
| z_lag | 60 | z_lag1 | -0.000124 (-1.236 bp) | -0.39 | -0.25 | 0.0007 | -0.0365 | yes |

## Caveats

- Short window and a large HYPE up-move: train β can just fit the drift.
- Overlapping 1m observations: HAC is the headline; iid t is optimistic.
- Entry at bar close is optimistic vs live queue / latency.
- Linear EV is a different question from the |z|>τ bin map; neither supports 2×/3× as an EV+ quote band on this tape.

## Artifacts

- JSON: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/atr_ev_levels/regression.json`
- MD: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/ATR_EV_REGRESSION.md`

No LIVE / paper. No commits from this runner.
