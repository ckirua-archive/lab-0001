# HYPE ATR / z empirical EV levels (research)

Bar-close causal `z = (close - HMA) / ATR`. Not a live or paper flip. This map is meant to *feed* grid step later — only if a τ is EV+.

## Tape

- Source: `hl_candleSnapshot` coin `HYPE` 1m
- Window: `2026-08-18T08:27:00+00:00` → `2026-08-21T21:39:00+00:00` (5113 raw bars, 5029 ready, 85.2 h)
- Close: `59.51` → `76.37`
- Split: train `2026-08-18T08:51:00+00:00` → `2026-08-20T19:30:00+00:00` (n=3520); purge 60 bars; holdout `2026-08-20T20:31:00+00:00` → `2026-08-21T20:39:00+00:00` (n=1449)
- z: mean `0.016`, std `1.129`, |z| median `0.741`, ATR median `0.1302`

## Method

- Features at bar **close** only: Wilder ATR (p=14), HMA(close, n=21), `z = (close - hma) / atr`. Optional `atr_pct`, `z_chg`, `sign(z)` are stored on the panel but not used to pick τ.
- Forward simple returns `r_h = close[t+h]/close[t] - 1` at `h ∈ [1, 5, 15, 60]` minutes (1 bar is a control).
- Adverse excursion: min of the path lows (long) / max of path highs (short).
- **Reversion:** if `|z| > τ`, fade (`short` if `z>τ`, `long` if `z<−τ`).
- **Trend:** if `|z| > τ`, go with `sign(z)`.
- Fees (same as slow_trend_atr): maker **1.5 bp**, taker **3.5 bp**. Fee-on = signed hold minus **round-trip** (`2×`): maker `3.0 bp`, taker `7.0 bp`.
- Train = first 70% of ready bars; holdout = last 30% after a purge of 60 bars (longest horizon) so outcomes do not overlap.

## Holdout EV+ rule (multiple-testing filter)

A `(horizon, view, τ, fee)` cell is EV+ only if **all** of:

1. holdout fee-on mean > 0
2. holdout fee-on t-stat ≥ 2.0
3. holdout n ≥ 80
4. train fee-on mean > 0 (same sign as holdout)

We do **not** pick the best in-sample bin and then bless it. Naive t-stats on overlapping 1m bars are optimistic; `skip_tstat_taker` is reported as a robustness check and is **not** in the gate.

## Verdict

Taker EV+: **none**. 2×ATR and 3×ATR fail the holdout n≥80 floor. One isolated **maker-only** cell clears the letter of the rule: τ=1.75 trend h=15m (fee-on mean=0.001310, t=2.03, n=123, skip-t=0.71). It is not a confirmed band — t is barely 2 and skip-sampled t does not confirm.

**Grid implication:** Do not hard-code step = 2*ATR or 3*ATR. Those τ fail n≥80 on holdout. Do not feed τ=1.75 as “the” grid step either: maker-only, isolated, skip-sample t < 2. Keep width as a fill-frequency / inventory knob.

### Chosen cell (max holdout fee-on t-stat among survivors)

| horizon | view | τ | fee | HO n | HO fee-on bp | HO t | HO gross bp | HO hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | trend | 1.75 | maker | 123 | +13.10 | 2.03 | +16.10 | 0.537 |

### All surviving cells

| h | view | τ | fee | train n | HO n | train fee-on bp | HO fee-on bp | HO t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | trend | 1.75 | maker | 435 | 123 | +3.63 | +13.10 | 2.03 |

## Correlation of z vs r_h (do not overclaim)

| split | h | n | Pearson | p | Spearman | p |
| --- | --- | --- | --- | --- | --- | --- |
| train | 1 | 3520 | 0.078 | 0.000 | 0.025 | 0.131 |
| train | 5 | 3520 | 0.124 | 0.000 | 0.033 | 0.048 |
| train | 15 | 3520 | 0.061 | 0.000 | 0.048 | 0.004 |
| train | 60 | 3520 | 0.026 | 0.130 | 0.001 | 0.961 |
| holdout | 1 | 1449 | -0.020 | 0.443 | -0.032 | 0.227 |
| holdout | 5 | 1449 | -0.016 | 0.535 | -0.048 | 0.069 |
| holdout | 15 | 1449 | 0.034 | 0.193 | -0.005 | 0.842 |
| holdout | 60 | 1449 | -0.019 | 0.479 | -0.013 | 0.621 |

Sign of corr(z, r_h) > 0 would lean trend-follow; < 0 would lean fade. On a short trending tape these are descriptive only.

## Quintiles of z vs forward r (holdout)

### h = 1m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -0.866] | -1.430 | 290 | +0.26 | 0.22 | 0.538 |
| (-0.866, -0.267] | -0.553 | 290 | +0.91 | 0.81 | 0.517 |
| (-0.267, 0.289] | 0.005 | 289 | +0.32 | 0.31 | 0.516 |
| (0.289, 0.94] | 0.589 | 290 | -0.70 | -0.64 | 0.521 |
| (0.94, 3.864] | 1.470 | 290 | +0.43 | 0.37 | 0.459 |

### h = 5m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -0.866] | -1.430 | 290 | +3.13 | 1.14 | 0.590 |
| (-0.866, -0.267] | -0.553 | 290 | +2.12 | 0.91 | 0.521 |
| (-0.267, 0.289] | 0.005 | 289 | +2.18 | 1.00 | 0.543 |
| (0.289, 0.94] | 0.589 | 290 | -1.32 | -0.55 | 0.483 |
| (0.94, 3.864] | 1.470 | 290 | -0.53 | -0.21 | 0.510 |

### h = 15m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -0.866] | -1.430 | 290 | -1.99 | -0.42 | 0.566 |
| (-0.866, -0.267] | -0.553 | 290 | +6.17 | 1.60 | 0.548 |
| (-0.267, 0.289] | 0.005 | 289 | +5.31 | 1.28 | 0.522 |
| (0.289, 0.94] | 0.589 | 290 | +5.19 | 1.33 | 0.524 |
| (0.94, 3.864] | 1.470 | 290 | +2.00 | 0.52 | 0.514 |

### h = 60m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -0.866] | -1.430 | 290 | +5.97 | 0.81 | 0.486 |
| (-0.866, -0.267] | -0.553 | 290 | +21.30 | 2.98 | 0.552 |
| (-0.267, 0.289] | 0.005 | 289 | +23.90 | 3.04 | 0.543 |
| (0.289, 0.94] | 0.589 | 290 | +14.61 | 2.01 | 0.559 |
| (0.94, 3.864] | 1.470 | 290 | -0.64 | -0.09 | 0.507 |

## Deciles of z vs forward r (holdout)

### h = 1m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -1.289] | -1.797 | 145 | +0.46 | 0.24 | 0.538 |
| (-1.289, -0.866] | -1.063 | 145 | +0.07 | 0.05 | 0.538 |
| (-0.866, -0.539] | -0.702 | 145 | -0.56 | -0.35 | 0.455 |
| (-0.539, -0.267] | -0.404 | 145 | +2.37 | 1.56 | 0.579 |
| (-0.267, 0.00983] | -0.132 | 145 | +0.83 | 0.57 | 0.524 |
| (0.00983, 0.289] | 0.142 | 144 | -0.18 | -0.12 | 0.507 |
| (0.289, 0.596] | 0.427 | 145 | +1.66 | 1.18 | 0.538 |
| (0.596, 0.94] | 0.752 | 145 | -3.07 | -1.84 | 0.503 |
| (0.94, 1.304] | 1.109 | 145 | +1.59 | 1.01 | 0.510 |
| (1.304, 3.864] | 1.831 | 145 | -0.74 | -0.44 | 0.407 |

### h = 5m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -1.289] | -1.797 | 145 | +2.76 | 0.64 | 0.586 |
| (-1.289, -0.866] | -1.063 | 145 | +3.49 | 1.02 | 0.593 |
| (-0.866, -0.539] | -0.702 | 145 | +3.36 | 1.14 | 0.531 |
| (-0.539, -0.267] | -0.404 | 145 | +0.88 | 0.24 | 0.510 |
| (-0.267, 0.00983] | -0.132 | 145 | +3.33 | 1.14 | 0.559 |
| (0.00983, 0.289] | 0.142 | 144 | +1.02 | 0.31 | 0.528 |
| (0.289, 0.596] | 0.427 | 145 | -0.26 | -0.08 | 0.462 |
| (0.596, 0.94] | 0.752 | 145 | -2.38 | -0.66 | 0.503 |
| (0.94, 1.304] | 1.109 | 145 | -2.46 | -0.67 | 0.503 |
| (1.304, 3.864] | 1.831 | 145 | +1.39 | 0.37 | 0.517 |

### h = 15m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -1.289] | -1.797 | 145 | -5.44 | -0.77 | 0.579 |
| (-1.289, -0.866] | -1.063 | 145 | +1.46 | 0.23 | 0.552 |
| (-0.866, -0.539] | -0.702 | 145 | +9.73 | 1.80 | 0.600 |
| (-0.539, -0.267] | -0.404 | 145 | +2.61 | 0.48 | 0.497 |
| (-0.267, 0.00983] | -0.132 | 145 | +9.75 | 1.63 | 0.531 |
| (0.00983, 0.289] | 0.142 | 144 | +0.84 | 0.15 | 0.514 |
| (0.289, 0.596] | 0.427 | 145 | +14.16 | 2.85 | 0.579 |
| (0.596, 0.94] | 0.752 | 145 | -3.78 | -0.63 | 0.469 |
| (0.94, 1.304] | 1.109 | 145 | -2.34 | -0.40 | 0.490 |
| (1.304, 3.864] | 1.831 | 145 | +6.34 | 1.25 | 0.538 |

### h = 60m

| bucket | z mean | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- | --- |
| (-3.207, -1.289] | -1.797 | 145 | +6.01 | 0.59 | 0.531 |
| (-1.289, -0.866] | -1.063 | 145 | +5.93 | 0.55 | 0.441 |
| (-0.866, -0.539] | -0.702 | 145 | +30.63 | 3.12 | 0.600 |
| (-0.539, -0.267] | -0.404 | 145 | +11.97 | 1.15 | 0.503 |
| (-0.267, 0.00983] | -0.132 | 145 | +32.11 | 2.70 | 0.559 |
| (0.00983, 0.289] | 0.142 | 144 | +15.63 | 1.53 | 0.528 |
| (0.289, 0.596] | 0.427 | 145 | +40.05 | 4.13 | 0.655 |
| (0.596, 0.94] | 0.752 | 145 | -10.84 | -1.03 | 0.462 |
| (0.94, 1.304] | 1.109 | 145 | +1.24 | 0.12 | 0.531 |
| (1.304, 3.864] | 1.831 | 145 | -2.52 | -0.24 | 0.483 |

## Signed-z bins vs E[r] (holdout, always-long r — not a strategy)

### h = 1m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [-inf, -3) | 3 | +15.07 | 4.27 | 1.000 |
| [-3, -2) | 32 | -6.11 | -1.09 | 0.469 |
| [-2, -1.5) | 60 | +5.13 | 2.15 | 0.600 |
| [-1.5, -1) | 135 | -0.82 | -0.46 | 0.511 |
| [-1, -0.5) | 228 | +0.27 | 0.23 | 0.500 |
| [-0.5, 0) | 263 | +1.38 | 1.24 | 0.544 |
| [0, 0.5) | 257 | +0.31 | 0.28 | 0.514 |
| [0.5, 1) | 205 | -1.60 | -1.23 | 0.507 |
| [1, 1.5) | 160 | +0.92 | 0.62 | 0.500 |
| [1.5, 2) | 70 | +1.42 | 0.52 | 0.429 |
| [2, 3) | 29 | -3.68 | -1.21 | 0.345 |
| [3, inf) | 7 | -1.33 | -0.12 | 0.429 |

### h = 5m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [-inf, -3) | 3 | -24.53 | -0.53 | 0.333 |
| [-3, -2) | 32 | -10.15 | -0.87 | 0.500 |
| [-2, -1.5) | 60 | +7.43 | 1.08 | 0.600 |
| [-1.5, -1) | 135 | +7.71 | 2.14 | 0.622 |
| [-1, -0.5) | 228 | +2.15 | 0.92 | 0.539 |
| [-0.5, 0) | 263 | +1.80 | 0.73 | 0.540 |
| [0, 0.5) | 257 | -1.18 | -0.49 | 0.475 |
| [0.5, 1) | 205 | -1.44 | -0.48 | 0.507 |
| [1, 1.5) | 160 | -1.45 | -0.42 | 0.525 |
| [1.5, 2) | 70 | -0.51 | -0.10 | 0.514 |
| [2, 3) | 29 | +7.51 | 0.86 | 0.517 |
| [3, inf) | 7 | +30.35 | 1.25 | 0.571 |

### h = 15m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [-inf, -3) | 3 | -83.74 | -0.85 | 0.333 |
| [-3, -2) | 32 | -6.59 | -0.60 | 0.531 |
| [-2, -1.5) | 60 | -15.70 | -1.25 | 0.567 |
| [-1.5, -1) | 135 | +4.20 | 0.64 | 0.593 |
| [-1, -0.5) | 228 | +7.76 | 1.79 | 0.579 |
| [-0.5, 0) | 263 | +6.33 | 1.45 | 0.510 |
| [0, 0.5) | 257 | +6.66 | 1.67 | 0.553 |
| [0.5, 1) | 205 | -4.56 | -0.90 | 0.459 |
| [1, 1.5) | 160 | +1.84 | 0.35 | 0.500 |
| [1.5, 2) | 70 | +2.62 | 0.39 | 0.514 |
| [2, 3) | 29 | +23.30 | 1.89 | 0.690 |
| [3, inf) | 7 | +43.62 | 1.68 | 0.714 |

### h = 60m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [-inf, -3) | 3 | -47.41 | -0.63 | 0.667 |
| [-3, -2) | 32 | -42.53 | -2.52 | 0.344 |
| [-2, -1.5) | 60 | +3.49 | 0.24 | 0.533 |
| [-1.5, -1) | 135 | +14.33 | 1.30 | 0.511 |
| [-1, -0.5) | 228 | +22.71 | 2.78 | 0.544 |
| [-0.5, 0) | 263 | +26.59 | 3.13 | 0.540 |
| [0, 0.5) | 257 | +28.13 | 3.75 | 0.588 |
| [0.5, 1) | 205 | -7.01 | -0.81 | 0.488 |
| [1, 1.5) | 160 | +8.70 | 0.84 | 0.531 |
| [1.5, 2) | 70 | -12.90 | -0.92 | 0.471 |
| [2, 3) | 29 | -6.65 | -0.29 | 0.483 |
| [3, inf) | 7 | -5.04 | -0.10 | 0.571 |

## |z| bins vs E[r] (holdout, always-long)

### h = 1m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [0, 0.5) | 520 | +0.85 | 1.09 | 0.529 |
| [0.5, 1) | 433 | -0.62 | -0.70 | 0.503 |
| [1, 1.5) | 295 | +0.12 | 0.11 | 0.505 |
| [1.5, 2) | 130 | +3.14 | 1.71 | 0.508 |
| [2, 2.5) | 41 | -6.83 | -1.56 | 0.390 |
| [2.5, 3) | 20 | -1.10 | -0.26 | 0.450 |
| [3, 4) | 10 | +3.59 | 0.45 | 0.600 |
| [4, inf) | 0 | n/a | n/a | n/a |

### h = 5m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [0, 0.5) | 520 | +0.32 | 0.19 | 0.508 |
| [0.5, 1) | 433 | +0.45 | 0.24 | 0.524 |
| [1, 1.5) | 295 | +2.74 | 1.10 | 0.569 |
| [1.5, 2) | 130 | +3.15 | 0.76 | 0.554 |
| [2, 2.5) | 41 | -1.48 | -0.16 | 0.561 |
| [2.5, 3) | 20 | -2.32 | -0.19 | 0.400 |
| [3, 4) | 10 | +13.88 | 0.63 | 0.500 |
| [4, inf) | 0 | n/a | n/a | n/a |

### h = 15m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [0, 0.5) | 520 | +6.49 | 2.19 | 0.531 |
| [0.5, 1) | 433 | +1.93 | 0.58 | 0.522 |
| [1, 1.5) | 295 | +2.92 | 0.71 | 0.542 |
| [1.5, 2) | 130 | -5.84 | -0.85 | 0.538 |
| [2, 2.5) | 41 | +2.64 | 0.29 | 0.610 |
| [2.5, 3) | 20 | +17.82 | 1.00 | 0.600 |
| [3, 4) | 10 | +5.41 | 0.15 | 0.600 |
| [4, inf) | 0 | n/a | n/a | n/a |

### h = 60m

| bin | n | E[r] bp | t | hit |
| --- | --- | --- | --- | --- |
| [0, 0.5) | 520 | +27.35 | 4.82 | 0.563 |
| [0.5, 1) | 433 | +8.64 | 1.44 | 0.517 |
| [1, 1.5) | 295 | +11.28 | 1.50 | 0.522 |
| [1.5, 2) | 130 | -5.34 | -0.53 | 0.500 |
| [2, 2.5) | 41 | -37.69 | -2.27 | 0.366 |
| [2.5, 3) | 20 | -0.42 | -0.02 | 0.500 |
| [3, 4) | 10 | -17.75 | -0.44 | 0.600 |
| [4, inf) | 0 | n/a | n/a | n/a |

## Threshold snapshot (holdout fee-on, selected τ)

Full grid is in the JSON. Shown: τ ∈ {1, 1.5, 1.75, 2, 2.5, 3}.

| h | view | τ | n | gross bp | maker fee-on bp | taker fee-on bp | taker t | hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | reversion | 1 | 496 | -0.17 | -3.17 | -7.17 | -7.61 | 0.536 |
| 1 | reversion | 1.5 | 201 | +0.87 | -2.13 | -6.13 | -3.82 | 0.582 |
| 1 | reversion | 1.75 | 123 | +1.82 | -1.18 | -5.18 | -2.39 | 0.602 |
| 1 | reversion | 2 | 71 | -0.48 | -3.48 | -7.48 | -2.46 | 0.577 |
| 1 | reversion | 2.5 | 30 | +0.62 | -2.38 | -6.38 | -1.68 | 0.567 |
| 1 | reversion | 3 | 10 | +5.45 | +2.45 | -1.55 | -0.20 | 0.700 |
| 1 | trend | 1 | 496 | +0.17 | -2.83 | -6.83 | -7.25 | 0.464 |
| 1 | trend | 1.5 | 201 | -0.87 | -3.87 | -7.87 | -4.90 | 0.418 |
| 1 | trend | 1.75 | 123 | -1.82 | -4.82 | -8.82 | -4.07 | 0.398 |
| 1 | trend | 2 | 71 | +0.48 | -2.52 | -6.52 | -2.14 | 0.423 |
| 1 | trend | 2.5 | 30 | -0.62 | -3.62 | -7.62 | -2.00 | 0.433 |
| 1 | trend | 3 | 10 | -5.45 | -8.45 | -12.45 | -1.60 | 0.300 |
| 5 | reversion | 1 | 496 | +1.86 | -1.14 | -5.14 | -2.45 | 0.530 |
| 5 | reversion | 1.5 | 201 | -1.73 | -4.73 | -8.73 | -2.39 | 0.512 |
| 5 | reversion | 1.75 | 123 | -5.28 | -8.28 | -12.28 | -2.38 | 0.520 |
| 5 | reversion | 2 | 71 | -11.67 | -14.67 | -18.67 | -2.69 | 0.465 |
| 5 | reversion | 2.5 | 30 | -27.84 | -30.84 | -34.84 | -3.60 | 0.333 |
| 5 | reversion | 3 | 10 | -28.60 | -31.60 | -35.60 | -1.74 | 0.300 |
| 5 | trend | 1 | 496 | -1.86 | -4.86 | -8.86 | -4.24 | 0.466 |
| 5 | trend | 1.5 | 201 | +1.73 | -1.27 | -5.27 | -1.44 | 0.483 |
| 5 | trend | 1.75 | 123 | +5.28 | +2.28 | -1.72 | -0.33 | 0.472 |
| 5 | trend | 2 | 71 | +11.67 | +8.67 | +4.67 | 0.67 | 0.521 |
| 5 | trend | 2.5 | 30 | +27.84 | +24.84 | +20.84 | 2.15 | 0.633 |
| 5 | trend | 3 | 10 | +28.60 | +25.60 | +21.60 | 1.06 | 0.600 |
| 15 | reversion | 1 | 496 | -4.63 | -7.63 | -11.63 | -3.55 | 0.518 |
| 15 | reversion | 1.5 | 201 | -12.78 | -15.78 | -19.78 | -3.71 | 0.483 |
| 15 | reversion | 1.75 | 123 | -16.10 | -19.10 | -23.10 | -3.58 | 0.463 |
| 15 | reversion | 2 | 71 | -20.33 | -23.33 | -27.33 | -3.24 | 0.408 |
| 15 | reversion | 2.5 | 30 | -40.82 | -43.82 | -47.82 | -3.16 | 0.333 |
| 15 | reversion | 3 | 10 | -55.66 | -58.66 | -62.66 | -1.98 | 0.300 |
| 15 | trend | 1 | 496 | +4.63 | +1.63 | -2.37 | -0.72 | 0.482 |
| 15 | trend | 1.5 | 201 | +12.78 | +9.78 | +5.78 | 1.08 | 0.517 |
| 15 | trend | 1.75 | 123 | +16.10 | +13.10 | +9.10 | 1.41 | 0.537 |
| 15 | trend | 2 | 71 | +20.33 | +17.33 | +13.33 | 1.58 | 0.592 |
| 15 | trend | 2.5 | 30 | +40.82 | +37.82 | +33.82 | 2.24 | 0.667 |
| 15 | trend | 3 | 10 | +55.66 | +52.66 | +48.66 | 1.54 | 0.700 |
| 60 | reversion | 1 | 496 | +0.77 | -2.23 | -6.23 | -1.12 | 0.492 |
| 60 | reversion | 1.5 | 201 | -0.81 | -3.81 | -7.81 | -0.97 | 0.498 |
| 60 | reversion | 1.75 | 123 | -9.29 | -12.29 | -16.29 | -1.61 | 0.463 |
| 60 | reversion | 2 | 71 | -17.96 | -20.96 | -24.96 | -1.88 | 0.437 |
| 60 | reversion | 2.5 | 30 | -35.09 | -38.09 | -42.09 | -2.08 | 0.400 |
| 60 | reversion | 3 | 10 | -10.70 | -13.70 | -17.70 | -0.44 | 0.500 |
| 60 | trend | 1 | 496 | -0.77 | -3.77 | -7.77 | -1.40 | 0.508 |
| 60 | trend | 1.5 | 201 | +0.81 | -2.19 | -6.19 | -0.77 | 0.502 |
| 60 | trend | 1.75 | 123 | +9.29 | +6.29 | +2.29 | 0.23 | 0.537 |
| 60 | trend | 2 | 71 | +17.96 | +14.96 | +10.96 | 0.82 | 0.563 |
| 60 | trend | 2.5 | 30 | +35.09 | +32.09 | +28.09 | 1.39 | 0.600 |
| 60 | trend | 3 | 10 | +10.70 | +7.70 | +3.70 | 0.09 | 0.500 |

## 2× / 3× ATR specifically

On this holdout, `|z| > 2` has n=71 and `|z| > 3` has n=10 — both **below the n≥80 floor**, so 2×ATR and 3×ATR **do not survive** as EV+ levels (any view, any fee). Do not use them as “the” quote band.

## How a grid should use this

- `step = τ * ATR` is justified **only** for a surviving EV+ cell.
- **This tape:** taker EV+ is empty; 2×/3× fail the n floor; the lone maker τ=1.75 / 15m / trend pass is too thin to lock a grid step.
- Treat width as a fill-rate / inventory control until a τ survives taker (or at least skip-sampled t≥2) on more tape.
- Reversion vs trend are both reported; do not assume fade.
- Maker fee-on is the relevant bar for resting grid fills; taker is the stricter signal-taking bar. Headline EV+ prefers taker survivors, else maker.

## Caveats

- Short window and a large HYPE up-move: holdout may just be the same trend.
- Overlapping 1m observations inflate t-stats; n=80 is a weak floor here.
- Entry at bar close is optimistic vs live queue / latency.
- Round-trip fee on every signal fire is conservative vs a grid that already has inventory and only one-way fills.

## Artifacts

- JSON: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/atr_ev_levels/atr_ev_levels.json`
- PNG: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/atr_ev_levels/atr_ev_levels.png`
- MD: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/ATR_EV_LEVELS.md`

No LIVE / paper. No commits from this runner.

<!-- ATR_EV_REGRESSION_START -->
## Regression (OLS / HAC)

The bins / Pearson / Spearman above are **not** a regression of `r_h` on `z`. That fit is here (train OLS, Newey–West HAC SEs, holdout OOS). Full tables: [`ATR_EV_REGRESSION.md`](ATR_EV_REGRESSION.md).

No OOS linear EV: no required spec has holdout-refit HAC |t|≥2 with the same sign as train. Max OOS R² on r~z is -0.0067. Train vs holdout β_z sign flips. Agrees with Spearman ≈ 0 on holdout. Train R² is in-sample only.

**Grid implication:** Does **not** change the bin-memo verdict: do not set grid step = 2×ATR or 3×ATR. Do not promote a width from an in-sample R² either. Width stays a fill-frequency / inventory knob.

| h | train β_z | train t_HAC | train R² | HO β_z | HO t_HAC | OOS R² | sign match |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.000522 (+5.217 bp) | 1.55 | 0.0154 | -0.000073 (-0.729 bp) | -0.35 | -0.0235 | no |
| 15 | 0.000499 (+4.994 bp) | 1.43 | 0.0038 | 0.000214 (+2.142 bp) | 0.62 | -0.0067 | yes |
| 60 | 0.000401 (+4.007 bp) | 1.24 | 0.0006 | -0.000271 (-2.706 bp) | -0.78 | -0.0364 | no |

Headline SEs are HAC (lags = horizon). iid t on 15m/60m is not quoted. In-sample R² is not a grid step.
<!-- ATR_EV_REGRESSION_END -->
