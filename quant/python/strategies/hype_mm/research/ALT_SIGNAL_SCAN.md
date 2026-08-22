# HYPE MM alternative signal scan (research)

Orthogonal families vs ATR/HMA/EWMA (inventory/width only). **Not** a quote-model promote. No LIVE / paper.

No family cleared EV+ on this tape. ATR z control rejects (pipeline still kills junk).

## Data availability

| family | tape | n | note |
| --- | --- | --- | --- |
| book | yes | 80420 | HL L2 book_snapshots (20 levels) last-in-1m |
| flow | yes | 866444 | hyperliquid.trades buy/sell 1m signed volume |
| derivs | yes | 424910 | asset_contexts funding + mark + oracle (premium/basis). No OI column. |
| control_atr_z | yes |  | Wilder ATR / HMA z on the same 1m close (negative control) |
| liquidation | no |  | No HL / HYPE liquidation or ADL table. feed_events are books/trades/mids/contexts only. Tr |
| oi_change | no |  | asset_contexts has funding/mark/oracle only. Live metaAndAssetCtxs has openInterest but th |

CH `perp:HYPE` tables:

| table | n | min | max |
| --- | --- | --- | --- |
| book_snapshots | 80420 | 2026-08-06T10:32:08.596000+00:00 | 2026-08-13T09:31:06.479000+00:00 |
| trades | 866444 | 2026-08-06T10:32:08.596000+00:00 | 2026-08-13T09:31:07.674000+00:00 |
| asset_contexts | 424910 | 2026-08-06T10:32:08.596000+00:00 | 2026-08-13T09:31:08.087000+00:00 |
| mids | 65419 | 2026-07-24T16:51:09.132000+00:00 | 2026-08-13T09:31:07.589000+00:00 |

## Tape

- Source: `hyperliquid CH 1m last-in-bar (books+trades+contexts)`
- Window: `2026-08-06T10:31:00+00:00` → `2026-08-13T08:31:00+00:00` (7213 raw 1m, 7153 ready, 166.0 h)
- Close: `55.642` → `56.962`
- Split: train `2026-08-06T10:31:00+00:00` → `2026-08-11T20:36:00+00:00` (n=5007); purge 60 bars; holdout `2026-08-11T21:37:00+00:00` → `2026-08-13T08:31:00+00:00` (n=2086)

## Method

- Features at bar **close** only (last L2 / last context / trades inside the minute).
- Targets: `r_h = close[t+h]/close[t] - 1` at h ∈ [5, 15, 60].
- OLS with intercept. Headline SEs are Newey–West HAC (Bartlett, lags = horizon).
- EV+ only if holdout fee-on maker mean > 0, HAC |t| ≥ 2.0, n ≥ 80, train/holdout β same sign.
- Fees: maker 1.5 bp / taker 3.5 bp (round-trip subtracted from mid r). No maker-fill sim for these families.
- ATR `z` is a cheap **negative control** (do not re-run the full ATR EV memo).

## Family verdicts

| family | verdict | n_pass | next consumer | hits |
| --- | --- | --- | --- | --- |
| book | FAIL | 0 | none | — |
| flow | FAIL | 0 | none | — |
| derivs | FAIL | 0 | none | — |
| control_atr_z | FAIL | 0 | none | — |

**Next consumer:** none

## Skipped (no tape)

- **liquidation:** No HL / HYPE liquidation or ADL table. feed_events are books/trades/mids/contexts only. Trades have no liq tag. Not copying Kraken liq_reversal or a wick proxy.
- **oi_change:** asset_contexts has funding/mark/oracle only. Live metaAndAssetCtxs has openInterest but there is no historical OI tape on this box.
- **carry_dvol:** Deribit-specific; HYPE has no DVOL analog on this tape.

## OLS + HAC (r ~ feature)

β > 0 leans with the feature; β < 0 fades. t is HAC. Fee-on uses sign(train β)·sign(x)·r.

| family | feature | h | train n | train β | t_HAC | R² | HO n | HO β | HO t_HAC | OOS R² | sign | HO fee-on | EV+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| book | tob_imb | 5 | 5007 | 0.000099 (+0.991 bp) | 2.75 | 0.0017 | 2085 | 0.000061 (+0.614 bp) | 1.18 | -0.0050 | yes | -0.000226 (-2.258 bp) | no |
| book | tob_imb | 15 | 5007 | 0.000156 (+1.559 bp) | 2.32 | 0.0014 | 2085 | 0.000055 (+0.547 bp) | 0.53 | -0.0186 | yes | -0.000213 (-2.127 bp) | no |
| book | tob_imb | 60 | 5007 | 0.000141 (+1.407 bp) | 0.93 | 0.0003 | 2085 | 0.000162 (+1.625 bp) | 0.84 | -0.1083 | yes | -0.000075 (-0.752 bp) | no |
| book | micro_bps | 5 | 5007 | 0.000726 (+7.265 bp) | 1.83 | 0.0035 | 2085 | 0.000621 (+6.213 bp) | 1.98 | -0.0030 | yes | -0.000226 (-2.258 bp) | no |
| book | micro_bps | 15 | 5007 | 0.000895 (+8.955 bp) | 1.86 | 0.0017 | 2085 | 0.000239 (+2.391 bp) | 0.52 | -0.0192 | yes | -0.000213 (-2.127 bp) | no |
| book | micro_bps | 60 | 5007 | 0.000808 (+8.084 bp) | 1.24 | 0.0004 | 2085 | -0.000257 (-2.572 bp) | -0.31 | -0.1101 | no | -0.000075 (-0.752 bp) | no |
| book | spread_z | 5 | 4948 | -0.000003 (-0.026 bp) | -0.09 | 0.0000 | 2085 | -0.000010 (-0.095 bp) | -0.27 | -0.0058 | yes | -0.000202 (-2.024 bp) | no |
| book | spread_z | 15 | 4948 | 0.000013 (+0.132 bp) | 0.25 | 0.0000 | 2085 | 0.000003 (+0.029 bp) | 0.04 | -0.0189 | yes | -0.000540 (-5.401 bp) | no |
| book | spread_z | 60 | 4948 | 0.000199 (+1.993 bp) | 1.67 | 0.0014 | 2085 | 0.000158 (+1.585 bp) | 1.48 | -0.1049 | yes | -0.001267 (-12.669 bp) | no |
| book | depth_imb | 5 | 5007 | 0.000141 (+1.411 bp) | 2.69 | 0.0022 | 2085 | -0.000057 (-0.574 bp) | -0.74 | -0.0090 | no | -0.000330 (-3.300 bp) | no |
| book | depth_imb | 15 | 5007 | 0.000153 (+1.534 bp) | 1.44 | 0.0008 | 2085 | -0.000217 (-2.171 bp) | -1.29 | -0.0216 | no | -0.000381 (-3.807 bp) | no |
| book | depth_imb | 60 | 5007 | 0.000066 (+0.657 bp) | 0.22 | 0.0000 | 2085 | -0.000304 (-3.036 bp) | -0.90 | -0.1102 | no | -0.000390 (-3.902 bp) | no |
| book | book_slope_bps | 5 | 5007 | 0.000116 (+1.155 bp) | 4.12 | 0.0054 | 2085 | 0.000009 (+0.094 bp) | 0.23 | -0.0101 | yes | -0.000316 (-3.159 bp) | no |
| book | book_slope_bps | 15 | 5007 | 0.000159 (+1.593 bp) | 2.71 | 0.0034 | 2085 | -0.000146 (-1.458 bp) | -1.63 | -0.0293 | no | -0.000422 (-4.215 bp) | no |
| book | book_slope_bps | 60 | 5007 | 0.000199 (+1.990 bp) | 1.20 | 0.0013 | 2085 | -0.000279 (-2.792 bp) | -1.62 | -0.1169 | no | -0.000562 (-5.617 bp) | no |
| flow | trade_imb | 5 | 5005 | 0.000054 (+0.537 bp) | 1.12 | 0.0004 | 2086 | 0.000045 (+0.446 bp) | 0.70 | -0.0056 | yes | -0.000286 (-2.856 bp) | no |
| flow | trade_imb | 15 | 5005 | 0.000156 (+1.560 bp) | 1.50 | 0.0010 | 2086 | -0.000141 (-1.411 bp) | -1.23 | -0.0228 | no | -0.000375 (-3.751 bp) | no |
| flow | trade_imb | 60 | 5005 | 0.000068 (+0.675 bp) | 0.29 | 0.0000 | 2086 | -0.000220 (-2.203 bp) | -1.10 | -0.1109 | no | -0.000372 (-3.722 bp) | no |
| flow | signed_vol_z | 5 | 4946 | 0.000020 (+0.204 bp) | 0.74 | 0.0002 | 2086 | 0.000094 (+0.936 bp) | 2.51 | -0.0041 | yes | -0.000248 (-2.478 bp) | no |
| flow | signed_vol_z | 15 | 4946 | 0.000053 (+0.529 bp) | 1.10 | 0.0004 | 2086 | -0.000019 (-0.186 bp) | -0.31 | -0.0198 | no | -0.000305 (-3.045 bp) | no |
| flow | signed_vol_z | 60 | 4946 | -0.000005 (-0.053 bp) | -0.05 | 0.0000 | 2086 | -0.000080 (-0.798 bp) | -1.11 | -0.1066 | yes | -0.000119 (-1.190 bp) | no |
| flow | cvd_z | 5 | 4948 | 0.000015 (+0.153 bp) | 0.51 | 0.0002 | 2086 | -0.000040 (-0.397 bp) | -0.88 | -0.0065 | no | -0.000333 (-3.334 bp) | no |
| flow | cvd_z | 15 | 4948 | -0.000024 (-0.241 bp) | -0.27 | 0.0002 | 2086 | -0.000184 (-1.843 bp) | -1.71 | -0.0172 | yes | -0.000203 (-2.034 bp) | no |
| flow | cvd_z | 60 | 4948 | -0.000370 (-3.700 bp) | -1.79 | 0.0092 | 2086 | -0.000249 (-2.487 bp) | -0.87 | -0.1281 | yes | -0.000356 (-3.555 bp) | no |
| derivs | funding | 5 | 5005 | -6.139295 (-61392.952 bp) | -1.39 | 0.0008 | 2084 | -15.081229 (-150812.293 bp) | -0.95 | -0.0076 | yes | -0.000395 (-3.951 bp) | no |
| derivs | funding | 15 | 5005 | -11.139061 (-111390.610 bp) | -0.98 | 0.0009 | 2084 | -22.831176 (-228311.755 bp) | -0.63 | -0.0228 | yes | -0.000586 (-5.856 bp) | no |
| derivs | funding | 60 | 5005 | -55.171053 (-551710.528 bp) | -1.44 | 0.0054 | 2084 | -108.973208 (-1089732.081 bp) | -3.50 | -0.1349 | yes | -0.001434 (-14.336 bp) | no |
| derivs | funding_chg | 5 | 5003 | -31.706700 (-317066.995 bp) | -1.61 | 0.0009 | 2082 | -253.621906 (-2536219.064 bp) | -2.36 | -0.0054 | yes | -0.000180 (-1.796 bp) | no |
| derivs | funding_chg | 15 | 5003 | -40.036439 (-400364.389 bp) | -1.45 | 0.0004 | 2082 | -514.015666 (-5140156.655 bp) | -2.15 | -0.0189 | yes | -0.000172 (-1.723 bp) | no |
| derivs | funding_chg | 60 | 5003 | -13.367632 (-133676.322 bp) | -0.36 | 0.0000 | 2082 | -767.730030 (-7677300.296 bp) | -2.80 | -0.1092 | yes | 0.000193 (+1.934 bp) | no |
| derivs | premium_bps | 5 | 5005 | -0.000007 (-0.073 bp) | -0.49 | 0.0002 | 2084 | -0.000015 (-0.152 bp) | -0.70 | -0.0085 | yes | -0.000300 (-2.996 bp) | no |
| derivs | premium_bps | 15 | 5005 | -0.000003 (-0.033 bp) | -0.08 | 0.0000 | 2084 | -0.000040 (-0.400 bp) | -0.68 | -0.0203 | yes | -0.000291 (-2.908 bp) | no |
| derivs | premium_bps | 60 | 5005 | -0.000061 (-0.608 bp) | -0.43 | 0.0010 | 2084 | -0.000175 (-1.748 bp) | -0.89 | -0.1405 | yes | -0.000231 (-2.308 bp) | no |
| derivs | premium_chg | 5 | 5003 | -0.000007 (-0.065 bp) | -0.33 | 0.0000 | 2082 | -0.000061 (-0.613 bp) | -2.07 | -0.0056 | yes | -0.000250 (-2.504 bp) | no |
| derivs | premium_chg | 15 | 5003 | -0.000029 (-0.292 bp) | -1.13 | 0.0001 | 2082 | 0.000001 (+0.013 bp) | 0.04 | -0.0193 | no | -0.000259 (-2.590 bp) | no |
| derivs | premium_chg | 60 | 5003 | -0.000006 (-0.064 bp) | -0.19 | 0.0000 | 2082 | -0.000014 (-0.137 bp) | -0.37 | -0.1093 | yes | -0.000303 (-3.029 bp) | no |
| derivs | basis_bps | 5 | 5005 | 0.000013 (+0.132 bp) | 0.49 | 0.0001 | 2084 | -0.000011 (-0.111 bp) | -0.36 | -0.0064 | no | -0.000274 (-2.744 bp) | no |
| derivs | basis_bps | 15 | 5005 | -0.000025 (-0.246 bp) | -0.56 | 0.0001 | 2084 | -0.000059 (-0.594 bp) | -1.21 | -0.0186 | yes | -0.000360 (-3.602 bp) | no |
| derivs | basis_bps | 60 | 5005 | 0.000062 (+0.616 bp) | 0.77 | 0.0002 | 2084 | -0.000095 (-0.947 bp) | -1.59 | -0.1115 | no | -0.000240 (-2.405 bp) | no |
| control_atr_z | z | 5 | 4983 | -0.000007 (-0.073 bp) | -0.23 | 0.0000 | 2086 | 0.000021 (+0.210 bp) | 0.55 | -0.0061 | no | -0.000353 (-3.526 bp) | no |
| control_atr_z | z | 15 | 4983 | 0.000035 (+0.352 bp) | 0.54 | 0.0002 | 2086 | -0.000077 (-0.770 bp) | -1.06 | -0.0206 | no | -0.000392 (-3.915 bp) | no |
| control_atr_z | z | 60 | 4983 | -0.000007 (-0.070 bp) | -0.09 | 0.0000 | 2086 | -0.000117 (-1.172 bp) | -1.53 | -0.1096 | yes | -0.000113 (-1.135 bp) | no |

iid t is omitted on purpose — overlapping 15m/60m inflates it.

## |x| > τ signed fee-on (maker, holdout)

| family | feature | h | τ | n | fee-on | t | survives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| book | tob_imb | 5 | 0.0 | 2084 | -0.000226 (-2.258 bp) | -6.71 | no |
| book | tob_imb | 5 | 0.5 | 1305 | -0.000243 (-2.425 bp) | -5.59 | no |
| book | tob_imb | 5 | 1.0 | 0 | n/a | n/a | no |
| book | tob_imb | 5 | 1.5 | 0 | n/a | n/a | no |
| book | tob_imb | 15 | 0.0 | 2084 | -0.000213 (-2.127 bp) | -3.82 | no |
| book | tob_imb | 15 | 0.5 | 1305 | -0.000226 (-2.265 bp) | -3.23 | no |
| book | tob_imb | 15 | 1.0 | 0 | n/a | n/a | no |
| book | tob_imb | 15 | 1.5 | 0 | n/a | n/a | no |
| book | tob_imb | 60 | 0.0 | 2084 | -0.000075 (-0.752 bp) | -0.77 | no |
| book | tob_imb | 60 | 0.5 | 1305 | -0.000129 (-1.288 bp) | -1.06 | no |
| book | tob_imb | 60 | 1.0 | 0 | n/a | n/a | no |
| book | tob_imb | 60 | 1.5 | 0 | n/a | n/a | no |
| book | micro_bps | 5 | 0.0 | 2084 | -0.000226 (-2.258 bp) | -6.71 | no |
| book | micro_bps | 5 | 0.5 | 25 | 0.000164 (+1.642 bp) | 0.44 | no |
| book | micro_bps | 5 | 1.0 | 6 | 0.000718 (+7.177 bp) | 0.65 | no |
| book | micro_bps | 5 | 1.5 | 1 | 0.001788 (+17.880 bp) | n/a | no |
| book | micro_bps | 15 | 0.0 | 2084 | -0.000213 (-2.127 bp) | -3.82 | no |
| book | micro_bps | 15 | 0.5 | 25 | -0.000318 (-3.185 bp) | -0.61 | no |
| book | micro_bps | 15 | 1.0 | 6 | -0.000217 (-2.173 bp) | -0.25 | no |
| book | micro_bps | 15 | 1.5 | 1 | -0.002139 (-21.392 bp) | n/a | no |
| book | micro_bps | 60 | 0.0 | 2084 | -0.000075 (-0.752 bp) | -0.77 | no |
| book | micro_bps | 60 | 0.5 | 25 | -0.001886 (-18.860 bp) | -1.96 | no |
| book | micro_bps | 60 | 1.0 | 6 | -0.001394 (-13.935 bp) | -0.84 | no |
| book | micro_bps | 60 | 1.5 | 1 | 0.006462 (+64.617 bp) | n/a | no |
| book | spread_z | 5 | 0.0 | 2085 | -0.000202 (-2.024 bp) | -6.01 | no |
| book | spread_z | 5 | 0.5 | 190 | -0.000258 (-2.581 bp) | -2.16 | no |
| book | spread_z | 5 | 1.0 | 148 | -0.000413 (-4.130 bp) | -2.94 | no |
| book | spread_z | 5 | 1.5 | 116 | -0.000463 (-4.635 bp) | -3.00 | no |
| book | spread_z | 15 | 0.0 | 2085 | -0.000540 (-5.401 bp) | -9.73 | no |
| book | spread_z | 15 | 0.5 | 190 | -0.000059 (-0.586 bp) | -0.31 | no |
| book | spread_z | 15 | 1.0 | 148 | 0.000268 (+2.683 bp) | 1.21 | no |
| book | spread_z | 15 | 1.5 | 116 | 0.000251 (+2.509 bp) | 1.01 | no |
| book | spread_z | 60 | 0.0 | 2085 | -0.001267 (-12.669 bp) | -13.34 | no |
| book | spread_z | 60 | 0.5 | 190 | 0.000803 (+8.030 bp) | 2.60 | no |
| book | spread_z | 60 | 1.0 | 148 | 0.001198 (+11.985 bp) | 3.29 | no |
| book | spread_z | 60 | 1.5 | 116 | 0.001424 (+14.239 bp) | 3.46 | no |
| book | depth_imb | 5 | 0.0 | 2085 | -0.000330 (-3.300 bp) | -9.79 | no |
| book | depth_imb | 5 | 0.5 | 850 | -0.000373 (-3.726 bp) | -6.91 | no |
| book | depth_imb | 5 | 1.0 | 0 | n/a | n/a | no |
| book | depth_imb | 5 | 1.5 | 0 | n/a | n/a | no |
| book | depth_imb | 15 | 0.0 | 2085 | -0.000381 (-3.807 bp) | -6.83 | no |
| book | depth_imb | 15 | 0.5 | 850 | -0.000495 (-4.951 bp) | -5.64 | no |
| book | depth_imb | 15 | 1.0 | 0 | n/a | n/a | no |
| book | depth_imb | 15 | 1.5 | 0 | n/a | n/a | no |
| book | depth_imb | 60 | 0.0 | 2085 | -0.000390 (-3.902 bp) | -4.01 | no |
| book | depth_imb | 60 | 0.5 | 850 | -0.000525 (-5.246 bp) | -3.52 | no |
| book | depth_imb | 60 | 1.0 | 0 | n/a | n/a | no |
| book | depth_imb | 60 | 1.5 | 0 | n/a | n/a | no |
| book | book_slope_bps | 5 | 0.0 | 2085 | -0.000316 (-3.159 bp) | -9.37 | no |
| book | book_slope_bps | 5 | 0.5 | 1189 | -0.000308 (-3.082 bp) | -6.83 | no |
| book | book_slope_bps | 5 | 1.0 | 634 | -0.000298 (-2.976 bp) | -4.61 | no |
| book | book_slope_bps | 5 | 1.5 | 290 | -0.000210 (-2.104 bp) | -2.14 | no |
| book | book_slope_bps | 15 | 0.0 | 2085 | -0.000422 (-4.215 bp) | -7.57 | no |
| book | book_slope_bps | 15 | 0.5 | 1189 | -0.000506 (-5.058 bp) | -6.74 | no |
| book | book_slope_bps | 15 | 1.0 | 634 | -0.000572 (-5.723 bp) | -5.35 | no |
| book | book_slope_bps | 15 | 1.5 | 290 | -0.000537 (-5.371 bp) | -3.12 | no |
| book | book_slope_bps | 60 | 0.0 | 2085 | -0.000562 (-5.617 bp) | -5.78 | no |
| book | book_slope_bps | 60 | 0.5 | 1189 | -0.000857 (-8.571 bp) | -6.63 | no |
| book | book_slope_bps | 60 | 1.0 | 634 | -0.001014 (-10.144 bp) | -5.66 | no |
| book | book_slope_bps | 60 | 1.5 | 290 | -0.000574 (-5.738 bp) | -2.18 | no |
| flow | trade_imb | 5 | 0.0 | 2086 | -0.000286 (-2.856 bp) | -8.47 | no |
| flow | trade_imb | 5 | 0.5 | 1172 | -0.000235 (-2.346 bp) | -5.27 | no |
| flow | trade_imb | 5 | 1.0 | 0 | n/a | n/a | no |
| flow | trade_imb | 5 | 1.5 | 0 | n/a | n/a | no |
| flow | trade_imb | 15 | 0.0 | 2086 | -0.000375 (-3.751 bp) | -6.73 | no |
| flow | trade_imb | 15 | 0.5 | 1172 | -0.000384 (-3.841 bp) | -5.40 | no |
| flow | trade_imb | 15 | 1.0 | 0 | n/a | n/a | no |
| flow | trade_imb | 15 | 1.5 | 0 | n/a | n/a | no |
| flow | trade_imb | 60 | 0.0 | 2086 | -0.000372 (-3.722 bp) | -3.83 | no |
| flow | trade_imb | 60 | 0.5 | 1172 | -0.000247 (-2.471 bp) | -1.89 | no |
| flow | trade_imb | 60 | 1.0 | 0 | n/a | n/a | no |
| flow | trade_imb | 60 | 1.5 | 0 | n/a | n/a | no |
| flow | signed_vol_z | 5 | 0.0 | 2086 | -0.000248 (-2.478 bp) | -7.36 | no |
| flow | signed_vol_z | 5 | 0.5 | 524 | -0.000187 (-1.865 bp) | -2.65 | no |
| flow | signed_vol_z | 5 | 1.0 | 257 | -0.000134 (-1.338 bp) | -1.33 | no |
| flow | signed_vol_z | 5 | 1.5 | 164 | -0.000056 (-0.561 bp) | -0.42 | no |
| flow | signed_vol_z | 15 | 0.0 | 2086 | -0.000305 (-3.045 bp) | -5.46 | no |
| flow | signed_vol_z | 15 | 0.5 | 524 | -0.000294 (-2.941 bp) | -2.67 | no |
| flow | signed_vol_z | 15 | 1.0 | 257 | -0.000303 (-3.025 bp) | -1.95 | no |
| flow | signed_vol_z | 15 | 1.5 | 164 | -0.000305 (-3.049 bp) | -1.47 | no |
| flow | signed_vol_z | 60 | 0.0 | 2086 | -0.000119 (-1.190 bp) | -1.22 | no |
| flow | signed_vol_z | 60 | 0.5 | 524 | -0.000156 (-1.557 bp) | -0.87 | no |
| flow | signed_vol_z | 60 | 1.0 | 257 | -0.000326 (-3.262 bp) | -1.36 | no |
| flow | signed_vol_z | 60 | 1.5 | 164 | -0.000512 (-5.116 bp) | -1.68 | no |
| flow | cvd_z | 5 | 0.0 | 2086 | -0.000333 (-3.334 bp) | -9.89 | no |
| flow | cvd_z | 5 | 0.5 | 1693 | -0.000340 (-3.399 bp) | -9.21 | no |
| flow | cvd_z | 5 | 1.0 | 1186 | -0.000349 (-3.487 bp) | -7.88 | no |
| flow | cvd_z | 5 | 1.5 | 703 | -0.000426 (-4.257 bp) | -7.22 | no |
| flow | cvd_z | 15 | 0.0 | 2086 | -0.000203 (-2.034 bp) | -3.65 | no |
| flow | cvd_z | 15 | 0.5 | 1693 | -0.000191 (-1.907 bp) | -3.08 | no |
| flow | cvd_z | 15 | 1.0 | 1186 | -0.000119 (-1.192 bp) | -1.61 | no |
| flow | cvd_z | 15 | 1.5 | 703 | 0.000158 (+1.584 bp) | 1.65 | no |
| flow | cvd_z | 60 | 0.0 | 2086 | -0.000356 (-3.555 bp) | -3.66 | no |
| flow | cvd_z | 60 | 0.5 | 1693 | -0.000383 (-3.829 bp) | -3.57 | no |
| flow | cvd_z | 60 | 1.0 | 1186 | -0.000236 (-2.362 bp) | -1.84 | no |
| flow | cvd_z | 60 | 1.5 | 703 | -0.000278 (-2.775 bp) | -1.88 | no |
| derivs | funding | 5 | 0.0 | 2084 | -0.000395 (-3.951 bp) | -11.73 | no |
| derivs | funding | 5 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding | 5 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding | 5 | 1.5 | 0 | n/a | n/a | no |
| derivs | funding | 15 | 0.0 | 2084 | -0.000586 (-5.856 bp) | -10.56 | no |
| derivs | funding | 15 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding | 15 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding | 15 | 1.5 | 0 | n/a | n/a | no |
| derivs | funding | 60 | 0.0 | 2084 | -0.001434 (-14.336 bp) | -15.23 | no |
| derivs | funding | 60 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding | 60 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding | 60 | 1.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 5 | 0.0 | 75 | -0.000180 (-1.796 bp) | -1.40 | no |
| derivs | funding_chg | 5 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 5 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding_chg | 5 | 1.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 15 | 0.0 | 75 | -0.000172 (-1.723 bp) | -0.81 | no |
| derivs | funding_chg | 15 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 15 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding_chg | 15 | 1.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 60 | 0.0 | 75 | 0.000193 (+1.934 bp) | 0.53 | no |
| derivs | funding_chg | 60 | 0.5 | 0 | n/a | n/a | no |
| derivs | funding_chg | 60 | 1.0 | 0 | n/a | n/a | no |
| derivs | funding_chg | 60 | 1.5 | 0 | n/a | n/a | no |
| derivs | premium_bps | 5 | 0.0 | 2050 | -0.000300 (-2.996 bp) | -8.80 | no |
| derivs | premium_bps | 5 | 0.5 | 1774 | -0.000336 (-3.359 bp) | -9.34 | no |
| derivs | premium_bps | 5 | 1.0 | 1455 | -0.000353 (-3.532 bp) | -9.07 | no |
| derivs | premium_bps | 5 | 1.5 | 1242 | -0.000369 (-3.692 bp) | -9.02 | no |
| derivs | premium_bps | 15 | 0.0 | 2050 | -0.000291 (-2.908 bp) | -5.19 | no |
| derivs | premium_bps | 15 | 0.5 | 1774 | -0.000337 (-3.370 bp) | -5.71 | no |
| derivs | premium_bps | 15 | 1.0 | 1455 | -0.000421 (-4.209 bp) | -6.63 | no |
| derivs | premium_bps | 15 | 1.5 | 1242 | -0.000435 (-4.353 bp) | -6.58 | no |
| derivs | premium_bps | 60 | 0.0 | 2050 | -0.000231 (-2.308 bp) | -2.36 | no |
| derivs | premium_bps | 60 | 0.5 | 1774 | -0.000383 (-3.829 bp) | -3.72 | no |
| derivs | premium_bps | 60 | 1.0 | 1455 | -0.000487 (-4.869 bp) | -4.37 | no |
| derivs | premium_bps | 60 | 1.5 | 1242 | -0.000523 (-5.234 bp) | -4.41 | no |
| derivs | premium_chg | 5 | 0.0 | 2074 | -0.000250 (-2.504 bp) | -7.40 | no |
| derivs | premium_chg | 5 | 0.5 | 969 | -0.000221 (-2.215 bp) | -4.32 | no |
| derivs | premium_chg | 5 | 1.0 | 438 | -0.000170 (-1.696 bp) | -2.18 | no |
| derivs | premium_chg | 5 | 1.5 | 201 | -0.000294 (-2.940 bp) | -2.20 | no |
| derivs | premium_chg | 15 | 0.0 | 2074 | -0.000259 (-2.590 bp) | -4.63 | no |
| derivs | premium_chg | 15 | 0.5 | 969 | -0.000301 (-3.014 bp) | -3.65 | no |
| derivs | premium_chg | 15 | 1.0 | 438 | -0.000244 (-2.444 bp) | -1.91 | no |
| derivs | premium_chg | 15 | 1.5 | 201 | -0.000400 (-4.003 bp) | -2.11 | no |
| derivs | premium_chg | 60 | 0.0 | 2074 | -0.000303 (-3.029 bp) | -3.11 | no |
| derivs | premium_chg | 60 | 0.5 | 969 | -0.000266 (-2.655 bp) | -1.80 | no |
| derivs | premium_chg | 60 | 1.0 | 438 | -0.000280 (-2.802 bp) | -1.29 | no |
| derivs | premium_chg | 60 | 1.5 | 201 | -0.000405 (-4.049 bp) | -1.27 | no |
| derivs | basis_bps | 5 | 0.0 | 2077 | -0.000274 (-2.744 bp) | -8.11 | no |
| derivs | basis_bps | 5 | 0.5 | 746 | -0.000298 (-2.978 bp) | -4.91 | no |
| derivs | basis_bps | 5 | 1.0 | 448 | -0.000292 (-2.919 bp) | -3.44 | no |
| derivs | basis_bps | 5 | 1.5 | 290 | -0.000326 (-3.264 bp) | -3.17 | no |
| derivs | basis_bps | 15 | 0.0 | 2077 | -0.000360 (-3.602 bp) | -6.44 | no |
| derivs | basis_bps | 15 | 0.5 | 746 | -0.000205 (-2.048 bp) | -2.03 | no |
| derivs | basis_bps | 15 | 1.0 | 448 | -0.000160 (-1.602 bp) | -1.19 | no |
| derivs | basis_bps | 15 | 1.5 | 290 | -0.000103 (-1.027 bp) | -0.59 | no |
| derivs | basis_bps | 60 | 0.0 | 2077 | -0.000240 (-2.405 bp) | -2.47 | no |
| derivs | basis_bps | 60 | 0.5 | 746 | -0.000397 (-3.968 bp) | -2.30 | no |
| derivs | basis_bps | 60 | 1.0 | 448 | -0.000363 (-3.627 bp) | -1.55 | no |
| derivs | basis_bps | 60 | 1.5 | 290 | -0.000625 (-6.247 bp) | -2.11 | no |
| control_atr_z | z | 5 | 0.0 | 2086 | -0.000353 (-3.526 bp) | -10.47 | no |
| control_atr_z | z | 5 | 0.5 | 1458 | -0.000357 (-3.570 bp) | -9.00 | no |
| control_atr_z | z | 5 | 1.0 | 925 | -0.000332 (-3.317 bp) | -6.79 | no |
| control_atr_z | z | 5 | 1.5 | 494 | -0.000288 (-2.880 bp) | -4.27 | no |
| control_atr_z | z | 15 | 0.0 | 2086 | -0.000392 (-3.915 bp) | -7.03 | no |
| control_atr_z | z | 15 | 0.5 | 1458 | -0.000376 (-3.762 bp) | -5.60 | no |
| control_atr_z | z | 15 | 1.0 | 925 | -0.000454 (-4.544 bp) | -5.41 | no |
| control_atr_z | z | 15 | 1.5 | 494 | -0.000407 (-4.074 bp) | -3.37 | no |
| control_atr_z | z | 60 | 0.0 | 2086 | -0.000113 (-1.135 bp) | -1.17 | no |
| control_atr_z | z | 60 | 0.5 | 1458 | -0.000082 (-0.819 bp) | -0.71 | no |
| control_atr_z | z | 60 | 1.0 | 925 | -0.000041 (-0.411 bp) | -0.29 | no |
| control_atr_z | z | 60 | 1.5 | 494 | -0.000089 (-0.893 bp) | -0.45 | no |

## Closest misses (still FAIL)

OLS HAC can light up while fee-on stays negative — that is not EV+.

- `book.micro_bps` 5m: HO t=+1.98, train fee-on=-2.34 bp, HO fee-on=-2.26 bp.
- `flow.signed_vol_z` 5m: HO t=+2.51, train fee-on=-2.67 bp, HO fee-on=-2.48 bp.
- `derivs.funding` 60m: HO t=-3.50, train fee-on=+2.40 bp, HO fee-on=-14.34 bp.
- `derivs.funding_chg` 5m: HO t=-2.36, train fee-on=-1.39 bp, HO fee-on=-1.80 bp.
- `derivs.funding_chg` 15m: HO t=-2.15, train fee-on=+0.46 bp, HO fee-on=-1.72 bp.
- `derivs.funding_chg` 60m: HO t=-2.80, train fee-on=-0.97 bp, HO fee-on=+1.93 bp.
- `derivs.premium_chg` 5m: HO t=-2.07, train fee-on=-2.88 bp, HO fee-on=-2.50 bp.


## Caveats

- CH tape is Aug 6–13 (mid ~53–59). It does **not** overlap the Aug 18+ public-candle ATR memo or the live paper soak.
- Last-in-bar L2 / context is still optimistic vs live queue / latency.
- Funding is slow vs 5–60m; a PASS on raw funding would be treated as carry, not microstructure.
- Linear EV ≠ a join quote. Autopsy lesson: do not put a mid offset under join.

## Artifacts

- JSON: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/alt_signal_scan/alt_signal_scan.json`
- MD: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/ALT_SIGNAL_SCAN.md`
- PNG: `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/alt_signal_scan/holdout_t_hac.png`, `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/alt_signal_scan/holdout_fee_on.png`

No LIVE / paper. No commits from this runner.
