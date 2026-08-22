# HYPE slow trend + ATR bands (research)

Bar-based quote model -- not a live/paper flip. Isolated from Deribit trend_fair.

## Tape

- Source: `hl_candleSnapshot` coin `HYPE`
- Window: `2026-08-18T08:27:00+00:00` -> `2026-08-21T21:30:00+00:00` (5104 x 1m bars, 85.0 h)
- Close: `59.51` -> `76.74`

## Formulas (causal, bar i uses indicators from i-1)

Bar mid:

```
mid_i = 0.5 * (high_i + low_i)
```

EWMA (slow), half-life H bars (default **45**):

```
alpha = 1 - exp(-ln 2 / H)
ewma_i = (1-alpha) * ewma_{i-1} + alpha * mid_i     (seed ewma_0 = mid_0)
```

Hull MA (fast), period n (default **21**):

```
WMA(x, p) = sum_{j=1..p} j * x_{end-p+j}  /  (p(p+1)/2)
HMA(n) = WMA( 2*WMA(n/2) - WMA(n) , round(sqrt(n)) )
```

Blend fair (default **0.50 HMA / 0.50 EWMA**):

```
fair = w * HMA + (1-w) * EWMA     (falls back to the one that exists)
```

Wilder ATR, period p (default **14**), price units:

```
TR_i = max(H-L, |H-C_{i-1}|, |L-C_{i-1}|)
ATR_p = SMA(TR, p)                 then  ATR_i = (ATR_{i-1}*(p-1) + TR_i) / p
half  = max( k * ATR , fee_floor )
fee_floor = max( mid*(maker+taker+buffer)*1e-4 / 2 , mid*(maker+buffer)*1e-4 )
```

Defaults: maker **1.5 bp**, taker **3.5 bp**, buffer **0.5 bp** (HL perp + existing join_as floor).

Inventory skew (optional, lambda default **0.5**):

```
q_norm = clip( pos / (soft_frac * max_pos) , -1, +1 )
center = fair - lambda * q_norm * ATR     # long -> lower quotes (flatten)
bid, ask = center - half, center + half
```

Execution: maker fill at the resting quote when the bar low/high crosses. Both sides may fill in one bar (flatten-first). Soft band halves clip; hard band is flatten-only. Mark leftover inventory to bar close. Fee-on = cash + pos*close.

Lookbacks: HMA n=21, EWMA hl=45 bars, ATR p=14. k grid: 0.25, 0.5, 1.0, 1.5. Default k=0.5, lambda=0.5.

## Named arms (default k=0.5)

| arm | fee-on $ | fees $ | inv MTM $ | leftover | fills | max abs pos | max DD $ |
|-----|----------|--------|-----------|----------|-------|-------------|----------|
| `hft_baseline` | -59.34 | 20.48 | -1362.15 | -17.750 | 6406 | 20.000 | 175.93 |
| `ewma_mid_atr` | -383.34 | 11.74 | -1189.49 | -15.500 | 3514 | 20.000 | 389.96 |
| `hma_mid_atr` | -294.13 | 15.47 | -1208.67 | -15.750 | 4812 | 20.000 | 308.91 |
| `blend_mid_atr` | -228.32 | 11.46 | -824.97 | -10.750 | 3613 | 20.000 | 286.13 |
| `blend_mid_atr_invskew` | -265.23 | 13.52 | -1131.93 | -14.750 | 3886 | 20.000 | 293.01 |

## k-sweep (fee-on $)

| k | ewma | hma | blend | blend+invskew |
|---|------|-----|-------|---------------|
| 0.25 | -411.21 | -351.35 | -248.97 | -290.56 |
| 0.5 | -383.34 | -294.13 | -228.32 | -265.23 |
| 1 | -321.39 | -275.62 | -177.57 | -207.78 |
| 1.5 | -268.44 | -39.15 | -169.10 | -172.01 |

## Promote (research)

- Same-tape baseline: `hft_baseline` (mid-join / fee-floor half-spread on these 1m bars).
- Best sweep combo: `hma_mid_atr_k1.5` -- **PASS** vs mid-join
- Reason: fee-on beats same-tape mid-join and |Δ|/DD ≤ 1.5× baseline
- Default-k named arms vs mid-join: `blend_mid_atr` -- FAIL (best fee-on among slow arms; inventory or equity gate failed)

Caveats: this tape is a large HYPE up-move. Wide HMA bands can beat a tight join by filling less, but the winner still pins the hard inventory band. Do not read a thin fee-on win as an edge. 5m check and default k=0.5 arms are the honesty test.

## Off-tape HFT reference (do not compare $1:1)

- `sober_fair_tox_inv` on CH tick Aug 6-13 2026 (mid ~55; not this candle window)
- fee-on `-32.10`, fills `3610`, max |pos| `20.00`, max DD `32.17`, hours `6.20`
- Off-tape HFT reference only; not the promote baseline.

## 5m robustness (same formulas, resampled 1m->5m)

- Bars: 1022, hours 85.08333333333333
- Baseline fee-on `-112.94` vs best `blend_mid_atr_invskew` `-229.09` -- FAIL

## Artifacts

- `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/slow_trend_atr/slow_trend_atr.json`
- `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/slow_trend_atr/slow_trend_atr_equity.png`

No LIVE / paper systemd changes. No commits from this runner.
