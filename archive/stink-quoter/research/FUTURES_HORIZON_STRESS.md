# Futures exit-horizon stress (live 10-name book)

**Window:** 2026-01-01 → 2026-04-01  
**Symbols:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD  
**Trail (fixed):** +8/−4  
**Horizons:** 15, 20, 30, 45, 60 m (+ timeout-only controls at 15/30)  
**Mode:** both @1x fees+funding  
**Noise:** range×1.35, basis σ=2.5bps, touch_p=0.85, adverse_entry=1.5bps, MC n=12  
**Recommendation:** Keep live exit_horizon_m=15 (trail +8/−4). Futures stress mildly favors h=30 (taker+taker test $33.10 vs h15 $30.91), but spot USDC-proxy prefers h15 ($27.25 vs h30 $25.09). Optional futures-only bump only after explicit approval — no live cutover in this step.  

## Decision rule

Rank by walk-forward test net under taker+taker + MC p10; require clean/MC not to disagree badly; prefer longer H only if test net improves and dead-flat-timeout rate/loss drops without large maxDD worsening. No live cutover in this step.

- **Action:** `keep_15`  
- **Best key:** `trail_8_4_h15`  

## Fee model: maker_taker (maker 2 / taker 5 → RT 7 bps)

### Clean path

| config | fills | net_usd | avg_bps | hold_m | win% | %trail | %timeout | dead-flat TO | mean PnL TO | mean PnL trail | sharpe | maxDD | fees |
|--------|------:|--------:|--------:|-------:|-----:|-------:|---------:|-------------:|------------:|---------------:|-------:|------:|-----:|
| trail_8_4_h15 | 2035 | 121.13 | 16.2 | 1.8 | 87% | 97% | 3% | 0.2% | -0.353 | 0.072 | 21.45 | -2.11 | 54.18 |
| trail_8_4_h20 | 2018 | 122.33 | 16.5 | 1.9 | 87% | 97% | 3% | 0.1% | -0.367 | 0.072 | 22.62 | -1.68 | 53.73 |
| trail_8_4_h30 | 1991 | 123.73 | 16.9 | 2.1 | 88% | 98% | 2% | 0.2% | -0.389 | 0.072 | 23.02 | -1.60 | 53.02 |
| trail_8_4_h45 | 1969 | 119.73 | 16.5 | 2.5 | 88% | 98% | 2% | 0.1% | -0.502 | 0.072 | 20.38 | -1.65 | 52.43 |
| trail_8_4_h60 | 1953 | 119.75 | 16.7 | 2.7 | 88% | 98% | 2% | 0.0% | -0.594 | 0.072 | 20.42 | -1.98 | 52.01 |
| timeout_h15 | 919 | 24.66 | 7.2 | 15.0 | 56% | 0% | 100% | 9.2% | 0.027 | 0.000 | 2.52 | -5.24 | 24.81 |
| timeout_h30 | 727 | 9.89 | 3.4 | 30.0 | 54% | 0% | 100% | 5.9% | 0.014 | 0.000 | 0.87 | -7.50 | 19.75 |

### Noisy Monte Carlo

| config | net mean | p10 | p50 | p90 | %>+0 | fills mean | dead-flat TO mean | Δ vs h15 |
|--------|---------:|----:|----:|----:|-----:|-----------:|-----------------:|---------:|
| trail_8_4_h15 | 418.19 | 412.12 | 417.18 | 423.86 | 100% | 3294 | 0.0% | +0.00 |
| trail_8_4_h20 | 418.35 | 411.95 | 418.29 | 422.60 | 100% | 3294 | 0.0% | +0.16 |
| trail_8_4_h30 | 418.20 | 412.32 | 417.24 | 424.77 | 100% | 3291 | 0.0% | +0.02 |
| trail_8_4_h45 | 417.89 | 411.80 | 416.97 | 422.22 | 100% | 3288 | 0.0% | -0.30 |
| trail_8_4_h60 | 418.20 | 410.78 | 417.64 | 423.80 | 100% | 3287 | 0.0% | +0.02 |
| timeout_h15 | 59.55 | 50.16 | 58.18 | 67.80 | 100% | 1155 | 8.3% | -358.64 |
| timeout_h30 | 48.20 | 41.37 | 47.95 | 56.20 | 100% | 887 | 6.6% | -369.98 |

## Fee model: taker_taker (maker 5 / taker 5 → RT 10 bps)

### Clean path

| config | fills | net_usd | avg_bps | hold_m | win% | %trail | %timeout | dead-flat TO | mean PnL TO | mean PnL trail | sharpe | maxDD | fees |
|--------|------:|--------:|--------:|-------:|-----:|-------:|---------:|-------------:|------------:|---------------:|-------:|------:|-----:|
| trail_8_4_h15 | 2035 | 97.91 | 13.2 | 1.8 | 77% | 97% | 3% | 0.3% | -0.365 | 0.061 | 17.48 | -2.32 | 77.39 |
| trail_8_4_h20 | 2018 | 99.30 | 13.5 | 1.9 | 77% | 97% | 3% | 0.2% | -0.379 | 0.061 | 18.51 | -1.85 | 76.75 |
| trail_8_4_h30 | 1991 | 101.00 | 13.9 | 2.1 | 77% | 98% | 2% | 0.2% | -0.400 | 0.061 | 18.93 | -1.62 | 75.74 |
| trail_8_4_h45 | 1969 | 97.26 | 13.5 | 2.5 | 77% | 98% | 2% | 0.1% | -0.513 | 0.061 | 16.68 | -1.80 | 74.90 |
| trail_8_4_h60 | 1953 | 97.46 | 13.7 | 2.7 | 78% | 98% | 2% | 0.1% | -0.605 | 0.061 | 16.74 | -2.21 | 74.30 |
| timeout_h15 | 919 | 14.03 | 4.2 | 15.0 | 54% | 0% | 100% | 11.8% | 0.015 | 0.000 | 1.47 | -5.55 | 35.44 |
| timeout_h30 | 727 | 1.43 | 0.4 | 30.0 | 52% | 0% | 100% | 8.4% | 0.002 | 0.000 | 0.10 | -9.39 | 28.21 |

### Noisy Monte Carlo

| config | net mean | p10 | p50 | p90 | %>+0 | fills mean | dead-flat TO mean | Δ vs h15 |
|--------|---------:|----:|----:|----:|-----:|-----------:|-----------------:|---------:|
| trail_8_4_h15 | 381.16 | 375.36 | 380.41 | 386.61 | 100% | 3294 | 0.0% | +0.00 |
| trail_8_4_h20 | 381.32 | 375.19 | 381.30 | 385.57 | 100% | 3294 | 0.0% | +0.16 |
| trail_8_4_h30 | 381.22 | 375.56 | 380.48 | 387.34 | 100% | 3291 | 0.0% | +0.05 |
| trail_8_4_h45 | 380.93 | 375.12 | 380.20 | 385.22 | 100% | 3288 | 0.0% | -0.23 |
| trail_8_4_h60 | 381.27 | 374.16 | 380.83 | 386.70 | 100% | 3287 | 0.0% | +0.10 |
| timeout_h15 | 46.29 | 37.18 | 44.93 | 54.64 | 100% | 1155 | 11.6% | -334.88 |
| timeout_h30 | 37.92 | 31.13 | 37.68 | 45.91 | 100% | 887 | 9.4% | -343.25 |

## Walk-forward (taker+taker, trail×horizon)

### train: `2026-01-01` → `2026-02-15`

| config | fills | net_usd | %timeout | dead-flat TO | maxDD |
|--------|------:|--------:|---------:|-------------:|------:|
| trail_8_4_h15 | 1154 | 66.64 | 3% | 0.3% | -1.23 |
| trail_8_4_h20 | 1148 | 67.71 | 2% | 0.2% | -1.23 |
| trail_8_4_h30 | 1133 | 67.54 | 2% | 0.1% | -1.29 |
| trail_8_4_h45 | 1123 | 65.88 | 2% | 0.1% | -1.59 |
| trail_8_4_h60 | 1112 | 65.94 | 2% | 0.1% | -1.60 |

### test: `2026-02-15` → `2026-04-01`

| config | fills | net_usd | %timeout | dead-flat TO | maxDD |
|--------|------:|--------:|---------:|-------------:|------:|
| trail_8_4_h15 | 876 | 30.91 | 4% | 0.3% | -2.32 |
| trail_8_4_h20 | 865 | 31.23 | 3% | 0.2% | -1.85 |
| trail_8_4_h30 | 853 | 33.10 | 3% | 0.4% | -1.62 |
| trail_8_4_h45 | 841 | 31.02 | 2% | 0.1% | -1.80 |
| trail_8_4_h60 | 836 | 31.17 | 2% | 0.0% | -2.21 |

## Appendix: spot USDC-live check (trail +8/−4 × horizon @ fee2)

**Pairs (USD tape proxy):** XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD, XDGUSD, BCHUSD, AVAXUSD  
**Note:** USD tape proxies USDC live books (same convention as SPOT_EXPAND_TRAIL)  

| config | fills | net_usd | avg_bps | hold_m | %trail | %timeout | dead-flat TO | maxDD |
|--------|------:|--------:|--------:|-------:|-------:|---------:|-------------:|------:|
| trail_8_4_h15 | 501 | 27.25 | 15.1 | 2.2 | 95% | 5% | 0.0% | -1.98 |
| trail_8_4_h30 | 488 | 25.09 | 14.2 | 2.9 | 96% | 4% | 0.0% | -2.68 |
| trail_8_4_h45 | 477 | 25.19 | 14.5 | 3.5 | 96% | 4% | 0.0% | -3.27 |
| trail_8_4_h60 | 472 | 25.23 | 14.7 | 4.1 | 96% | 4% | 0.0% | -3.35 |

## Notes

- Dead-flat timeout = timeout exit with |price move| < 1 fee round-trip (~7 bps maker+taker, ~10 bps taker+taker) — ADA#2 shape.
- Path noise fattens wicks + small AR(1) basis on PF_ OHLC; profile/flow still from spot proxy.
- Absolute noisy PnL can exceed clean (fatter wicks → more trail touches); use MC for **relative** horizon ranking.
- **No live cutover** from this research step — change services only after approval.

## Fill profile: optimistic vs `live_like`

Same window / book / `trail_8_4_h15` / maker+taker (2/5 bps) as the clean path above. Default sim stays **optimistic** (notebooks comparable). `live_like` adds research-only entry realism:

| knob | optimistic | live_like |
|------|------------|-----------|
| `arm_delay_bars` | 0 (same-bar arm+fill) | 1 (decide bar \(j-1\), fill check on \(j\)) |
| `post_only_reject` | off | on — skip if limit crosses mid at decide |
| `taker_cross_fill` | off (maker entry) | on — fill at limit still, but entry fee = taker when bar trades *through* limit |

### Clean `trail_8_4_h15` @ maker_taker

| profile | fills | net_usd | avg_bps | fees | maxDD | entry taker fills |
|---------|------:|--------:|--------:|-----:|------:|------------------:|
| optimistic | 2035 | 121.13 | 16.2 | 54.18 | -2.11 | 0 |
| live_like | 1780 | -29.72 | -4.2 | 68.24 | -30.58 | 1780 |

**Takeaway:** On 1m OHLC, almost every touch that fills also trades through the limit (`low < limit` / `high > limit`), so `taker_cross_fill` effectively charges taker on entry for the whole book — edge that looked +EV under optimistic maker entry flips negative. Arm delay + post-only also cut fill count (~12%). Treat optimistic as an upper bound; use `live_like` when sizing expectations closer to post-only poll/place lag.

### Invoke

```python
from stink_quoter.futures.sim import run_futures_backtest, resolve_fill_profile

run_futures_backtest(states, params, fill_profile="live_like")
# or knobs: arm_delay_bars=1, post_only_reject=True, taker_cross_fill=True
# CLI: python -m stink_quoter.futures.sim --profile live_like
```
