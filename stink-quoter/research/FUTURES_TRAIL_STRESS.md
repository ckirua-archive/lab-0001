# Futures trail stress (live 10-name book)

**Window:** 2026-01-01 → 2026-04-01  
**Symbols:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD  
**Mode:** both @1x fees+funding  
**Noise:** range×1.35, basis σ=2.5bps, touch_p=0.85, adverse_entry=1.5bps, MC n=12  
**Recommendation:** Switch live futures trail to +8/−4  

## Clean path

| trail | fills | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|--------:|--------:|-------:|------:|
| trail_8_4 | 2035 | 121.13 | 16.2 | 21.45 | -2.11 |
| trail_12_6 | 1876 | 99.30 | 14.5 | 16.86 | -2.08 |
| trail_12_4 | 1876 | 112.44 | 16.3 | 18.87 | -1.99 |
| trail_16_8 | 1730 | 79.11 | 12.6 | 12.63 | -2.38 |

## Noisy Monte Carlo

| trail | net mean | p10 | p50 | p90 | %>+0 | fills mean | Δ vs 12/6 |
|-------|---------:|----:|----:|----:|-----:|-----------:|----------:|
| trail_8_4 | 418.19 | 412.12 | 417.18 | 423.86 | 100% | 3294 | +23.84 |
| trail_12_6 | 394.35 | 389.28 | 393.47 | 399.34 | 100% | 3210 | +0.00 |
| trail_12_4 | 417.77 | 411.97 | 417.07 | 422.96 | 100% | 3211 | +23.43 |
| trail_16_8 | 368.87 | 358.47 | 369.43 | 375.88 | 100% | 3081 | -25.47 |

## Notes

- Path noise fattens wicks + small AR(1) basis on PF_ OHLC; profile/flow still from spot proxy.
- Touch-miss + adverse entry approximate queue / maker slippage — still not L2.
- Absolute noisy PnL is **higher** than clean (fatter wicks → more trail exits / touches). Use this for **relative** trail ranking, not as a dollar forecast.
- Promote 8/4 only if clean *and* MC mean beat 12/6 and p10 is not much worse.
