# Spot expand + trail stress (with fees)

**Window:** 2026-01-01 → 2026-04-01  
**Fees:** `fee_bps on entry notional + exit notional (2 ≈ 4bps RT)`  
**Best expanded@fee2:** `trail_8_4`  
**Prefer 8/4 @fee2:** True  
**Expanded beats prior6 @fee2 (12/6):** True  
**HYPE:** excluded from all spot books  

## prior6 (6 pairs)

Pairs: XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD

### fee0

| trail | fills | win% | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|-----:|--------:|--------:|-------:|------:|
| trail_8_4 | 430 | 94.9 | 29.55 | 19.1 | 8.54 | -1.98 |
| trail_12_6 | 412 | 91.3 | 23.59 | 16.0 | 6.43 | -2.04 |
| trail_12_4 | 412 | 91.3 | 26.06 | 17.6 | 7.03 | -1.98 |
| trail_16_8 | 392 | 89.0 | 20.22 | 14.3 | 5.32 | -2.05 |

### fee2

| trail | fills | win% | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|-----:|--------:|--------:|-------:|------:|
| trail_8_4 | 430 | 94.7 | 23.15 | 15.0 | 6.75 | -1.98 |
| trail_12_6 | 412 | 91.0 | 17.44 | 12.0 | 4.82 | -2.55 |
| trail_12_4 | 412 | 91.0 | 19.92 | 13.6 | 5.43 | -2.36 |
| trail_16_8 | 392 | 88.5 | 14.38 | 10.3 | 3.84 | -2.38 |

## expanded (16 pairs)

Pairs: XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD, ZECUSD, TAOUSD, SUIUSD, XDGUSD, BCHUSD, UNIUSD, AVAXUSD, NEARUSD, ENAUSD, ONDOUSD

### fee0

| trail | fills | win% | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|-----:|--------:|--------:|-------:|------:|
| trail_8_4 | 718 | 93.5 | 52.04 | 19.8 | 11.71 | -1.98 |
| trail_12_6 | 680 | 89.0 | 42.01 | 17.0 | 8.80 | -1.98 |
| trail_12_4 | 680 | 89.0 | 45.20 | 18.2 | 9.43 | -1.98 |
| trail_16_8 | 643 | 86.9 | 36.52 | 15.6 | 7.52 | -1.98 |

### fee2

| trail | fills | win% | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|-----:|--------:|--------:|-------:|------:|
| trail_8_4 | 718 | 93.3 | 41.19 | 15.8 | 9.34 | -1.98 |
| trail_12_6 | 680 | 88.7 | 31.74 | 13.0 | 6.73 | -2.07 |
| trail_12_4 | 680 | 88.7 | 34.92 | 14.2 | 7.36 | -1.98 |
| trail_16_8 | 643 | 86.3 | 26.81 | 11.6 | 5.59 | -2.03 |

### Attribution trail_8_4 fee2

| pair | fills | net_usd |
|------|------:|--------:|
| SOLUSD | 131 | 9.02 |
| TAOUSD | 90 | 6.00 |
| ETHUSD | 126 | 5.63 |
| ZECUSD | 92 | 4.40 |
| XRPUSD | 93 | 3.85 |
| XBTUSD | 44 | 3.47 |
| SUIUSD | 46 | 3.03 |
| XDGUSD | 55 | 3.02 |
| UNIUSD | 2 | 1.49 |
| BCHUSD | 11 | 0.63 |
| ONDOUSD | 2 | 0.48 |
| ENAUSD | 2 | 0.33 |
| AVAXUSD | 4 | 0.29 |
| LINKUSD | 3 | 0.15 |
| ADAUSD | 16 | 0.05 |
| NEARUSD | 1 | -0.64 |

## Live notes

- **HYPE excluded** from spot research and live (held outside bot). Forever off spot.
- **Live graduated 2026-08-08:** prior-6 USDC + **XDGUSDC, BCHUSDC, AVAXUSDC** (AssetPairs online). Trail switched to **+8/−4** via shared `vol5_lb48_lvn_params` (futures live aligned).
- **Skipped (no USDC book on Kraken):** TAOUSDC, ZECUSDC, SUIUSDC, UNIUSDC, NEARUSDC, DOGEUSDC, HYPEUSDC — those stay USD/ZUSD-only; do not invent USDC altnames.
- Research rank preference was TAO→ZEC→SUI→XDG→UNI→BCH; only XDG/BCH (plus AVAX, next online USDC) could graduate.
