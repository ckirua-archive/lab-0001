# Futures stink-quoter research (PF_ / EU)

**Scope:** offline sim only — no live futures order changes from this report. Spot live + gateway untouched.

**Window:** 2026-01-01 → 2026-04-01  
**Symbols (loaded):** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_HYPEUSD, PF_DOGEUSD, PF_ZECUSD, PF_NEARUSD, PF_SUIUSD, PF_UNIUSD, PF_TAOUSD, PF_ENAUSD, PF_ONDOUSD, PF_BCHUSD, PF_AVAXUSD  
**Prior-6 baseline:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD  
**Added vs prior:** PF_HYPEUSD, PF_DOGEUSD, PF_ZECUSD, PF_NEARUSD, PF_SUIUSD, PF_UNIUSD, PF_TAOUSD, PF_ENAUSD, PF_ONDOUSD, PF_BCHUSD, PF_AVAXUSD  
**Config:** `vol5_lb48_lvn`, exit `trail +12/-6 bps else 15m`, equity $100, max_positions=1 global  
**Costs (default):** maker 2.0 bps / taker 5.0 bps (Incentive Rebate MTF Linear tier-0) + hourly funding  
**Generated:** unix 1786185074 (353.7s)

## Universe discovery

Liquid-ish filter: 24h notional ≥ $500,000, OI ≥ $400,000, min order ≤ $50, crypto-only, spot 2026Q1 zip proxy required.

- API tradeable PF_ passing filter: **27** (research cap uses top by volume + prior majors)
- Skipped: **247** (reason counts: `{'illiquid_vol24h': 237, 'thin_oi': 220, 'no_spot_zip': 58, 'non_crypto_or_tradfi': 21}`)

### Research set (loaded)

| symbol | tradeable | max lev | min$ | vol24h$ | spot proxy |
|--------|-----------|--------:|-----:|--------:|------------|
| PF_XBTUSD | True | 100x | 6.50 | 223,944,099 | XBTUSD |
| PF_ETHUSD | True | 100x | 1.92 | 91,532,962 | ETHUSD |
| PF_SOLUSD | True | 100x | 0.75 | 44,994,838 | SOLUSD |
| PF_XRPUSD | True | 50x | 1.04 | 16,461,744 | XRPUSD |
| PF_ADAUSD | True | 50x | 0.20 | 16,137,568 | ADAUSD |
| PF_LINKUSD | True | 50x | 0.83 | 1,040,519 | LINKUSD |
| PF_HYPEUSD | True | 50x | 5.48 | 17,124,024 | HYPEUSD |
| PF_DOGEUSD | True | 50x | 0.07 | 6,246,084 | XDGUSD |
| PF_ZECUSD | True | 25x | 5.08 | 5,543,373 | ZECUSD |
| PF_NEARUSD | True | 50x | 1.61 | 2,802,384 | NEARUSD |
| PF_SUIUSD | True | 50x | 0.69 | 2,539,148 | SUIUSD |
| PF_UNIUSD | True | 50x | 0.40 | 2,525,243 | UNIUSD |
| PF_TAOUSD | True | 50x | 1.97 | 1,632,533 | TAOUSD |
| PF_ENAUSD | True | 50x | 0.09 | 1,560,509 | ENAUSD |
| PF_ONDOUSD | True | 50x | 0.35 | 1,514,084 | ONDOUSD |
| PF_BCHUSD | True | 50x | 2.17 | 1,353,270 | BCHUSD |
| PF_AVAXUSD | True | 50x | 0.07 | 1,209,425 | AVAXUSD |

### Notable skips (examples)

| symbol | vol24h$ | reasons |
|--------|--------:|---------|
| PF_BICOUSD | 4,252,039 | thin_oi<400000 |
| PF_XAUTUSD | 3,114,217 | non_crypto_or_tradfi |
| PF_SPCXXUSD | 2,812,752 | non_crypto_or_tradfi,no_spot_zip |
| PF_PAXGUSD | 2,000,512 | non_crypto_or_tradfi |
| PF_ACEUSD | 860,487 | no_spot_zip,thin_oi<400000 |
| PF_QNTUSD | 667,390 | thin_oi<400000 |
| PF_PUMPUSD | 661,586 | thin_oi<400000 |
| PF_XAGUSD | 639,878 | non_crypto_or_tradfi,no_spot_zip |
| PF_KAITOUSD | 621,779 | thin_oi<400000 |
| PF_RENDERUSD | 518,735 | thin_oi<400000 |
| PF_INJUSD | 489,518 | illiquid_vol24h<500000,thin_oi<400000 |
| PF_FARTCOINUSD | 464,225 | illiquid_vol24h<500000,thin_oi<400000 |
| PF_RIVERUSD | 431,801 | illiquid_vol24h<500000,thin_oi<400000 |
| PF_BNBUSD | 426,269 | illiquid_vol24h<500000 |
| PF_WIFUSD | 409,358 | illiquid_vol24h<500000 |

## Data status

- No local PF_ trade warehouse — charts OHLC + funding only from public API.
- Futures /derivatives/api/v3/history returns ~100 recent fills (not Q1 depth).
- Sell/buy flow and volume-profile info bars use spot 2026Q* trades as proxy.
- Mark candles available via charts/v1/mark but research uses trade candles for fills.
- Optimistic bar-touch fill model (same caveat as spot sim).

| symbol | bars | funding | long limits | short limits | proxy |
|--------|-----:|--------:|------------:|-------------:|-------|
| PF_XBTUSD | 129600 | 2158 | 886 | 996 | XBTUSD |
| PF_ETHUSD | 129600 | 2158 | 3276 | 3331 | ETHUSD |
| PF_SOLUSD | 129600 | 2158 | 5025 | 4647 | SOLUSD |
| PF_XRPUSD | 129600 | 2158 | 5004 | 4018 | XRPUSD |
| PF_ADAUSD | 129600 | 2158 | 15275 | 23569 | ADAUSD |
| PF_LINKUSD | 129600 | 2158 | 11562 | 17367 | LINKUSD |
| PF_HYPEUSD | 129600 | 2158 | 13225 | 13913 | HYPEUSD |
| PF_DOGEUSD | 129600 | 2158 | 13663 | 14628 | XDGUSD |
| PF_ZECUSD | 129600 | 2158 | 18449 | 23805 | ZECUSD |
| PF_NEARUSD | 129600 | 2158 | 2865 | 12274 | NEARUSD |
| PF_SUIUSD | 129600 | 2158 | 16059 | 19460 | SUIUSD |
| PF_UNIUSD | 129600 | 2158 | 2573 | 7740 | UNIUSD |
| PF_PEPEUSD | ERR | — | — | — | no_profile_limits |
| PF_TAOUSD | 129600 | 2158 | 17325 | 23380 | TAOUSD |
| PF_ENAUSD | 129600 | 2158 | 1462 | 4131 | ENAUSD |
| PF_ONDOUSD | 129600 | 2158 | 2918 | 3325 | ONDOUSD |
| PF_BCHUSD | 129600 | 2158 | 11476 | 15643 | BCHUSD |
| PF_AVAXUSD | 129600 | 2158 | 10690 | 16169 | AVAXUSD |

## Results (optimistic bar-touch fills)

### Expanded set — fees + funding @ 1x

| mode | fills | L/S | win% | net_usd | funding | fees | avg_bps | sharpe | maxDD | liq |
|------|------:|----:|-----:|--------:|--------:|-----:|--------:|-------:|------:|----:|
| long_only | 1038 | 1038/0 | 91.1 | 58.96 | 0.02 | 27.76 | 15.5 | 14.21 | -1.94 | 0 |
| short_only | 1044 | 0/1044 | 90.2 | 54.05 | -0.01 | 27.55 | 14.6 | 11.50 | -1.77 | 0 |
| both | 2017 | 1001/1016 | 90.4 | 106.27 | 0.01 | 53.67 | 14.6 | 17.03 | -1.97 | 0 |

### Prior-6 — same window / knobs (comparison)

| mode | fills | L/S | win% | net_usd | funding | fees | avg_bps | sharpe | maxDD | liq |
|------|------:|----:|-----:|--------:|--------:|-----:|--------:|-------:|------:|----:|
| long_only | 553 | 553/0 | 89.7 | 27.00 | 0.01 | 14.56 | 13.7 | 9.37 | -1.94 | 0 |
| short_only | 634 | 0/634 | 91.2 | 33.58 | -0.00 | 16.47 | 15.3 | 9.00 | -1.59 | 0 |
| both | 1161 | 542/619 | 90.3 | 57.09 | 0.00 | 30.40 | 14.0 | 12.27 | -2.04 | 0 |

**Expanded vs prior-6 (`both`):** Δnet=$49.18, Δfills=+856.

### Fee0 + funding (comparability to spot fee0 tables)

| mode | fills | L/S | win% | net_usd | funding | avg_bps | sharpe | maxDD |
|------|------:|----:|-----:|--------:|--------:|--------:|-------:|------:|
| long_only | 1038 | 1038/0 | 94.9 | 86.72 | 0.02 | 22.5 | 20.65 | -1.94 |
| short_only | 1044 | 0/1044 | 94.3 | 81.60 | -0.01 | 21.6 | 17.02 | -1.47 |
| both | 2017 | 1001/1016 | 94.4 | 159.94 | 0.01 | 21.6 | 25.22 | -1.94 |

### Spot baseline (from RESULTS.md — not re-simulated here)

- **vol5_lb48_lvn trail_12_6 multipair global1 $100** on 2026Q1 spot trades: fills=467, win%=92.7, net_usd(fee0)=**35.88**, avg_bps=21.4, maxDD=-1.57
- spot long-only; optimistic bar_low; no funding; includes HYPE
- **Futures long-only fee0+funding vs spot fee0:** $86.72 vs $35.88 (Δ $50.84).

## Fee / funding sensitivity (`both`)

| variant | fills | net_usd | funding | fees | avg_bps | maxDD |
|---------|------:|--------:|--------:|-----:|--------:|------:|
| fees_on_funding_on | 2017 | 106.27 | 0.01 | 53.67 | 14.6 | -1.97 |
| fees_on_funding_off | 2017 | 106.25 | 0.00 | 53.67 | 14.6 | -1.97 |
| fee0_funding_on | 2017 | 159.94 | 0.01 | 0.00 | 21.6 | -1.94 |
| fee0_funding_off | 2017 | 159.92 | 0.00 | 0.00 | 21.6 | -1.94 |
| maker_maker_funding_on | 2017 | 129.27 | 0.01 | 30.67 | 17.6 | -1.94 |

## Trail sensitivity (`both`, fees+funding)

| trail | fills | net_usd | avg_bps | sharpe | maxDD |
|-------|------:|--------:|--------:|-------:|------:|
| trail_8_4 | 2200 | 129.92 | 16.2 | 21.67 | -2.07 |
| trail_12_6 | 2017 | 106.27 | 14.6 | 17.03 | -1.97 |
| trail_16_8 | 1858 | 84.91 | 12.8 | 13.01 | -2.38 |
| trail_20_10 | 1712 | 67.49 | 11.2 | 10.13 | -3.03 |
| trail_12_4 | 2017 | 120.33 | 16.4 | 19.04 | -1.94 |
| trail_12_8 | 2015 | 92.19 | 12.7 | 14.99 | -2.09 |

## max_positions (`both`)

| cap | fills | net_usd | sharpe | maxDD |
|-----|------:|--------:|-------:|------:|
| max_pos_1 | 2017 | 106.27 | 17.03 | -1.97 |
| max_pos_2 | 2017 | 106.27 | 17.03 | -1.97 |

## Leverage stress (`both` mode, expanded)

| label | fills | net_usd | maxDD | liq_hits |
|-------|------:|--------:|------:|---------:|
| both_1x | 2017 | 106.27 | -1.97 | 0 |
| both_2x | 2017 | 106.27 | -1.97 | 0 |
| both_3x | 2017 | 106.27 | -1.97 | 0 |

## Per-symbol contribution

### Solo `both` (one symbol at a time)

| symbol | fills | net_usd | avg_bps | L/S | win% |
|--------|------:|--------:|--------:|----:|-----:|
| PF_SOLUSD | 384 | 21.55 | 16.2 | 187/197 | 91.7 |
| PF_ZECUSD | 348 | 20.29 | 15.3 | 190/158 | 90.8 |
| PF_ETHUSD | 424 | 19.34 | 13.1 | 177/247 | 90.8 |
| PF_TAOUSD | 259 | 18.96 | 19.0 | 133/126 | 91.5 |
| PF_XRPUSD | 301 | 17.04 | 16.2 | 150/151 | 92.7 |
| PF_SUIUSD | 219 | 11.47 | 14.0 | 99/120 | 89.5 |
| PF_DOGEUSD | 177 | 9.19 | 14.2 | 82/95 | 92.7 |
| PF_XBTUSD | 127 | 6.79 | 15.1 | 65/62 | 90.6 |
| PF_LINKUSD | 63 | 3.99 | 17.6 | 18/45 | 82.5 |
| PF_BCHUSD | 36 | 3.76 | 28.2 | 17/19 | 94.4 |
| PF_ADAUSD | 126 | 3.33 | 7.2 | 58/68 | 81.7 |
| PF_HYPEUSD | 85 | 3.00 | 9.4 | 48/37 | 87.1 |
| PF_UNIUSD | 23 | 2.62 | 36.6 | 4/19 | 95.7 |
| PF_AVAXUSD | 42 | 2.52 | 17.8 | 11/31 | 92.9 |
| PF_ONDOUSD | 13 | 1.23 | 30.0 | 9/4 | 92.3 |
| PF_NEARUSD | 26 | 0.92 | 10.0 | 12/14 | 92.3 |
| PF_ENAUSD | 2 | 0.30 | 37.2 | 1/1 | 50.0 |
| PF_PEPEUSD | 0 | 0.00 | 0.0 | 0/0 | 0.0 |

### Leave-one-out marginal (`both` multipair)

| dropped | net without | marginal Δnet |
|---------|------------:|--------------:|
| PF_ZECUSD | 89.91 | 16.36 |
| PF_TAOUSD | 91.93 | 14.34 |
| PF_SOLUSD | 93.86 | 12.40 |
| PF_ETHUSD | 96.01 | 10.26 |
| PF_XRPUSD | 96.75 | 9.52 |
| PF_SUIUSD | 99.10 | 7.17 |
| PF_HYPEUSD | 103.74 | 2.53 |
| PF_XBTUSD | 104.04 | 2.23 |
| PF_BCHUSD | 104.26 | 2.00 |
| PF_UNIUSD | 104.37 | 1.90 |
| PF_DOGEUSD | 104.63 | 1.64 |
| PF_AVAXUSD | 105.20 | 1.07 |
| PF_NEARUSD | 105.50 | 0.76 |
| PF_LINKUSD | 105.86 | 0.40 |
| PF_PEPEUSD | 106.27 | 0.00 |
| PF_ENAUSD | 106.35 | -0.08 |
| PF_ONDOUSD | 106.83 | -0.56 |
| PF_ADAUSD | 108.19 | -1.92 |

### Multipair book attribution (`both` expanded)

| symbol | fills | net_usd | avg_bps |
|--------|------:|--------:|--------:|
| PF_ZECUSD | 313 | 18.14 | 15.2 |
| PF_TAOUSD | 236 | 16.94 | 18.7 |
| PF_SOLUSD | 277 | 15.56 | 16.4 |
| PF_ETHUSD | 310 | 13.74 | 12.7 |
| PF_XRPUSD | 217 | 10.96 | 14.2 |
| PF_SUIUSD | 166 | 9.23 | 15.0 |
| PF_DOGEUSD | 117 | 5.56 | 13.3 |
| PF_XBTUSD | 74 | 3.94 | 15.2 |
| PF_HYPEUSD | 74 | 3.33 | 11.8 |
| PF_BCHUSD | 32 | 2.24 | 19.8 |
| PF_UNIUSD | 18 | 2.17 | 40.3 |
| PF_LINKUSD | 39 | 1.49 | 10.5 |
| PF_AVAXUSD | 22 | 1.16 | 17.6 |
| PF_NEARUSD | 25 | 0.86 | 9.8 |
| PF_ADAUSD | 87 | 0.72 | 2.0 |
| PF_ENAUSD | 2 | 0.30 | 37.2 |
| PF_PEPEUSD | 0 | 0.00 | 0.0 |
| PF_ONDOUSD | 8 | -0.06 | -0.5 |

## Walk-forward

Train `2026-01-01` → `2026-02-15`; test `2026-02-15` → `2026-04-01`.

| split | mode | fills | net_usd | avg_bps | maxDD |
|-------|------|------:|--------:|--------:|------:|
| train | long_only | 574 | 34.97 | 17.1 | -1.94 |
| train | short_only | 616 | 40.45 | 18.9 | -1.08 |
| train | both | 1152 | 71.29 | 17.6 | -1.94 |
| test | long_only | 460 | 23.74 | 13.4 | -1.22 |
| test | short_only | 427 | 13.46 | 8.2 | -1.77 |
| test | both | 860 | 34.60 | 10.4 | -1.97 |

## Verdict

- **Best expanded mode (fees+funding @1x):** `both` net=$106.27 (2017 fills, avg 14.6 bps).
- **Prior-6 `both`:** net=$57.09; **expanded Δ:** $49.18.
- **Live pairs (graduated 2026-08-08):** `DEFAULT_LIVE_PF` = prior-6 + **ZEC/TAO/SUI/HYPE** (10 names). Risk rails: equity **$100**, max notional **$40**, day-loss **$15**, max_positions **1**, mode **both**, trail **+8/−4** (cutover with spot expand; see [FUTURES_TRAIL_STRESS.md](FUTURES_TRAIL_STRESS.md)). Spot live also graduated (USDC add-ons XDG/BCH/AVAX only — no HYPE spot). Further paper candidates: BCH → UNI → DOGE → AVAX → NEAR. Avoid: ONDO/PEPE. ADA LOO-negative on expanded book — left on live pending dedicated check.
- **Trail stress (live 10-name):** clean + MC futures-like noise ranks **8/4 > 12/6** → live now on +8/−4 via shared `vol5_lb48_lvn_params`. Details: `FUTURES_TRAIL_STRESS.md` / `python -m stink_quoter.futures.trail_stress`.
- **Add candidates:** PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD, PF_BCHUSD, PF_UNIUSD, PF_DOGEUSD, PF_AVAXUSD, PF_NEARUSD
- **Avoid / hurt:** PF_ONDOUSD
- **Caveats:** optimistic touch fills; spot aggressor-flow/profile proxy; no L2/queue; single Q1 window (+ mid-Q1 walk-forward); PF_ trade ticks not historically deep — **do not build WS poller yet**.
- **Research next (not live):** if promoting names, dry-run only; keep ≤1–2x, post-only entries, same kill/day-loss rails.

## Reproduce

```bash
cd /home/dev/dev/lab/stink-quoter
/home/dev/.venvs/dev/bin/python -m stink_quoter.futures.experiments
# or:
/home/dev/.venvs/dev/bin/python -m stink_quoter.futures --download-only
```

## Code paths

| path | role |
|------|------|
| `stink_quoter/futures/markets.py` | PF_ discovery + liquidity filter |
| `stink_quoter/futures/data.py` | charts OHLC + funding cache |
| `stink_quoter/futures/fees.py` | maker/taker + funding + liq helper |
| `stink_quoter/futures/sim.py` | long/short/both backtest |
| `stink_quoter/futures/profile_short.py` | upside LVN offers |
| `stink_quoter/futures/experiments.py` | runner |
| `research/out/futures_experiments_out.json` | raw metrics |
| `research/FUTURES_RESULTS.md` | this report |

