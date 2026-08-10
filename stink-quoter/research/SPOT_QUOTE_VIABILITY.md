# Spot quote viability (ZUSD vs ZEUR vs USDC-only)

**Window:** 2026-01-01 → 2026-04-01  
**Strategy:** `vol5_lb48_lvn`, global max1, equity 100 (quote units)  
**Fees:** `fee_bps on entry notional + exit notional (2 ≈ 4bps RT)`  
**FX EUR→USD:** 1.1850 (`EURUSD`)  
**HYPE:** excluded  
**Verdict:** `add_zusd_pocket`  

ZUSD gap pocket (TAO/ZEC/SUI/…) earns enough @fee2 to justify a small ZUSD sleeve; ZEUR gap does not clear the same bar.

## Data discovery (2026Q1 local trades)

- Interest EUR pairs present: ADAEUR, AVAXEUR, BCHEUR, ENAEUR, ETHEUR, LINKEUR, NEAREUR, ONDOEUR, SOLEUR, SUIEUR, TAOEUR, UNIEUR, XBTEUR, XDGEUR, XRPEUR, ZECEUR
- Gap bases (no USDC live book): ZEC, TAO, SUI, UNI, NEAR, ENA, ONDO
- Research USD tape (*USD / ZUSD quote) is the historical proxy already used for USDC-oriented live research in SPOT_EXPAND_TRAIL.md.

## Key nets @ fee2 (USD FX-adjusted)

| book | trail_8_4 | trail_12_6 |
|------|----------:|-----------:|
| usd_prior6 | 23.15 | 17.44 |
| usd_expanded | 41.19 | 31.74 |
| usd_gap_pocket | 16.98 | 13.49 |
| eur_prior6 | 17.23 | 16.62 |
| eur_expanded | 17.70 | 16.57 |
| eur_gap_pocket | -0.12 | -0.71 |
| eur_majors | 17.23 | 16.62 |

## usd_prior6 (6 pairs, quote=USD)

Pairs: XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 430 | 94.9 | 29.55 | 29.55 | 19.1 | 8.54 | -1.98 |
| trail_12_6 | 412 | 91.3 | 23.59 | 23.59 | 16.0 | 6.43 | -2.04 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 430 | 94.7 | 23.15 | 23.15 | 15.0 | 6.75 | -1.98 |
| trail_12_6 | 412 | 91.0 | 17.44 | 17.44 | 12.0 | 4.82 | -2.55 |

### Attribution trail_8_4 fee2 (quote=USD)

| pair | fills | net_quote |
|------|------:|----------:|
| SOLUSD | 136 | 9.20 |
| ETHUSD | 130 | 5.85 |
| XRPUSD | 98 | 4.14 |
| XBTUSD | 46 | 3.63 |
| LINKUSD | 4 | 0.27 |
| ADAUSD | 16 | 0.05 |

## usd_expanded (16 pairs, quote=USD)

Pairs: XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD, ZECUSD, TAOUSD, SUIUSD, XDGUSD, BCHUSD, UNIUSD, AVAXUSD, NEARUSD, ENAUSD, ONDOUSD

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 718 | 93.5 | 52.04 | 52.04 | 19.8 | 11.71 | -1.98 |
| trail_12_6 | 680 | 89.0 | 42.01 | 42.01 | 17.0 | 8.80 | -1.98 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 718 | 93.3 | 41.19 | 41.19 | 15.8 | 9.34 | -1.98 |
| trail_12_6 | 680 | 88.7 | 31.74 | 31.74 | 13.0 | 6.73 | -2.07 |

### Attribution trail_8_4 fee2 (quote=USD)

| pair | fills | net_quote |
|------|------:|----------:|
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

## usd_gap_pocket (7 pairs, quote=USD)

Pairs: ZECUSD, TAOUSD, SUIUSD, UNIUSD, NEARUSD, ENAUSD, ONDOUSD

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 252 | 90.9 | 20.88 | 20.88 | 22.3 | 7.74 | -1.28 |
| trail_12_6 | 242 | 86.0 | 17.23 | 17.23 | 19.2 | 5.90 | -1.28 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 252 | 90.9 | 16.98 | 16.98 | 18.3 | 6.36 | -1.62 |
| trail_12_6 | 242 | 86.0 | 13.49 | 13.49 | 15.2 | 4.67 | -1.42 |

### Attribution trail_8_4 fee2 (quote=USD)

| pair | fills | net_quote |
|------|------:|----------:|
| TAOUSD | 93 | 6.27 |
| ZECUSD | 99 | 5.35 |
| SUIUSD | 53 | 3.71 |
| UNIUSD | 2 | 1.49 |
| ONDOUSD | 2 | 0.48 |
| ENAUSD | 2 | 0.33 |
| NEARUSD | 1 | -0.64 |

## eur_prior6 (6 pairs, quote=EUR)

Pairs: XBTEUR, ETHEUR, SOLEUR, XRPEUR, ADAEUR, LINKEUR

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 242 | 95.5 | 18.10 | 21.45 | 21.0 | 10.03 | -0.67 |
| trail_12_6 | 230 | 94.8 | 17.41 | 20.63 | 21.4 | 9.85 | -0.68 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 242 | 95.5 | 14.54 | 17.23 | 17.0 | 8.12 | -0.70 |
| trail_12_6 | 230 | 94.8 | 14.02 | 16.62 | 17.4 | 8.01 | -0.70 |

### Attribution trail_8_4 fee2 (quote=EUR)

| pair | fills | net_quote |
|------|------:|----------:|
| ETHEUR | 88 | 6.23 |
| XRPEUR | 44 | 3.21 |
| SOLEUR | 54 | 3.04 |
| XBTEUR | 47 | 2.38 |
| ADAEUR | 7 | -0.14 |
| LINKEUR | 2 | -0.18 |

## eur_expanded (16 pairs, quote=EUR)

Pairs: XBTEUR, ETHEUR, SOLEUR, XRPEUR, ADAEUR, LINKEUR, ZECEUR, TAOEUR, SUIEUR, XDGEUR, BCHEUR, UNIEUR, AVAXEUR, NEAREUR, ENAEUR, ONDOEUR

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 259 | 94.6 | 18.77 | 22.24 | 20.4 | 8.96 | -1.02 |
| trail_12_6 | 247 | 93.5 | 17.63 | 20.89 | 20.3 | 8.33 | -1.09 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 259 | 94.6 | 14.94 | 17.70 | 16.4 | 7.21 | -1.02 |
| trail_12_6 | 247 | 93.5 | 13.98 | 16.57 | 16.3 | 6.69 | -1.14 |

### Attribution trail_8_4 fee2 (quote=EUR)

| pair | fills | net_quote |
|------|------:|----------:|
| ETHEUR | 88 | 6.23 |
| XRPEUR | 43 | 3.14 |
| SOLEUR | 51 | 2.91 |
| XBTEUR | 47 | 2.38 |
| ZECEUR | 6 | 0.76 |
| ADAEUR | 6 | 0.44 |
| XDGEUR | 8 | 0.33 |
| BCHEUR | 0 | 0.00 |
| UNIEUR | 0 | 0.00 |
| AVAXEUR | 0 | 0.00 |
| NEAREUR | 0 | 0.00 |
| ENAEUR | 0 | 0.00 |
| ONDOEUR | 0 | 0.00 |
| LINKEUR | 2 | -0.18 |
| TAOEUR | 6 | -0.30 |
| SUIEUR | 2 | -0.78 |

## eur_gap_pocket (7 pairs, quote=EUR)

Pairs: ZECEUR, TAOEUR, SUIEUR, UNIEUR, NEAREUR, ENAEUR, ONDOEUR

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 15 | 80.0 | 0.13 | 0.15 | 3.6 | 0.18 | -1.42 |
| trail_12_6 | 15 | 73.3 | -0.37 | -0.43 | -4.6 | -0.21 | -1.66 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 15 | 80.0 | -0.10 | -0.12 | -0.4 | -0.02 | -1.48 |
| trail_12_6 | 15 | 73.3 | -0.60 | -0.71 | -8.6 | -0.40 | -1.77 |

### Attribution trail_8_4 fee2 (quote=EUR)

| pair | fills | net_quote |
|------|------:|----------:|
| ZECEUR | 6 | 0.76 |
| UNIEUR | 0 | 0.00 |
| NEAREUR | 0 | 0.00 |
| ENAEUR | 0 | 0.00 |
| ONDOEUR | 0 | 0.00 |
| TAOEUR | 6 | -0.30 |
| SUIEUR | 3 | -0.56 |

## eur_majors (6 pairs, quote=EUR)

Pairs: XBTEUR, ETHEUR, SOLEUR, XRPEUR, ADAEUR, LINKEUR

### fee0

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 242 | 95.5 | 18.10 | 21.45 | 21.0 | 10.03 | -0.67 |
| trail_12_6 | 230 | 94.8 | 17.41 | 20.63 | 21.4 | 9.85 | -0.68 |

### fee2

| trail | fills | win% | net_quote | net_usd_fx | avg_bps | sharpe | maxDD_q |
|-------|------:|-----:|----------:|-----------:|--------:|-------:|--------:|
| trail_8_4 | 242 | 95.5 | 14.54 | 17.23 | 17.0 | 8.12 | -0.70 |
| trail_12_6 | 230 | 94.8 | 14.02 | 16.62 | 17.4 | 8.01 | -0.70 |

### Attribution trail_8_4 fee2 (quote=EUR)

| pair | fills | net_quote |
|------|------:|----------:|
| ETHEUR | 88 | 6.23 |
| XRPEUR | 44 | 3.21 |
| SOLEUR | 54 | 3.04 |
| XBTEUR | 47 | 2.38 |
| ADAEUR | 7 | -0.14 |
| LINKEUR | 2 | -0.18 |

## vs SPOT_EXPAND_TRAIL (USDC-oriented research)

- Prior study (`SPOT_EXPAND_TRAIL.md`) expanded@fee2 **trail_8_4** ≈ **+$41.19** on the same *USD tape / $100 / max1 / no-HYPE* setup.
- This run usd_expanded@fee2 trail_8_4 ≈ **+$41.19** (exact match to that baseline).
- Honest caveat: USD historical tape proxies USDC live execution; live USDC books can differ in microstructure/fees vs ZUSD.

## Practical viability

- **Verdict:** `add_zusd_pocket` — keep USDC spot for names that already have USDC books; optionally fund a **small ZUSD sleeve** only for gap names (TAO/ZEC/SUI lead). **Do not** open a ZEUR pocket for those names.
- Gap pocket @fee2 trail_8_4 (USD FX): ZUSD=16.98, ZEUR=-0.12 (threshold ≥ $5).
- EUR expanded has full pair coverage in the zip, but fill count is thin (~259 vs ~718 USD) and add-ons barely trade; EUR majors alone do not unlock the USDC-missing names.
- Gap names (no USDC on Kraken live): ZEC, TAO, SUI, UNI, NEAR, ENA, ONDO.
- Alternative: keep USDC-only spot and cover TAO/ZEC/SUI via **PF_ futures** instead of converting USDC→ZUSD.
- **No live changes / no fund conversion** from this research artifact.
