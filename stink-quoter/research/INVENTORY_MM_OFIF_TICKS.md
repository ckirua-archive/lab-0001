# Inventory MM — tick-bar OFIF + volume profile

Generated: `2026-08-19T18:16:09.270867+00:00` · elapsed 567.2s

## MVP symbols

`PF_XBTUSD`, `PF_ETHUSD`, `PF_HYPEUSD`

## Holdout

- `2026-02-15` → `2026-04-01`
- Fill profiles: calibrated, live_like

## Pipeline

1. Binance UM ``aggTrades`` → **N-tick bars** (cached per symbol×N)
2. Bucket tick bars → **1m / 15m / 60m** trade OHLC+flow
3. **OFIF** 3-bar FVG magnets on each MTF bar (`tv_ofif_mtf.compute_ofif_arrays` port)
4. **VP** session POC/VAH/VAL + macro VA + LVN nodes on tick-bar clock
5. Causal **asof** map to Kraken PF_ 1m decision bars

## Feature definitions

| Feature | Definition |
|---------|------------|
| `tick_bars` | N aggTrades → OHLCV + buy/sell delta (numba pack, incomplete tail dropped) |
| `mtf_trade_bars` | Bucket completed tick bars into 1m / 15m / 60m trade OHLC+flow |
| `ofif_zones` | 3-bar OHLC FVG port (tv_research _ofif.pyx) on MTF trade bars; nearest active top/bottom + touch flags |
| `session_poc_vah_val` | Prior completed UTC session VA from tick-bar typical×volume histogram |
| `macro_poc_vah_val` | Rolling 24h tick-bar VA refreshed hourly (causal) |
| `lvn_below_above` | Rolling 4h thin-node search refreshed every 30m on tick-bar clock |
| `hvn_below_above` | Rolling 24h histogram local maxima refreshed hourly (nearest HVN below/above close) |
| `vp_asof` | All tick features mapped to PF 1m via end_ts <= decision_ts (no lookahead) |
| `ofif_touch` | MTF OFIF zone fill on 1m/15m/60m trade bars → require touch on quote side |
| `lvn_proximity` | Long when dist(close, lvn_below) <= near_bps; short when dist(close, lvn_above) <= near_bps |
| `poc_distance` | Long when below session POC and outside VA (va_pos=-1) within poc_near_bps of VAL/POC band; mirror for shorts above VAH |
| `hvn_support` | Flow + within near_bps of rolling HVN below POC (long) or above POC (short) |
| `combo` | Flow thresh + OFIF touch + LVN proximity + POC distance (AND on quote side) |

## Signal variants

| Variant | Quote logic |
|---------|-------------|
| `baseline_flow` | Production `flow_ema` only (no tick OFIF/VP gates) |
| `ofif_touch` | Flow + require MTF OFIF **touch** on quote side (1m/15m/60m) |
| `lvn_proximity` | Flow + within 25 bps of mapped LVN below (long) / above (short) |
| `poc_distance` | Flow + outside session VA toward POC/VAL (long) or POC/VAH (short) |
| `hvn_support` | Flow + within 25 bps of rolling HVN below POC (long) / above POC (short) |
| `combo` | Flow + OFIF touch + LVN proximity + POC distance (all AND) |

## Tick-size comparison (portfolio live_like net USD)

Portfolio = sum of MVP trio holdout. **Best variant** = highest net among configs with activity on all pairs (each pair fills ≥ 25% of n=300 baseline).

| tick_n | baseline_flow | ofif_touch | lvn_proximity | poc_distance | hvn_support | combo | best (active) |
|-------:|--------------:|-----------:|--------------:|-------------:|------------:|------:|:--------------|
| 100 | -22.82 | -21.77 | -8.58 | -22.68 | -22.99 | -7.98 | `ofif_touch` |
| 300 | -23.14 | -21.94 | -14.73 | -22.69 | -23.10 | -7.78 | `lvn_proximity` |
| 1000 | -22.96 | -17.93 | -14.64 | -22.52 | -23.04 | -7.91 | `lvn_proximity` |
| 3000 | -22.70 | -22.50 | -14.68 | -22.76 | -22.48 | -7.82 | `lvn_proximity` |
| 9000 | -22.89 | -21.55 | -18.55 | -22.22 | -23.24 | -7.72 | `lvn_proximity` |

## Best tick_n per pair (live_like holdout)

| Pair | tick_n | variant | net USD | max DD | fills |
|------|-------:|---------|--------:|-------:|------:|
| `PF_ETHUSD` | 9000 | `ofif_touch` | -4.51 | 4.54 | 6088 |
| `PF_HYPEUSD` | 300 | `lvn_proximity` | -6.09 | 6.16 | 2564 |
| `PF_XBTUSD` | 100 | `ofif_touch` | -2.58 | 2.64 | 4747 |

## Top configs (portfolio live_like)

- **Best overall (active):** `n1000/lvn_proximity` net **-14.64** USD
- Baseline (n=300, baseline_flow): **-23.14** USD
- Δ vs baseline: **+8.50** USD
- Rankings require each pair fills >= 25% of n=300 baseline_flow (excludes combo configs that zero-trade HYPE)

| Rank | tick_n / variant | live_like net | active |
|-----:|------------------|-------------:|:------:|
| 1 | `n1000/lvn_proximity` | -14.64 | Y |
| 2 | `n3000/lvn_proximity` | -14.68 | Y |
| 3 | `n300/lvn_proximity` | -14.73 | Y |
| 4 | `n1000/ofif_touch` | -17.93 | Y |
| 5 | `n9000/lvn_proximity` | -18.55 | Y |
| 6 | `n9000/ofif_touch` | -21.55 | Y |
| 7 | `n100/ofif_touch` | -21.77 | Y |
| 8 | `n300/ofif_touch` | -21.94 | Y |
| 9 | `n9000/poc_distance` | -22.22 | Y |
| 10 | `n3000/hvn_support` | -22.48 | Y |
| 11 | `n3000/ofif_touch` | -22.50 | Y |
| 12 | `n1000/poc_distance` | -22.52 | Y |
| 13 | `n100/poc_distance` | -22.68 | Y |
| 14 | `n300/poc_distance` | -22.69 | Y |
| 15 | `n3000/baseline_flow` | -22.70 | Y |

## What existed vs new

| Component | Status |
|-----------|--------|
| `tv_ofif_mtf.py` | Existing — OFIF on 300-tick trade bars + fill_p gates for stink sim |
| `futures_tickbar_profile.py` | Existing — tick-bar LVN/VA only (no OFIF combo) |
| `inventory_mm/signals.py` | Existing — 1m candle OFIF + stub VP fields |
| **`inventory_mm_ofif_ticks.py`** | **New** — unified tick OFIF+VP → inventory MM targets |
| **`inventory_mm_ofif_tick_sweep.py`** | **New** — multi tick_n sweep + comparison table |

## Run

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/inventory_mm_ofif_tick_sweep.py --quick
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/inventory_mm_ofif_tick_sweep.py
```

**NO LIVE PROMOTE** — research-only; live MM runner unchanged.

