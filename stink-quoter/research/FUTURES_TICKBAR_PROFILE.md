# Futures tick-bar Binance Vision profile

**Generated:** 2026-08-10T16:56:33.417564+00:00
**Elapsed:** 508.5s

## Why not 1m timed-bar LVN

The prior [`FUTURES_MARKET_PROFILE.md`](FUTURES_MARKET_PROFILE.md) probe used **PF_ 1m OHLC volume histograms** as a market-profile / footprint stand-in. That is the wrong proxy for salad/footprint charts: timed bars smear trade intensity and invent LVNs from OHLC sampling. **This study is the correct path:** Binance Vision USD-M `aggTrades` → N-tick bars (default 300) → volume profile / LVN / VA / session VWAP / delta, causally asof-mapped onto the Kraken PF_ decision clock.

## Data

- **Source:** Binance Vision USD-M daily aggTrades
- **Bucket:** `mercat-binance-vision`
- **Local cache:** `/home/dev/.cache/stink-quoter/binance_vision/um/aggTrades`
- **Prefix:** `data/futures/um/daily/aggTrades/{SYMBOL}/`
- **Schema:** `agg_trade_id, price, qty|quantity, first_trade_id, last_trade_id, timestamp_ms|transact_time, is_buyer_maker`
- **Aggressor:** is_buyer_maker=false → buy (taker buy); true → sell (taker sell)
- **Tape window:** 2025-12-25 → 2026-04-01
- **Train / holdout:** 2026-01-01→2026-02-15 / 2026-02-15→2026-04-01
- **Tick size:** 300 aggTrades/bar (sensitivity 100/500)
- **Cross-venue:** Binance USD-M tape levels are a proxy for Kraken PF_ execution; basis and lead-lag are unhedged research risk
- **Causality:** Features from completed tick bars only; asof-joined to PF 1m bars with end_ts(tick_bar) <= decision_ts. Incomplete trailing aggTrade groups dropped.

| PF_ | Binance UM | days present |
|-----|------------|-------------:|
| `PF_XBTUSD` | `BTCUSDT` | 97/97 |
| `PF_ETHUSD` | `ETHUSDT` | 97/97 |
| `PF_SOLUSD` | `SOLUSDT` | 97/97 |
| `PF_XRPUSD` | `XRPUSDT` | 97/97 |
| `PF_ADAUSD` | `ADAUSDT` | 97/97 |
| `PF_LINKUSD` | `LINKUSDT` | 97/97 |
| `PF_ZECUSD` | `ZECUSDT` | 97/97 |
| `PF_TAOUSD` | `TAOUSDT` | 97/97 |
| `PF_SUIUSD` | `SUIUSDT` | 97/97 |
| `PF_HYPEUSD` | `HYPEUSDT` | 97/97 |

## Feature diagnostics

- Probe: `PF_XBTUSD` ← `BTCUSDT` @ 300-tick
- Tick bars: 671,038; PF bars mapped: 129,600
- VA defined: 100.00%
- Macro VA defined: 100.00%
- Outside session VA: 58.15% (below VAL 29.34% / above VAH 28.81%)
- Mean |z| VWAP: 0.90
- LVN-below defined: 95.46%
- Mean tick-bar delta: -0.0459

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Verdict

**NO LIVE PROMOTE — tick-bar Binance profile does not clear dual holdout gate**

Best `place_lvn_outside_va_entry_pack` knobs={"mp_gate": "off", "placement": "lvn_outside_va", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "substrate": "entry_pack", "tick_n": 300}. Holdout calibrated 25.41 / -1.82 (Δnet -7.68, ΔDD +0.07, gate=N); live_like -1.93 / -4.82 (Δnet +8.89, ΔDD +6.98, gate=Y). dual_pass=False; ll_positive=False. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. NO LIVE PROMOTE — tick-bar Binance profile does not clear dual holdout gate Discovery ll≥0: `refine_place_lvn_outside_va_outside_va` cal 7.23/-0.85 ll 0.07/-2.06.

### Best candidate

- **label:** `place_lvn_outside_va_entry_pack`
- **family / pass:** soft_refine / 3
- **knobs:** `{"mp_gate": "off", "placement": "lvn_outside_va", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "substrate": "entry_pack", "tick_n": 300}`
- **dual_pass:** False

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 25.41 / -1.82 | -7.68 | +0.07 | N |
| live_like | -1.93 / -4.82 | +8.89 | +6.98 | Y |

## Arm gates (live LVN placement + tick-bar MP)

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `gate_outside_va` | 30.11 / -1.09 | 11.45 / -1.83 | -8.17 / -8.98 | N | Y | N |
| `gate_outside_macro` | 27.27 / -1.08 | 8.00 / -2.11 | -6.75 / -7.05 | N | Y | N |
| `gate_outside_either` | 31.33 / -1.09 | 12.24 / -1.83 | -9.51 / -10.31 | N | Y | N |
| `gate_outside_both` | 25.97 / -1.10 | 7.12 / -2.12 | -5.42 / -5.67 | N | Y | N |
| `gate_vwap_z1` | 28.60 / -1.09 | 6.23 / -2.19 | -7.44 / -8.25 | N | Y | N |
| `gate_vwap_z1_5` | 15.05 / -1.09 | 3.30 / -1.33 | -4.89 / -5.27 | N | Y | N |
| `gate_abs_z1_5` | 22.20 / -1.10 | 8.09 / -1.31 | -8.00 / -8.48 | N | Y | N |
| `gate_skip_in_va` | 66.17 / -2.00 | 25.84 / -1.17 | -12.40 / -13.25 | N | N | N |
| `gate_lvn_aligned` | 60.24 / -2.33 | 22.71 / -1.88 | -6.90 / -7.82 | N | Y | N |

## Placement packs (VAL/VAH/LVN/POC from tick bars)

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `place_val_offset` | 16.07 / -1.71 | 15.82 / -1.37 | -7.90 / -10.14 | N | Y | N |
| `place_macro_val_offset` | 18.52 / -2.00 | 12.20 / -1.17 | -4.32 / -5.43 | N | Y | N |
| `place_lvn_outside_va` | 19.18 / -1.21 | 18.48 / -1.82 | -3.29 / -4.99 | N | Y | N |
| `place_lvn_outside_macro` | 15.77 / -1.21 | 17.76 / -1.45 | -1.94 / -4.76 | N | Y | N |
| `place_poc_depth` | 17.06 / -0.66 | 14.14 / -2.26 | -2.43 / -5.78 | N | Y | N |

## Refine

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `refine_gate_outside_both_entry_pack` | 39.84 / -1.08 | 10.78 / -2.28 | -1.52 / -2.95 | N | Y | N |
| `refine_gate_outside_macro_entry_pack` | 39.75 / -1.08 | 11.53 / -2.29 | -1.38 / -3.10 | N | Y | N |
| `refine_gate_outside_va_entry_pack` | 44.28 / -1.08 | 16.58 / -1.83 | -4.01 / -5.11 | N | Y | N |
| `refine_place_lvn_outside_va_outside_va` | 18.88 / -1.22 | 7.23 / -0.85 | 0.07 / -2.06 | N | Y | N |
| `refine_place_lvn_outside_va_entry_pack_outside_va` | 26.13 / -1.23 | 8.71 / -0.85 | -3.21 / -4.64 | N | Y | N |
| `refine_place_poc_depth_outside_va` | 1.25 / -0.63 | 4.60 / -1.61 | -0.27 / -2.49 | N | Y | N |
| `refine_place_poc_depth_entry_pack_outside_va` | 2.38 / -0.10 | 4.50 / -1.61 | -1.74 / -3.74 | N | Y | N |
| `refine_gate_outside_both__place_lvn_outside_va` | 13.65 / -1.23 | 1.85 / -0.33 | 1.15 / -0.65 | N | Y | N |

## Soft / discovery

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `soft_half_outside_va` | 50.96 / -1.16 | 22.25 / -1.15 | -8.03 / -8.59 | N | Y | N |
| `soft_half_outside_macro` | 49.79 / -1.18 | 20.57 / -1.22 | -6.46 / -6.99 | N | Y | N |
| `soft_half_outside_both` | 49.07 / -1.18 | 20.18 / -1.22 | -6.61 / -7.14 | N | Y | N |
| `soft_half_outside_macro_entry_pack` | 61.90 / -1.09 | 25.90 / -0.83 | -4.08 / -5.58 | N | Y | N |
| `place_lvn_outside_va_entry_pack` | 26.89 / -1.21 | 25.41 / -1.82 | -1.93 / -4.82 | N | Y | N |
| `place_lvn_outside_va_soft_outside_va` | 18.94 / -1.21 | 12.64 / -0.91 | -1.68 / -3.26 | N | Y | N |

## Tick-size sensitivity

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `sens_n100_gate_outside_both` | 25.71 / -1.08 | 7.29 / -1.94 | -4.06 / -4.92 | N | Y | N |
| `sens_n500_gate_outside_both` | 25.78 / -1.10 | 7.07 / -2.12 | -4.56 / -4.99 | N | Y | N |

## Speed

- Numba JIT: True
- Note: Hot loops: numba tick-bar pack + hist VA/LVN; parquet→numpy load outside jit
- `PF_XBTUSD` profile map: 6.5s
- `PF_ETHUSD` profile map: 6.3s
- `PF_SOLUSD` profile map: 1.4s
- `PF_XRPUSD` profile map: 1.2s
- `PF_ADAUSD` profile map: 0.7s
- `PF_LINKUSD` profile map: 0.5s
- `PF_ZECUSD` profile map: 2.0s
- `PF_TAOUSD` profile map: 1.3s
- `PF_SUIUSD` profile map: 0.7s
- `PF_HYPEUSD` profile map: 1.6s

## Artifacts

- JSON: [`out/futures_tickbar_profile.json`](out/futures_tickbar_profile.json)
- Equity: [`out/futures_tickbar_profile_equity.npz`](out/futures_tickbar_profile_equity.npz)
- Notebook: [`notebooks/futures_tickbar_profile.ipynb`](notebooks/futures_tickbar_profile.ipynb)
- Code: `stink_quoter/data/binance_vision.py`, `stink_quoter/strategy/tickbar_profile.py`, `research/futures_tickbar_profile.py`

## Live deploy

**Unchanged.** Research-only; `promote_live=false`.
