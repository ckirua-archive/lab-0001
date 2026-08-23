# Futures market profile / footprint proxies

> **SUPERSEDED for footprint/LVN research.** Do **not** use this 1m timed-bar LVN
> path as the market-profile / salad proxy. The correct path is Binance Vision
> USD-M `aggTrades` → N-tick bars (default 300) → volume profile / LVN / VA:
> see [`FUTURES_TICKBAR_PROFILE.md`](FUTURES_TICKBAR_PROFILE.md) and
> `research/futures_tickbar_profile.py`. This document remains only as an
> archived ablation of the wrong proxy.

**Generated:** 2026-08-10T16:39:02.874371+00:00
**Elapsed:** 331.3s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Trail:** +8/−4 (fixed)
- **Exit:** `exit_horizon_m=30` (current live baseline)
- **Capital:** equity $100, max_positions=1
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Live deploy:** unchanged

## What is computable vs chart fantasy

User charts show BitMEX **market profile** (session VAH/VAL/EQ, macro mVAH/mEQ/mVAL, session VWAP) and Bybit **footprint + salad profile on 300-tick bars** (hPOC/HVN, VWAP ±σ, bid/ask delta coloring).

| Signal | On Kraken PF_ research data? | Proxy used |
|--------|------------------------------|------------|
| Session VWAP ±σ | Yes (1m OHLC × volume) | Developing session VWAP + vol-weighted σ |
| Session VAH / VAL / POC | Yes (bar-volume histogram) | Prior *completed* session VA (causal) |
| Macro mVAH / mVAL / mEQ | Approx | Rolling 24h (1440×1m) VA, refresh 60m |
| LVN / HVN for camp depth | Approx | Rolling 4h 1m profile LVNs (not tick bars) |
| 300-tick footprint / salad delta | **No** | PF_ trade history API ≈100 fills; no tick warehouse |
| Bid/ask volume inside bar | **No** (OHLC only) | Spot aggressor overlay is flow proxy, not footprint |

Artifact note: `true_300tick_footprint=False`, `salad_delta=False`.

## Feature diagnostics

- Symbol probe: `PF_XBTUSD` (129600 bars)
- VA defined frac: 99.63%
- Macro VA defined frac: 98.89%
- Outside session VA: 60.44% (below VAL 31.62% / above VAH 28.81%)
- Mean |z| vs session VWAP: 1.04
- LVN-below defined: 94.03%

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Verdict

**NO LIVE PROMOTE — MP/footprint proxies do not clear dual holdout gate; live unchanged**

Best `soft_half_outside_macro_entry_pack` knobs={"mp_gate": "outside_macro", "placement": "lvn", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "soft_half": true, "substrate": "entry_pack"}. Holdout calibrated 26.41 / -0.83 (Δnet -6.69, ΔDD +1.07, gate=N); live_like -3.02 / -4.58 (Δnet +7.80, ΔDD +7.21, gate=Y). dual_pass=False; ll_positive=False. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. NO LIVE PROMOTE — MP/footprint proxies do not clear dual holdout gate; live unchanged Discovery ll≥0 with best cal: `place_lvn_outside_va` cal 14.23/-0.53 ll 1.22/-2.58 (still fails calibrated vs baseline).

### Best candidate

- **label:** `soft_half_outside_macro_entry_pack`
- **family / pass:** soft_refine / 3
- **knobs:** `{"mp_gate": "outside_macro", "placement": "lvn", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "soft_half": true, "substrate": "entry_pack"}`
- **dual_pass:** False

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 26.41 / -0.83 | -6.69 | +1.07 | N |
| live_like | -3.02 / -4.58 | +7.80 | +7.21 | Y |

## Arm gates (live LVN placement)

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `gate_outside_va` | 30.23 / -1.08 | 11.33 / -1.83 | -6.81 / -7.45 | N | Y | N |
| `gate_outside_macro` | 26.59 / -1.08 | 9.17 / -2.11 | -4.56 / -5.46 | N | Y | N |
| `gate_outside_either` | 31.30 / -1.10 | 12.97 / -1.83 | -7.59 / -8.23 | N | Y | N |
| `gate_outside_both` | 25.50 / -1.10 | 7.17 / -2.10 | -4.27 / -4.89 | N | Y | N |
| `gate_vwap_z1` | 23.28 / -1.09 | 6.37 / -2.34 | -10.07 / -10.84 | N | Y | N |
| `gate_vwap_z1_5` | 9.94 / -1.06 | 4.62 / -1.61 | -6.09 / -6.70 | N | Y | N |
| `gate_vwap_z2` | 2.47 / -1.64 | 1.07 / -1.37 | -6.30 / -6.54 | N | Y | N |
| `gate_abs_z1_5` | 20.39 / -1.06 | 9.25 / -1.50 | -8.07 / -8.97 | N | Y | N |
| `gate_skip_in_va` | 68.05 / -2.02 | 25.42 / -1.32 | -8.75 / -9.56 | N | Y | N |
| `gate_lvn_aligned` | 54.63 / -1.10 | 22.45 / -1.40 | -7.88 / -9.03 | N | Y | N |

## Placement packs (VAL/VAH/LVN/POC)

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `place_val_offset` | 14.94 / -1.22 | 13.40 / -1.47 | -8.21 / -9.46 | N | Y | N |
| `place_macro_val_offset` | 16.17 / -3.40 | 13.95 / -1.53 | -9.68 / -10.58 | N | Y | N |
| `place_lvn_outside_va` | 10.90 / -2.49 | 14.23 / -0.53 | 1.22 / -2.58 | N | Y | N |
| `place_lvn_outside_macro` | 7.82 / -1.49 | 10.12 / -1.47 | -1.32 / -3.13 | N | Y | N |
| `place_poc_depth` | 16.62 / -0.63 | 12.98 / -1.10 | 0.88 / -4.71 | N | Y | N |

## Pass-2 refinements

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `refine_gate_outside_both_entry_pack` | 38.89 / -1.08 | 10.32 / -2.29 | 0.44 / -2.77 | N | Y | N |
| `refine_gate_outside_va_entry_pack` | 44.24 / -1.08 | 16.29 / -1.83 | -0.52 / -3.06 | N | Y | N |
| `refine_gate_outside_macro_entry_pack` | 39.17 / -1.08 | 12.76 / -2.28 | 1.18 / -2.90 | N | Y | N |
| `refine_place_lvn_outside_macro_outside_va` | 6.84 / -1.32 | 4.54 / -0.54 | 1.73 / -1.03 | N | Y | N |
| `refine_place_lvn_outside_macro_entry_pack_outside_va` | 8.24 / -2.17 | 5.80 / -0.11 | 1.43 / -1.06 | N | Y | N |
| `refine_place_lvn_outside_va_outside_va` | 10.38 / -2.48 | 5.80 / -0.53 | 2.40 / -1.03 | N | Y | N |
| `refine_place_lvn_outside_va_entry_pack_outside_va` | 11.76 / -2.18 | 7.07 / -0.52 | 0.48 / -2.05 | N | Y | N |
| `refine_gate_outside_both__place_lvn_outside_macro` | 6.90 / -1.30 | 2.07 / -0.54 | 1.39 / -0.71 | N | Y | N |

## Pass-3 soft half / discovery rescue

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `soft_half_outside_va` | 51.05 / -1.16 | 21.88 / -1.22 | -7.37 / -7.98 | N | Y | N |
| `soft_half_outside_macro` | 49.39 / -1.16 | 21.21 / -1.16 | -5.98 / -6.55 | N | Y | N |
| `soft_half_outside_both` | 48.89 / -1.16 | 19.98 / -1.22 | -6.29 / -6.83 | N | Y | N |
| `soft_half_outside_macro_entry_pack` | 61.61 / -1.09 | 26.41 / -0.83 | -3.02 / -4.58 | N | Y | N |
| `place_lvn_outside_va_entry_pack` | 12.51 / -2.18 | 15.29 / -0.52 | -2.35 / -3.55 | N | Y | N |
| `place_lvn_outside_va_soft_outside_va` | 10.69 / -2.49 | 9.96 / -0.53 | 1.81 / -1.29 | N | Y | N |
| `place_poc_depth_entry_pack` | 21.83 / -0.99 | 14.12 / -0.81 | -1.13 / -4.18 | N | Y | N |

## Discovery: live_like ≥ 0 (best calibrated among them)

- **label:** `place_lvn_outside_va` knobs=`{"mp_gate": "off", "placement": "lvn_outside_va"}`
- Holdout calibrated 14.23 / -0.53; live_like 1.22 / -2.58.
- Still **not** dual-pass vs baseline (calibrated net far below live twin).

## How to use (if ever)

1. Prefer **session/macro outside-value arm filters** over inventing tick footprint.
2. Placement relative to VAL/VAH is a depth alternative to fixed % LVN camps — score under live_like before trusting calibrated-only lifts.
3. Do **not** change live systemd until dual-clear with live_like green-ish and calibrated healthy + paper soak.

## Artifacts

- JSON: [`out/futures_market_profile.json`](out/futures_market_profile.json)
- Equity: [`out/futures_market_profile_equity.npz`](out/futures_market_profile_equity.npz)
- Notebook: [`notebooks/futures_market_profile.ipynb`](notebooks/futures_market_profile.ipynb)
- Code: `stink_quoter/strategy/market_profile.py`, `research/futures_market_profile.py`

