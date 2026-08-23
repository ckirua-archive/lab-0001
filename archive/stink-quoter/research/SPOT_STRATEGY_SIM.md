# Spot strategy simulation campaign

**Generated:** 2026-08-14T09:17:59.114224+00:00  
**Data window:** 2026-01-01 → 2026-04-01 (train 2026-01-01→2026-03-01, holdout 2026-03-01→2026-04-01)  
**Recommendation:** `keep_current` → **current_live** (confidence=medium-low)  
**Live change:** none (research-only)  

## Verdict

No challenger dual-beats current on holdout optimistic + live_like. Keep deployed spot knobs. Data limited to local ['2026Q1_Kraken_Trading_History_Q1_2026.zip'] (missing ['2026Q2', '2026Q3', '2026Q4']).

## Current spot live knobs

- Profile: `vol5_lb48_lvn`
- Execution pairs: XBTUSDC, ETHUSDC, SOLUSDC, XRPUSDC, ADAUSDC, LINKUSDC, XDGUSDC, BCHUSDC, AVAXUSDC
- Research proxies: XBTUSD, ETHUSD, SOLUSD, XRPUSD, ADAUSD, LINKUSD, XDGUSD, BCHUSD, AVAXUSD
- Bankroll / risk: equity=$100, risk_bps=100, max_notional=40.0, max_pos=1, max_daily_loss=$15
- Depth band: min=0.01, max=0.03
- Flow: sell_flow_arm=True, share≥0.6, ratio≥2.0, min_dd_to_arm=0.008
- Exit: trail +8/−4, timeout=15m
- Fees: Live params keep fee_bps=0 (exchange bills real maker/taker). Research scores with fee_bps=2 (≈4 bps RT) and fee stress +25% (=2.5).

## Data inventory

- Usable window: **2026-01-01 → 2026-04-01** (local `['2026Q1_Kraken_Trading_History_Q1_2026.zip']`)
- Missing: `['2026Q2', '2026Q3', '2026Q4']` — **Q2/Q3 2026 not available** locally or on S3 quarterly
- S3 OHLCVT complete ends: 2025-12-31 (no 2026 candles in complete parquet)
- Fill assumptions: Spot sim has no L2 queue model. Optimistic=bar_low touch; live_like proxy=sell_aggression (low≤limit and sell_vol>buy_vol). Futures-style delayed live_like fill profile is not available on spot.

## Holdout leaderboard

| variant | opt net/DD/fills | live_like net/DD/fills | fee_stress net | dual-beat |
|---|---:|---:|---:|:---:|
| `ev_skip_on_entry_pack` | 4.87 / -0.17 / 60 / fees=0.89 | 2.40 / -0.19 / 34 / fees=0.50 | 2.28 |  |
| `current_live` | 5.64 / -0.48 / 107 / fees=1.64 | 2.17 / -0.59 / 63 / fees=0.96 | 1.93 |  |
| `entry_pack` | 5.31 / -0.51 / 81 / fees=1.22 | 2.15 / -0.62 / 47 / fees=0.70 | 1.97 |  |
| `ev_skip_on_current_live` | 5.85 / -0.48 / 98 / fees=1.49 | 1.89 / -0.59 / 56 / fees=0.85 | 1.68 |  |
| `fee_hurdle_on_current_live` | 4.34 / -0.08 / 59 / fees=0.68 | 2.00 / -0.08 / 32 / fees=0.36 | 1.91 |  |
| `timeout_30` | 4.96 / -0.85 / 106 / fees=1.62 | 1.98 / -0.66 / 62 / fees=0.95 | 1.75 |  |
| `fee_hurdle_on_entry_pack` | 4.36 / 0.00 / 46 / fees=0.52 | 1.83 / 0.00 / 22 / fees=0.24 | 1.77 |  |
| `entry_pack_timeout_30` | 4.88 / -0.48 / 81 / fees=1.22 | 1.68 / -0.48 / 47 / fees=0.70 | 1.51 |  |

## Full-window snapshot (optimistic fee2)

| variant | net | DD | fills | fees | fee/gross |
|---|---:|---:|---:|---:|---:|
| `current_live` | 27.25 | -1.98 | 501 | 7.47 | 21.5% |
| `entry_pack` | 38.42 | -1.73 | 511 | 7.41 | 16.2% |
| `timeout_30` | 25.09 | -2.68 | 488 | 7.29 | 22.5% |
| `entry_pack_timeout_30` | 35.79 | -2.78 | 501 | 7.28 | 16.9% |
| `fee_hurdle_on_current_live` | 24.98 | -1.00 | 334 | 3.88 | 13.4% |
| `ev_skip_on_current_live` | 26.41 | -1.98 | 470 | 6.99 | 20.9% |
| `fee_hurdle_on_entry_pack` | 35.60 | -0.57 | 352 | 3.96 | 10.0% |
| `ev_skip_on_entry_pack` | 41.13 | -1.15 | 454 | 6.51 | 13.7% |

## Comparison set

- `current_live` — deployed vol5_lb48_lvn (flow on, depth 1–3%, trail +8/−4, timeout 15m)
- `entry_pack` — futures-style analogue: sell_flow_arm off, min_depth 0.012
- `timeout_30` / `entry_pack_timeout_30` — cheap timeout ablation
- `fee_hurdle_on_*` — train-frozen ridge on causal arm features; skip / half / full
- `ev_skip_on_*` — mild cleaner: skip if predicted gross < round-trip fee

## Go-live

- **Action:** `keep_current`
- **Variant:** `current_live`
- **Confidence:** medium-low
- Research-only; do not restart spot live until user authorizes a pick.

### Near-misses (not dual-beats)

- `entry_pack` wins **full-sample** optimistic ($38.4 vs $27.3) but **loses March holdout** optimistic ($5.31 vs $5.64) and ties/loses live_like — do not promote on in-sample alone.
- `ev_skip_on_entry_pack` wins holdout live_like ($2.40 vs $2.17) and fee stress, but loses holdout optimistic ($4.87 vs $5.64).
- Timeout 30m is strictly worse on holdout nets and DD.
