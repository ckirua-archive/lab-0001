# Futures per-symbol tuning study

**Scope:** offline sim only — live futures / spot / gateway services untouched.

**Data window:** 2026-01-01 → 2026-04-01 (spot-flow proxy limited to 2026Q1 zip)
**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Symbols (live 10-name book):** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD
**Shared baseline:** vol5_lb48_lvn, exit trail +8/−4 bps else 15m, mode=both, LVN depth band [0.01, 0.03], equity $100
**Fill profile (primary):** `live_like` (arm_delay=1, post_only_reject, taker_cross_fill)
**Fees:** maker 2 bps / taker 5 bps (exit taker=True) + hourly funding @ 1x
**Generated:** unix 1786321879 (280.9s)

## Recommendation

### Research-best (`live_like`)

- **Prefer light book+depth tuning over shared-all** (`subset_default__per_symbol_depth`). Holdout edge vs shared-best: $+19.39.
- **Recommended max_positions:** `1` (higher slots worsen train *and* holdout net/DD under `live_like`).
- **Include:** PF_XBTUSD, PF_ETHUSD, PF_XRPUSD, PF_ADAUSD, PF_ZECUSD, PF_SUIUSD
- **Exclude:** PF_SOLUSD, PF_LINKUSD, PF_TAOUSD, PF_HYPEUSD
- **Research exclude candidates (train drag):** PF_SOLUSD, PF_LINKUSD, PF_TAOUSD, PF_HYPEUSD
- **Depth mode:** per-symbol min_depth
- **Depth overrides (train-selected):** PF_XBTUSD→0.008, PF_ETHUSD→0.015, PF_XRPUSD→0.015, PF_ADAUSD→0.015, PF_ZECUSD→0.015, PF_SUIUSD→0.015
- Shared shortcut almost as good: raise **all** `profile_min_depth` to `0.015` on the full 10-name book (holdout net ≈ $-6.22 vs subset $-4.75).
- **Trail:** keep shared +8/−4 (no cheap solo override cleared bar)
- **Holdout net (recommended):** $-4.75 (train $4.69); shared-best holdout $-24.15

### Live posture (this study)

- **Do not restart/reconfigure live services from this report.** `live_like` is still net-negative on holdout even for the research-best book — treat as relative ranking, not a green-light cutover.
- If promoting later: keep **max_positions=1**, keep trail **+8/−4 / 15m**, paper a **deeper LVN min_depth (~0.015)** and/or drop **SOL / LINK / TAO / HYPE**; watch **ZEC** (train LOO helper, holdout solo drag).

_Multipair sim uses one shared exit params object; per-symbol trail wins on solo were not applied in book sweeps. Prefer shared trail +8/−4. params.max_positions is synced to max_positions_global so inventory_scale does not silently clamp concurrent slots._

## Fill profile context (max_positions=1, full book)

| split | profile | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |
|-------|---------|------:|-----:|--------:|--------:|-------:|------:|-----:|
| train/optimistic | 1154 | 89.1 | 79.54 | 19.3 | 17.23 | -1.23 | 30.09 |
| train/live_like | 999 | 64.5 | -5.64 | -1.2 | -0.63 | -6.63 | 37.59 |
| holdout/optimistic | 876 | 84.2 | 41.17 | 12.1 | 12.98 | -2.11 | 23.95 |
| holdout/live_like | 778 | 54.6 | -24.15 | -8.0 | -4.65 | -24.57 | 30.53 |

## Shared book — max_positions sweep (`live_like`)

| split | max_pos | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |
|-------|--------:|------:|-----:|--------:|--------:|-------:|------:|-----:|
| train | 1 | 999 | 64.5 | -5.64 | -1.2 | -0.63 | -6.63 | 37.59 |
| train | 2 | 1335 | 63.6 | -14.36 | -3.9 | -1.98 | -15.22 | 44.23 |
| train | 3 | 1481 | 63.2 | -18.20 | -4.5 | -2.46 | -19.04 | 48.25 |
| train | 4 | 1544 | 63.2 | -20.57 | -4.9 | -2.69 | -21.71 | 50.88 |
| holdout | 1 | 778 | 54.6 | -24.15 | -8.0 | -4.65 | -24.57 | 30.53 |
| holdout | 2 | 1040 | 54.9 | -28.50 | -7.7 | -5.27 | -28.76 | 36.78 |
| holdout | 3 | 1146 | 54.4 | -30.96 | -7.8 | -5.65 | -31.13 | 40.06 |
| holdout | 4 | 1196 | 53.9 | -32.77 | -7.9 | -5.89 | -32.95 | 42.12 |

## Per-symbol (solo, `live_like`, max_pos=1)

| symbol | train net | train fills | train win% | holdout net | holdout fills | LOO marginal (train) |
|--------|----------:|------------:|-----------:|------------:|--------------:|---------------------:|
| PF_XBTUSD | 0.08 | 101 | 65.3 | -0.84 | 50 | 0.86 |
| PF_ETHUSD | 0.44 | 238 | 66.4 | -3.37 | 141 | 4.59 |
| PF_SOLUSD | -9.98 | 224 | 62.5 | -3.45 | 157 | -2.19 |
| PF_XRPUSD | -3.07 | 191 | 64.9 | -2.57 | 94 | 6.72 |
| PF_ADAUSD | -1.87 | 93 | 63.4 | -3.76 | 63 | 1.32 |
| PF_LINKUSD | -1.20 | 47 | 66.0 | -1.76 | 25 | -0.22 |
| PF_ZECUSD | -0.01 | 259 | 67.2 | -8.46 | 153 | 1.84 |
| PF_TAOUSD | -4.55 | 69 | 52.2 | -4.74 | 244 | -3.04 |
| PF_SUIUSD | 0.36 | 151 | 67.5 | -3.16 | 107 | -0.17 |
| PF_HYPEUSD | -5.16 | 69 | 49.3 | -3.00 | 68 | -2.73 |

**Train include (default heuristic):** PF_XBTUSD, PF_ETHUSD, PF_XRPUSD, PF_ADAUSD, PF_ZECUSD, PF_SUIUSD  
**Train exclude (default):** PF_SOLUSD, PF_LINKUSD, PF_TAOUSD, PF_HYPEUSD  
**Train include (strict):** PF_ETHUSD  

## Depth / trail light probes (train solo)

| symbol | chosen min_depth | depth grid (net) | trail chosen | trail changed |
|--------|-----------------:|------------------|--------------|---------------|
| PF_XBTUSD | 0.008 | 0.01:0.08, 0.008:1.11, 0.012:0.81, 0.015:0.75 | +8/−4 | N |
| PF_ETHUSD | 0.015 | 0.01:0.44, 0.008:-2.83, 0.012:1.06, 0.015:3.87 | +8/−4 | N |
| PF_SOLUSD | 0.015 | 0.01:-9.98, 0.008:-12.87, 0.012:-4.69, 0.015:-0.75 | +8/−4 | N |
| PF_XRPUSD | 0.015 | 0.01:-3.07, 0.008:-4.68, 0.012:-3.03, 0.015:-0.72 | +8/−4 | N |
| PF_ADAUSD | 0.015 | 0.01:-1.87, 0.008:-3.26, 0.012:-1.67, 0.015:-0.20 | +8/−4 | N |
| PF_LINKUSD | 0.015 | 0.01:-1.20, 0.008:-1.21, 0.012:-0.64, 0.015:0.31 | +8/−4 | N |
| PF_ZECUSD | 0.015 | 0.01:-0.01, 0.008:-2.68, 0.012:-0.10, 0.015:0.83 | +8/−4 | N |
| PF_TAOUSD | 0.015 | 0.01:-4.55, 0.008:-4.90, 0.012:-4.35, 0.015:-2.70 | +8/−4 | N |
| PF_SUIUSD | 0.015 | 0.01:0.36, 0.008:0.20, 0.012:3.17, 0.015:3.69 | +8/−4 | N |
| PF_HYPEUSD | 0.015 | 0.01:-5.16, 0.008:-8.44, 0.012:-4.06, 0.015:-2.91 | +8/−4 | N |

## Book subset × depth mode — max_positions (`live_like`)

| book | split | max_pos | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |
|------|-------|--------:|------:|-----:|--------:|--------:|-------:|------:|-----:|
| shared_all__shared_depth | train | 1 | 999 | 64.5 | -5.64 | -1.2 | -0.63 | -6.63 | 37.59 |
| shared_all__shared_depth | train | 2 | 1335 | 63.6 | -14.36 | -3.9 | -1.98 | -15.22 | 44.23 |
| shared_all__shared_depth | train | 3 | 1481 | 63.2 | -18.20 | -4.5 | -2.46 | -19.04 | 48.25 |
| shared_all__shared_depth | train | 4 | 1544 | 63.2 | -20.57 | -4.9 | -2.69 | -21.71 | 50.88 |
| shared_all__shared_depth | holdout | 1 | 778 | 54.6 | -24.15 | -8.0 | -4.65 | -24.57 | 30.53 |
| shared_all__shared_depth | holdout | 2 | 1040 | 54.9 | -28.50 | -7.7 | -5.27 | -28.76 | 36.78 |
| shared_all__shared_depth | holdout | 3 | 1146 | 54.4 | -30.96 | -7.8 | -5.65 | -31.13 | 40.06 |
| shared_all__shared_depth | holdout | 4 | 1196 | 53.9 | -32.77 | -7.9 | -5.89 | -32.95 | 42.12 |
| shared_all__per_symbol_depth | train | 1 | 452 | 69.0 | -0.53 | -0.0 | -0.01 | -5.20 | 16.37 |
| shared_all__per_symbol_depth | train | 2 | 593 | 68.6 | -0.57 | 0.2 | 0.05 | -5.68 | 18.95 |
| shared_all__per_symbol_depth | train | 3 | 644 | 68.8 | -1.40 | -0.3 | -0.11 | -5.79 | 20.36 |
| shared_all__per_symbol_depth | train | 4 | 671 | 68.9 | -1.07 | 0.4 | 0.15 | -5.86 | 21.29 |
| shared_all__per_symbol_depth | holdout | 1 | 276 | 57.6 | -6.22 | -5.8 | -1.95 | -6.96 | 10.56 |
| shared_all__per_symbol_depth | holdout | 2 | 358 | 55.9 | -8.58 | -7.2 | -2.82 | -9.57 | 12.29 |
| shared_all__per_symbol_depth | holdout | 3 | 394 | 55.1 | -9.94 | -7.9 | -3.24 | -10.99 | 13.32 |
| shared_all__per_symbol_depth | holdout | 4 | 404 | 55.4 | -10.68 | -8.0 | -3.33 | -11.69 | 13.93 |
| subset_default__shared_depth | train | 1 | 810 | 67.2 | 2.16 | 1.1 | 0.54 | -4.50 | 30.36 |
| subset_default__shared_depth | train | 2 | 1029 | 65.5 | -1.61 | -0.9 | -0.52 | -6.07 | 34.68 |
| subset_default__shared_depth | train | 3 | 1108 | 65.2 | -4.60 | -1.9 | -1.09 | -8.44 | 37.13 |
| subset_default__shared_depth | train | 4 | 1140 | 65.1 | -6.04 | -1.9 | -1.09 | -9.73 | 38.59 |
| subset_default__shared_depth | holdout | 1 | 471 | 54.1 | -14.19 | -7.7 | -3.75 | -14.65 | 18.43 |
| subset_default__shared_depth | holdout | 2 | 619 | 53.5 | -18.22 | -8.3 | -4.65 | -18.58 | 21.73 |
| subset_default__shared_depth | holdout | 3 | 666 | 53.3 | -20.23 | -8.7 | -5.04 | -20.57 | 23.48 |
| subset_default__shared_depth | holdout | 4 | 683 | 53.1 | -21.48 | -9.0 | -5.28 | -21.83 | 24.41 |
| subset_default__per_symbol_depth | train | 1 | 392 | 69.9 | 4.69 | 3.8 | 1.41 | -2.72 | 14.18 |
| subset_default__per_symbol_depth | train | 2 | 485 | 68.5 | 5.02 | 3.5 | 1.24 | -2.67 | 15.78 |
| subset_default__per_symbol_depth | train | 3 | 510 | 68.6 | 5.20 | 3.7 | 1.38 | -2.65 | 16.65 |
| subset_default__per_symbol_depth | train | 4 | 524 | 68.3 | 5.47 | 3.7 | 1.39 | -2.64 | 17.17 |
| subset_default__per_symbol_depth | holdout | 1 | 174 | 53.4 | -4.75 | -6.4 | -2.00 | -5.41 | 6.64 |
| subset_default__per_symbol_depth | holdout | 2 | 234 | 50.9 | -6.36 | -7.8 | -2.86 | -6.86 | 7.83 |
| subset_default__per_symbol_depth | holdout | 3 | 252 | 51.6 | -7.07 | -7.9 | -3.05 | -7.54 | 8.55 |
| subset_default__per_symbol_depth | holdout | 4 | 257 | 51.8 | -7.35 | -8.2 | -3.13 | -7.84 | 8.88 |
| subset_strict__shared_depth | train | 1 | 238 | 66.4 | 0.44 | 1.0 | 0.32 | -2.89 | 8.72 |
| subset_strict__shared_depth | train | 2 | 269 | 63.9 | -0.73 | -1.2 | -0.38 | -4.07 | 9.34 |
| subset_strict__shared_depth | train | 3 | 276 | 63.8 | -1.08 | -1.1 | -0.34 | -4.65 | 9.63 |
| subset_strict__shared_depth | train | 4 | 276 | 63.8 | -1.23 | -1.1 | -0.34 | -4.94 | 9.77 |
| subset_strict__shared_depth | holdout | 1 | 141 | 50.4 | -3.37 | -5.9 | -2.02 | -4.34 | 5.46 |
| subset_strict__shared_depth | holdout | 2 | 165 | 51.5 | -3.94 | -5.9 | -2.12 | -5.05 | 5.96 |
| subset_strict__shared_depth | holdout | 3 | 168 | 51.8 | -3.92 | -5.6 | -2.04 | -5.15 | 6.16 |
| subset_strict__shared_depth | holdout | 4 | 169 | 51.5 | -3.91 | -5.5 | -2.04 | -5.19 | 6.26 |
| subset_strict__per_symbol_depth | train | 1 | 80 | 77.5 | 3.87 | 14.6 | 3.93 | -0.64 | 2.76 |
| subset_strict__per_symbol_depth | train | 2 | 83 | 78.3 | 3.93 | 14.5 | 4.05 | -0.64 | 2.81 |
| subset_strict__per_symbol_depth | train | 3 | 84 | 78.6 | 3.95 | 14.4 | 4.07 | -0.64 | 2.84 |
| subset_strict__per_symbol_depth | train | 4 | 84 | 78.6 | 3.97 | 14.4 | 4.07 | -0.64 | 2.85 |
| subset_strict__per_symbol_depth | holdout | 1 | 28 | 60.7 | -0.61 | -4.6 | -0.59 | -0.98 | 1.01 |
| subset_strict__per_symbol_depth | holdout | 2 | 33 | 57.6 | -0.85 | -7.5 | -1.07 | -1.30 | 1.11 |
| subset_strict__per_symbol_depth | holdout | 3 | 34 | 55.9 | -0.94 | -7.3 | -1.07 | -1.42 | 1.16 |
| subset_strict__per_symbol_depth | holdout | 4 | 34 | 55.9 | -0.98 | -7.3 | -1.07 | -1.47 | 1.19 |

## Caveats

- **`live_like` is harsh vs optimistic** (1-bar arm delay, post-only reject at mid, taker fee when traded through). Absolute $ are not a live forecast; rank configs relatively.
- Spot 2026Q1 zip is the aggressor-flow / LVN profile proxy; PF_ trade history API is too thin for Q1.
- Holdout is still inside Q1 (mid-Feb→Apr). No post-Q1 spot zip ⇒ cannot validate on Apr–Aug 2026 yet.
- Multipair engine uses **one** `StinkParams` for exits; per-symbol trail was probed solo only.
- max_positions>1 increases concurrent inventory risk; DD and fee drag can rise even when net rises.
- Selection used train heuristics then checked holdout — still a small-sample research cut, not production proof.

