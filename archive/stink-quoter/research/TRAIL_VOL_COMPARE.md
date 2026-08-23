# Trail vol compare (fixed vs vol-scaled)

**Generated:** 2026-08-20T11:25:54.039126+00:00 (97.4s)

## Scope

- **Harness:** live10 + entry pack (flow_off, min_depth=0.012); `dual_pass=False` (report both cal + live_like; no promote gate).
- **Fills:** calibrated + live_like.
- **Splits:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01.
- **Vol trail:** freeze activate/trail at fill via `TrailPolicy(mode=vol)` + `rv_ratio` in `run_futures_backtest`.
- Stop loss off for all cells.

## Verdict

**Holdout live_like winner: `baseline_prev_live`**

- `baseline_prev_live`: **21.62**
- `retune_fixed`: **5.29**
- `retune_vol_trail`: **7.63**
- `vol_trail_30m`: **4.26**
- `vol_trail_30m_min8`: **3.67**

**Vol trail vs fixed at 240m (holdout ll):** Δnet **+2.34** (vol better).

**vol_trail_30m vs baseline (holdout ll):** Δnet **-17.36**.

### Findings

- **Winner (holdout live_like):** `baseline_prev_live` ($21.62). All retune packs lag baseline by a wide margin.
- **Vol vs fixed at same horizon (240m):** vol trail **beats** fixed on holdout live_like ($7.63 vs $5.29, Δ+2.34); calibrated is near-tied / slightly worse for vol.
- **Was 240m the killer?** No — `vol_trail_30m` holdout ll $4.26 is *worse* than `retune_vol_trail` $7.63. Fill collapse + long avg hold persist under min_gross=18 / poc_or_lvn even at 30m; shortening horizon alone does not restore baseline turnover.
- **min_gross=8 at 30m vol** (`vol_trail_30m_min8`) does not help holdout ll vs min_gross=18.

## Configs

| label | placement | trail | mode | min_gross | horizon |
|-------|-----------|------:|------|----------:|--------:|
| `baseline_prev_live` | lvn | +12/−6 | fixed | 8 | 30m |
| `retune_fixed` | poc_or_lvn | +20/−10 | fixed | 18 | 240m |
| `retune_vol_trail` | poc_or_lvn | +20/−10 | vol | 18 | 240m |
| `vol_trail_30m` | poc_or_lvn | +20/−10 | vol | 18 | 30m |
| `vol_trail_30m_min8` | poc_or_lvn | +20/−10 | vol | 8 | 30m |

## Holdout scores

| label | profile | net | fills | win% | avg hold_m | trail/timeout/sl | fees | maxDD |
|-------|---------|----:|------:|-----:|-----------:|-----------------:|-----:|------:|
| `baseline_prev_live` | calibrated | 34.14 | 366 | 97.5 | 50.2 | 359/6/0 | 11.59 | -4.61 |
| `baseline_prev_live` | live_like | 21.62 | 330 | 91.8 | 87.6 | 297/32/0 | 12.91 | -11.15 |
| `retune_fixed` | calibrated | -3.03 | 28 | 96.4 | 2196.7 | 24/3/0 | 0.90 | -13.37 |
| `retune_fixed` | live_like | 5.29 | 58 | 98.3 | 993.6 | 51/6/0 | 2.30 | -13.37 |
| `retune_vol_trail` | calibrated | -3.45 | 19 | 94.7 | 3243.4 | 15/3/0 | 0.62 | -13.37 |
| `retune_vol_trail` | live_like | 7.63 | 66 | 98.5 | 856.3 | 57/8/0 | 2.61 | -13.37 |
| `vol_trail_30m` | calibrated | -3.91 | 19 | 94.7 | 3241.9 | 10/8/0 | 0.62 | -13.37 |
| `vol_trail_30m` | live_like | 4.26 | 52 | 98.1 | 1115.0 | 32/19/0 | 2.06 | -13.37 |
| `vol_trail_30m_min8` | calibrated | -4.22 | 19 | 89.5 | 3238.4 | 9/9/0 | 0.63 | -13.37 |
| `vol_trail_30m_min8` | live_like | 3.67 | 56 | 91.1 | 1020.1 | 34/21/0 | 2.22 | -13.37 |

## Train scores

| label | profile | net | fills | win% | avg hold_m | trail/timeout/sl | fees | maxDD |
|-------|---------|----:|------:|-----:|-----------:|-----------------:|-----:|------:|
| `baseline_prev_live` | calibrated | -9.79 | 26 | 96.2 | 2184.2 | 25/0/0 | 0.78 | -18.97 |
| `baseline_prev_live` | live_like | -9.50 | 45 | 91.1 | 1228.1 | 42/2/0 | 1.73 | -24.26 |
| `retune_fixed` | calibrated | 6.79 | 103 | 99.0 | 316.4 | 101/1/0 | 3.15 | -21.04 |
| `retune_fixed` | live_like | -10.59 | 21 | 95.2 | 2636.3 | 19/1/0 | 0.80 | -24.25 |
| `retune_vol_trail` | calibrated | 6.86 | 88 | 98.9 | 378.6 | 82/5/0 | 2.67 | -21.08 |
| `retune_vol_trail` | live_like | -10.50 | 18 | 94.4 | 3081.8 | 16/1/0 | 0.69 | -24.25 |
| `vol_trail_30m` | calibrated | 6.83 | 98 | 99.0 | 318.8 | 77/20/0 | 3.00 | -21.04 |
| `vol_trail_30m` | live_like | -10.47 | 20 | 95.0 | 2769.9 | 14/5/0 | 0.77 | -24.25 |
| `vol_trail_30m_min8` | calibrated | 6.37 | 101 | 99.0 | 304.3 | 79/21/0 | 3.11 | -21.04 |
| `vol_trail_30m_min8` | live_like | -10.15 | 22 | 90.9 | 2514.1 | 15/6/0 | 0.85 | -24.31 |

## Exit reason mix (holdout)

### `baseline_prev_live`
- **calibrated:** `{trail=359, timeout=6, eod=1}`
- **live_like:** `{trail=297, timeout=32, eod=1}`

### `retune_fixed`
- **calibrated:** `{trail=24, timeout=3, eod=1}`
- **live_like:** `{trail=51, timeout=6, eod=1}`

### `retune_vol_trail`
- **calibrated:** `{trail=15, timeout=3, eod=1}`
- **live_like:** `{trail=57, timeout=8, eod=1}`

### `vol_trail_30m`
- **calibrated:** `{trail=10, timeout=8, eod=1}`
- **live_like:** `{trail=32, timeout=19, eod=1}`

### `vol_trail_30m_min8`
- **calibrated:** `{trail=9, timeout=9, eod=1}`
- **live_like:** `{trail=34, timeout=21, eod=1}`

## Notes

- Reuses `exit_retune_sim.StateCache` / metrics; vol trail wired in `stink_quoter.futures.sim.run_futures_backtest(trail_policy=...)`.
- No live restart; research artifact only.

Artifact: `research/out/trail_vol_compare.json`

