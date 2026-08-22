# Exit retune sim (previous live vs +20/−10 poc_or_lvn 240m)

**Generated:** 2026-08-20T11:07:24.741197+00:00 (96.8s)

## Scope

- **Harness:** `run_futures_backtest` via live10 + entry pack (flow_off, min_depth=0.012) — same substrate as prior promote gates.
- **Fills:** calibrated + live_like (arm_delay / post_only / taker-on-cross).
- **Splits:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01.
- **Baseline horizon:** **30m** (previous live). **New horizon:** **240m**.
- **Exits:** immediate taker (live default); maker-first is entry fill profile only.

## Verdict

**Holdout vs baseline: `worse`** (dual_pass=False).

- live_like Δnet **-16.33** (21.62 → 5.29)
- calibrated Δnet **-37.18** (34.14 → -3.03)

## Configs

| label | placement | trail | min_gross | horizon | stop_loss |
|-------|-----------|------:|----------:|--------:|-----------|
| `baseline_prev_live` | lvn | +12/−6 | 8 | 30m | None |
| `new_retune_240m` | poc_or_lvn | +20/−10 | 18 | 240m | None |
| `new_retune_240m_sl_vol_base` | poc_or_lvn | +20/−10 | 18 | 240m | 0.01 |

## Holdout scores

| label | cal net/DD | ll net/DD | cal fills | ll fills | cal win% | ll win% | cal hold_m | ll hold_m | cal fees | ll fees | gate cal | gate ll | dual |
|-------|-----------:|----------:|----------:|---------:|---------:|--------:|-----------:|---------:|---------:|--------:|:--------:|:-------:|:----:|
| `baseline_prev_live` | 34.14 / -4.61 | 21.62 / -11.15 | 366 | 330 | 97.5 | 91.8 | 50.2 | 87.6 | 11.59 | 12.91 | — | — | — |
| `new_retune_240m` | -3.03 / -13.37 | 5.29 / -13.37 | 28 | 58 | 96.4 | 98.3 | 2196.7 | 993.6 | 0.90 | 2.30 | N | N | N |
| `new_retune_240m_sl_vol_base` | 17.59 / -1.75 | -15.60 / -16.16 | 453 | 498 | 85.0 | 74.7 | 8.7 | 12.1 | 14.17 | 19.41 | N | N | N |

## Exit reason mix (holdout)

### `baseline_prev_live`
- **calibrated:** `{'eod': 1, 'timeout': 6, 'trail': 359}`
- **live_like:** `{'eod': 1, 'timeout': 32, 'trail': 297}`

### `new_retune_240m`
- **calibrated:** `{'eod': 1, 'timeout': 3, 'trail': 24}`
- **live_like:** `{'eod': 1, 'timeout': 6, 'trail': 51}`

### `new_retune_240m_sl_vol_base`
- **calibrated:** `{'stop_loss': 68, 'trail': 385}`
- **live_like:** `{'stop_loss': 126, 'timeout': 2, 'trail': 370}`

## Per-pair holdout (live_like)

| pair | baseline net | new net | Δnet | baseline fills | new fills |
|------|-------------:|--------:|-----:|---------------:|----------:|
| PF_ADAUSD | 1.27 | 0.54 | -0.74 | 15 | 2 |
| PF_ETHUSD | 1.53 | 0.26 | -1.27 | 28 | 3 |
| PF_HYPEUSD | 1.70 | 0.08 | -1.62 | 26 | 1 |
| PF_LINKUSD | 0.20 | 0.00 | -0.20 | 6 | 0 |
| PF_SOLUSD | 2.02 | 0.53 | -1.49 | 34 | 6 |
| PF_SUIUSD | 1.59 | 0.80 | -0.79 | 34 | 4 |
| PF_TAOUSD | 7.86 | 0.80 | -7.06 | 112 | 18 |
| PF_XBTUSD | 0.39 | 0.00 | -0.39 | 6 | 0 |
| PF_XRPUSD | 1.96 | 0.82 | -1.15 | 23 | 7 |
| PF_ZECUSD | 3.08 | 1.47 | -1.61 | 46 | 17 |

## Stop-loss sweep (new pack)

- `sl_off` dual_pass=False; holdout ll 5.29 / -13.37
- `sl_vol_base_1pct` (params.stop_loss=risk_stop_frac=0.01; sim has no rv_ratio vol scale) dual_pass=False; holdout ll -15.60 / -16.16

## Findings

- **New pack loses holdout on both fills** vs previous-live baseline; dual-pass fail.
- Fill count collapses (ll 330 → 58; cal 366 → 28). Avg hold balloons (ll 88m → 994m; cal 50m → **2197m**) — consistent with **240m horizon + `exit_min_gross_bps=18` deferring timeouts** while capital stays locked (few re-arms).
- Trail still dominates exits when they fire (~88% ll); timeouts rare. Fee drag drops with volume, not edge.
- **Hard SL on** (`stop_loss=0.01`) restores turnover and lifts calibrated net but **crushes live_like** (−15.60) via SL/fee churn — leave SL off in sim terms.
- Live code at run time still had `futures_live_params.exit_horizon_m=30`; this sim forced **240m** per requested new pack.

## Notes

- `poc_or_lvn` already wired in `strategy/profile.py` / `prepare_fut_pair` (POC → LVN); OFIF gap preference is live-engine placement helper; sim profile path matches POC-then-LVN.
- No live services restarted; research artifact only.

Artifact: `research/out/exit_retune_sim.json`

