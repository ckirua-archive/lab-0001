# Futures timeout / flow follow-up (calibrated + sensitivity)

**Scope:** offline re-score of promote-interest levers — timeout 30m/45m, `flow_off`, looser share 0.55 — under `fill_profile=calibrated` with `maker_touch_p ∈ {0.5, 0.7, 0.9}`. Live deploy untouched (no systemd).

**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Baseline gate:** calibrated holdout net $37.80 / maxDD -2.14 (prior maker_touch_p=0.7)
**Book:** full10, max_pos=1, shared depth 0.01/0.03, trail +8/−4
**Generated:** unix 1786364247 (138.2s)

## Data reality (live fills)

- `logs/futures_trades.jsonl`: **N=6** closed trades
- entry maker/taker: **4** / **2**; exit all taker=6
- `arm_ts` (and related arm telemetry) on jsonl rows: **0**
- closed trades after futures-live restart (~02:50 Aug 10): **0**
- post-restart ENTRY placements logged with `mid_at_arm`: **17** (unfilled camps → journals only)

**Have:** maker/taker labels on 6 historical closed trades (all backfill, pre-telemetry); live is arming and logging `mid_at_arm`/`depth` on ENTRY.

**Don't have for calibrating flow or timeout:** post-restart closed fills with `arm_ts` / `time_to_fill_s` / `limit_px` / `depth_at_arm`; unfilled camp durations or flow-gate reject rates in jsonl (only cycle journals). N≪30 → calibrated fill prior still dominates.

## Singles (train + holdout @ each maker_touch_p)

Cells show `net / maxDD / sharpe / fills`. Gate = holdout net **and** maxDD beat baseline at that p (vs fixed $37.80 / −2.14).

### maker_touch_p = 0.5

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| baseline_+8/-4_to=15m_flow_on | 73.05 / -1.23 / 15.89 / 1154 | 35.80 / -2.16 / 11.29 / 876 | -2.00 | — |
| timeout_30m | 73.69 / -1.28 / 16.49 / 1133 | 37.82 / -1.61 / 13.17 / 853 | +0.02 | Y |
| timeout_45m | 72.02 / -1.58 / 15.03 / 1123 | 35.87 / -1.67 / 10.83 / 841 | -1.93 | N |
| flow_off | 107.22 / -1.35 / 20.06 / 1751 | 51.32 / -1.62 / 13.71 / 1261 | +13.52 | Y |
| share=0.55_ratio=1.5 | 80.89 / -1.23 / 16.84 / 1285 | 38.02 / -2.16 / 11.73 / 945 | +0.22 | N |
| share=0.55_ratio=2 | 78.06 / -1.23 / 16.59 / 1239 | 36.41 / -2.19 / 11.26 / 917 | -1.39 | N |

### maker_touch_p = 0.7

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| baseline_+8/-4_to=15m_flow_on | 75.62 / -1.23 / 16.39 / 1154 | 37.88 / -2.14 / 11.94 / 876 | +0.08 | — |
| timeout_30m | 76.22 / -1.28 / 17.05 / 1133 | 39.89 / -1.61 / 13.89 / 853 | +2.09 | Y |
| timeout_45m | 74.53 / -1.58 / 15.54 / 1123 | 37.83 / -1.65 / 11.46 / 841 | +0.03 | Y |
| flow_off | 110.94 / -1.35 / 20.73 / 1751 | 54.39 / -1.56 / 14.50 / 1261 | +16.59 | Y |
| share=0.55_ratio=1.5 | 83.71 / -1.23 / 17.38 / 1285 | 40.34 / -2.11 / 12.46 / 945 | +2.54 | Y |
| share=0.55_ratio=2 | 80.82 / -1.23 / 17.16 / 1239 | 38.68 / -2.13 / 11.99 / 917 | +0.88 | Y |

### maker_touch_p = 0.9

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| baseline_+8/-4_to=15m_flow_on | 78.42 / -1.23 / 17.00 / 1154 | 40.19 / -2.12 / 12.67 / 876 | +2.39 | — |
| timeout_30m | 79.02 / -1.28 / 17.66 / 1133 | 42.10 / -1.61 / 14.66 / 853 | +4.30 | Y |
| timeout_45m | 77.26 / -1.58 / 16.07 / 1123 | 40.00 / -1.65 / 12.11 / 841 | +2.20 | Y |
| flow_off | 114.95 / -1.35 / 21.44 / 1751 | 57.54 / -1.42 / 15.36 / 1261 | +19.74 | Y |
| share=0.55_ratio=1.5 | 86.82 / -1.23 / 18.00 / 1285 | 42.87 / -2.07 / 13.22 / 945 | +5.07 | Y |
| share=0.55_ratio=2 | 83.78 / -1.23 / 17.77 / 1239 | 41.06 / -2.07 / 12.71 / 917 | +3.26 | Y |

## Combos (timeout 30m × flow levers)

### maker_touch_p = 0.5

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| timeout_30m+flow_off | 106.01 / -1.73 / 19.73 / 1704 | 53.18 / -1.91 / 15.15 / 1218 | +15.38 | Y |
| timeout_30m+share=0.55_ratio=1.5 | 81.54 / -1.28 / 17.36 / 1258 | 40.77 / -1.61 / 14.00 / 920 | +2.97 | Y |
| timeout_30m+share=0.55_ratio=2 | 78.45 / -1.28 / 16.92 / 1215 | 39.15 / -1.61 / 13.46 / 892 | +1.35 | Y |

### maker_touch_p = 0.7

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| timeout_30m+flow_off | 109.63 / -1.73 / 20.38 / 1704 | 56.12 / -1.85 / 15.99 / 1218 | +18.32 | Y |
| timeout_30m+share=0.55_ratio=1.5 | 84.43 / -1.28 / 17.98 / 1258 | 43.12 / -1.61 / 14.81 / 920 | +5.32 | Y |
| timeout_30m+share=0.55_ratio=2 | 81.12 / -1.28 / 17.46 / 1215 | 41.34 / -1.61 / 14.24 / 892 | +3.54 | Y |

### maker_touch_p = 0.9

| label | train net/dd/sharpe/fills | holdout net/dd/sharpe/fills | Δholdout net | gate |
|-------|--------------------------:|----------------------------:|-------------:|:----:|
| timeout_30m+flow_off | 113.55 / -1.73 / 21.10 / 1704 | 59.16 / -1.85 / 16.90 / 1218 | +21.36 | Y |
| timeout_30m+share=0.55_ratio=1.5 | 87.44 / -1.28 / 18.60 / 1258 | 45.48 / -1.61 / 15.61 / 920 | +7.68 | Y |
| timeout_30m+share=0.55_ratio=2 | 84.13 / -1.28 / 18.08 / 1215 | 43.66 / -1.61 / 15.04 / 892 | +5.86 | Y |

## Robustness summary (across maker_touch_p)

| label | gate@0.7 | gate all p | holdout net min | holdout maxDD worst |
|-------|:--------:|:----------:|----------------:|--------------------:|
| timeout_30m | Y | Y | 37.82 | -1.61 |
| timeout_45m | Y | N | 35.87 | -1.67 |
| flow_off | Y | Y | 51.32 | -1.62 |
| share=0.55_ratio=1.5 | Y | N | 38.02 | -2.16 |
| share=0.55_ratio=2 | Y | N | 36.41 | -2.19 |
| timeout_30m+flow_off | Y | Y | 53.18 | -1.91 |
| timeout_30m+share=0.55_ratio=1.5 | Y | Y | 40.77 | -1.61 |
| timeout_30m+share=0.55_ratio=2 | Y | Y | 39.15 | -1.61 |

## Recommendation

Paper **`timeout_30m`** first when live N allows a paper/tiny soak; do not edit systemd until N≥30 + paper sessions.

- **Paper first (one change):** `timeout_30m`
- **Why:** At prior p=0.7 holdout $39.89 / -1.61 (sharpe 13.89, fills 853); gate_all_p=Y (net_min_across_p=$37.82, worstDD=-1.61). Smallest meaningful exit change vs baseline 15m. Combo `timeout_30m+share=0.55_ratio=1.5` is stronger on sim net ($43.12) but stack only after the single papers.
- **Not yet:** No live restart / systemd / pairs / depth / flow edits.

**Live promote 2026-08-10:** `exit_horizon_m=30` applied in `futures_live_params` (approved single-knob cutover; trail +8/−4 / flow / book unchanged).

Related: [`FUTURES_DEPTH_EXIT_FLOW.md`](FUTURES_DEPTH_EXIT_FLOW.md), [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).

