# Futures research ledger

Append-only scorecard for named experiments. Process rules:
[`FUTURES_RESEARCH_PROCESS.md`](FUTURES_RESEARCH_PROCESS.md).

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Baseline:** current live config (`futures_live_params` + `DEFAULT_LIVE_PF`)
- **Gate:** holdout net **and** maxDD beat baseline under the same non-optimistic fill profile (`calibrated` if available, else `live_like`). Never promote on optimistic alone.
- **Report:** optimistic / live_like / calibrated side-by-side (calibrated may be `pending` until sim registers it).

| date_utc | exp | note | train opt net/dd | train live_like net/dd | train calibrated net/dd | holdout opt net/dd | holdout live_like net/dd | holdout calibrated net/dd | holdout live_like fills | gate_fp | promote? | artifact |
|----------|-----|------|-----------------:|-----------------------:|-------------------------:|-------------------:|-------------------------:|---------------------------:|-----------------------:|--------:|----------|----------|
| 2026-08-10 | baseline_live | seeded from existing live config live_like scorecard (not re-run) | 79.54 / -1.23 | -5.64 / -6.63 | pending | 41.17 / -2.11 | -24.15 / -24.57 | pending | 778 | live_like | — | FUTURES_LIVE_CONFIG_LIVE_LIKE.md / out/futures_live_config_live_like.json |
| 2026-08-10 | fill_calibration | calibrated fit (prior); maker_touch_p=0.7 | 79.54 / -1.23 | -5.64 / -6.63 | 75.71 / -1.23 | 41.17 / -2.11 | -24.15 / -24.57 | 37.80 / -2.14 | 778 | calibrated | — | FUTURES_FILL_CALIBRATION.md / out/futures_fill_calibration.json |
| 2026-08-10 | book_depth_rescore | matrix full10__shared_0.015; max_pos=1 trail+8/-4 | pending | -1.00 / -5.18 | 43.80 / -0.60 | pending | -4.72 / -5.50 | 14.13 / -1.52 | 227 | calibrated | — | out/book_depth_rescore.json#full10__shared_0.015 |
| 2026-08-10 | book_depth_rescore | matrix full10__per_symbol; max_pos=1 trail+8/-4 | pending | -0.53 / -5.20 | 43.94 / -0.60 | pending | -6.22 / -6.96 | 15.36 / -1.56 | 276 | calibrated | — | out/book_depth_rescore.json#full10__per_symbol |
| 2026-08-10 | book_depth_rescore | matrix keep6__shared_0.01; max_pos=1 trail+8/-4 | pending | 2.16 / -4.50 | 57.99 / -1.23 | pending | -14.19 / -14.65 | 18.63 / -1.44 | 471 | calibrated | — | out/book_depth_rescore.json#keep6__shared_0.01 |
| 2026-08-10 | book_depth_rescore | matrix keep6__shared_0.015; max_pos=1 trail+8/-4 | pending | 5.01 / -2.77 | 31.58 / -0.61 | pending | -2.99 / -3.81 | 7.65 / -1.14 | 121 | calibrated | — | out/book_depth_rescore.json#keep6__shared_0.015 |
| 2026-08-10 | book_depth_rescore | matrix keep6__per_symbol; max_pos=1 trail+8/-4 | pending | 4.69 / -2.72 | 32.21 / -0.61 | pending | -4.75 / -5.41 | 9.04 / -1.01 | 174 | calibrated | — | out/book_depth_rescore.json#keep6__per_symbol |
| 2026-08-10 | book_depth_rescore | winner=full10__shared_0.01; gate=FAIL; Δholdout_net=+0.08 | 79.54 / -1.23 | -5.64 / -6.63 | 75.62 / -1.23 | 41.17 / -2.11 | -24.15 / -24.57 | 37.88 / -2.14 | 778 | calibrated | N | out/book_depth_rescore.json |
| 2026-08-10 | churn_sim | No resting-arm cell beat calibrated holdout ($37.80); best resting rest_min=0_improve=0 holdout $7.22 vs legacy $37.88. No live churn. | 34.32 / -4.30 | -10.11 / -12.38 | 30.68 / -4.32 | 10.28 / -3.00 | -24.70 / -24.88 | 7.22 / -3.38 | 679 | calibrated | N | FUTURES_CHURN_SWEEP.md / out/futures_churn_sweep.json |
| 2026-08-10 | depth_vol_exit_flow | depth_grid train-winner=min=0.01_max=0.04; gate=FAIL | 88.29 / -1.23 | -4.29 / -8.09 | 84.00 / -1.23 | 45.84 / -2.72 | -28.51 / -29.34 | 42.33 / -2.74 | 848 | calibrated | N | FUTURES_DEPTH_EXIT_FLOW.md#depth_grid |
| 2026-08-10 | depth_vol_exit_flow | vol_scaled train-winner=vol_k=0.5; gate=FAIL | 20.04 / -0.60 | 3.65 / -1.95 | 19.47 / -0.60 | 4.40 / -1.02 | -1.33 / -1.93 | 4.22 / -1.02 | 68 | calibrated | N | FUTURES_DEPTH_EXIT_FLOW.md#vol_scaled |
| 2026-08-10 | depth_vol_exit_flow | exit train-winner=trail=+8/-4_to=30m_exit_maker_fee; gate=PASS | 92.87 / -1.26 | 6.87 / -4.40 | 88.88 / -1.26 | 53.10 / -1.57 | -5.47 / -9.31 | 49.89 / -1.58 | 723 | calibrated | Y | FUTURES_DEPTH_EXIT_FLOW.md#exit |
| 2026-08-10 | depth_vol_exit_flow | flow train-winner=flow_off; gate=PASS | 116.91 / -1.34 | -16.32 / -17.05 | 110.94 / -1.35 | 58.92 / -1.41 | -28.93 / -29.60 | 54.39 / -1.56 | 1129 | calibrated | Y | FUTURES_DEPTH_EXIT_FLOW.md#flow |
| 2026-08-10 | depth_vol_exit_flow | Holdout gate interest — `trail=+8/-4_to=15m_maker_to=30m`($38.75), `trail=+8/-4_to=15m_exit_maker_fee`($48.14), `trail=+8/-4_to=30m`($39.89), `trail=+8/-4_to=30m_exit_maker_fee`($49.89), `trail=+8/-4_to=45m`($37.83). Still require sensitivity + paper before live. Not applied to systemd. | 116.91 / -1.34 | -16.32 / -17.05 | 110.94 / -1.35 | 58.92 / -1.41 | -28.93 / -29.60 | 54.39 / -1.56 | 1129 | calibrated | Y | out/depth_vol_exit_flow.json |
| 2026-08-10 | promote_gate | ALL exps reviewed; live UNCHANGED. Sim interest: exit to=30m, maker_to=30m, flow_off/looser share — blocked pending N>=30 fills + sensitivity + paper. See FUTURES_PROMOTION_DECISION.md | 79.54 / -1.23 | -5.64 / -6.63 | 75.71 / -1.23 | 41.17 / -2.11 | -24.15 / -24.57 | 37.80 / -2.14 | 778 | calibrated | N | FUTURES_PROMOTION_DECISION.md |
