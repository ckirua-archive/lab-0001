# Futures exit microstructure

**Scope:** timeout×trail interaction, early flatten, scale-out / partial TP, resting-arm cancel (book/flow flip). Offline only — no live deploy unless holdout `live_like` goes positive (default **NO LIVE PROMOTE**).

**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Book:** live10, max_pos=1, trail +8/−4, depth [0.01, 0.03] (gate substrate noted)
**Fill profiles:** calibrated + live_like
**Generated:** 2026-08-10T15:28:10.604151+00:00 (338.3s)

## Baseline (live twin)

- knobs: trail +8/−4, `exit_horizon_m=30`, flow on, depth [0.01, 0.03]
- holdout calibrated: 33.09 / -1.90
- holdout live_like: -10.82 / -11.80
- train calibrated: 75.24 / -2.18

## Results (all cells)

| label | family | substrate | train cal | holdout cal | holdout ll | cal fills | gate cal | gate ll | dual | ll>0 |
|-------|--------|-----------|----------:|------------:|-----------:|----------:|:--------:|:-------:|:----:|:----:|
| `baseline_to=30m` | baseline | live_twin | 75.24 / -2.18 | 33.09 / -1.90 | -10.82 / -11.80 | 803 | N | N | N | N |
| `horizon_15m` | horizon | live_twin | 76.15 / -2.00 | 36.16 / -1.41 | -11.57 / -11.97 | 816 | Y | N | N | N |
| `horizon_30m` | horizon | live_twin | 75.24 / -2.18 | 33.09 / -1.90 | -10.82 / -11.80 | 803 | N | N | N | N |
| `horizon_45m` | horizon | live_twin | 73.62 / -4.73 | 32.76 / -1.75 | -7.10 / -9.25 | 795 | N | Y | N | N |
| `horizon_60m` | horizon | live_twin | 74.11 / -4.72 | 32.06 / -2.22 | -5.66 / -9.27 | 787 | N | Y | N | N |
| `early_flat_10m_to=30m` | early_flatten | live_twin | 77.23 / -2.12 | 35.34 / -1.35 | -13.87 / -14.27 | 827 | Y | N | N | N |
| `early_flat_15m_to=30m` | early_flatten | live_twin | 76.15 / -2.00 | 36.16 / -1.41 | -11.57 / -11.97 | 816 | Y | N | N | N |
| `early_flat_20m_to=30m` | early_flatten | live_twin | 75.37 / -2.17 | 34.73 / -1.21 | -11.16 / -11.70 | 815 | Y | N | N | N |
| `early_flat_10m_to=45m` | early_flatten | live_twin | 77.23 / -2.12 | 35.34 / -1.35 | -13.87 / -14.27 | 827 | Y | N | N | N |
| `early_flat_15m_to=45m` | early_flatten | live_twin | 76.15 / -2.00 | 36.16 / -1.41 | -11.57 / -11.97 | 816 | Y | N | N | N |
| `early_flat_20m_to=45m` | early_flatten | live_twin | 75.37 / -2.17 | 34.73 / -1.21 | -11.16 / -11.70 | 815 | Y | N | N | N |
| `underwater_4bps_to=30m` | underwater | live_twin | 76.59 / -0.61 | 36.10 / -0.50 | -29.06 / -29.08 | 893 | Y | N | N | N |
| `underwater_8bps_to=30m` | underwater | live_twin | 77.09 / -0.86 | 36.09 / -0.56 | -28.02 / -28.04 | 884 | Y | N | N | N |
| `underwater_12bps_to=30m` | underwater | live_twin | 77.55 / -0.74 | 35.73 / -0.65 | -26.42 / -26.46 | 877 | Y | N | N | N |
| `scale_act_frac=0.3_to=30m` | scale_out | live_twin | 48.93 / -2.34 | 19.23 / -1.93 | -19.92 / -20.66 | 803 | N | N | N | N |
| `scale_act_frac=0.5_to=30m` | scale_out | live_twin | 31.39 / -3.16 | 9.99 / -1.95 | -25.98 / -26.62 | 803 | N | N | N | N |
| `scale_act_frac=0.7_to=30m` | scale_out | live_twin | 13.85 / -4.13 | 0.74 / -2.90 | -32.05 / -32.58 | 803 | N | N | N | N |
| `partial_tp_4bps_frac=0.5_to=30m` | partial_tp | live_twin | 25.45 / -2.79 | 8.23 / -1.68 | -26.82 / -27.34 | 803 | N | N | N | N |
| `partial_tp_6bps_frac=0.5_to=30m` | partial_tp | live_twin | 28.36 / -2.87 | 9.57 / -1.64 | -25.54 / -26.11 | 803 | N | N | N | N |
| `partial_tp_8bps_frac=0.5_to=30m` | partial_tp | live_twin | 31.39 / -3.16 | 9.99 / -1.95 | -25.98 / -26.62 | 803 | N | N | N | N |
| `arm_cancel_adv_5bps` | arm_cancel | live_twin | 22.61 / -4.47 | 4.59 / -3.47 | -18.57 / -19.38 | 724 | N | N | N | N |
| `arm_cancel_adv_10bps` | arm_cancel | live_twin | 22.61 / -4.47 | 4.60 / -3.47 | -18.56 / -19.37 | 725 | N | N | N | N |
| `arm_cancel_adv_15bps` | arm_cancel | live_twin | 22.88 / -4.47 | 4.59 / -3.47 | -18.56 / -19.37 | 724 | N | N | N | N |
| `arm_cancel_gate_fail` | arm_cancel | live_twin | 23.07 / -4.47 | 5.21 / -3.47 | -18.56 / -19.37 | 726 | N | N | N | N |
| `arm_cancel_adv10_gate_fail` | arm_cancel | live_twin | 22.61 / -4.47 | 4.60 / -3.47 | -18.56 / -19.37 | 725 | N | N | N | N |
| `combo_to=30m_early=15m` | combo | live_twin | 76.15 / -2.00 | 36.16 / -1.41 | -11.57 / -11.97 | 816 | Y | N | N | N |
| `combo_to=45m_early=20m` | combo | live_twin | 75.37 / -2.17 | 34.73 / -1.21 | -11.16 / -11.70 | 815 | Y | N | N | N |
| `combo_to=60m_early=20m` | combo | live_twin | 75.37 / -2.17 | 34.73 / -1.21 | -11.16 / -11.70 | 815 | Y | N | N | N |
| `combo_to=30m_scale0.5_early15` | combo | live_twin | 31.55 / -3.19 | 12.68 / -1.54 | -27.09 / -27.34 | 816 | N | N | N | N |
| `combo_to=45m_partial6_early20` | combo | live_twin | 27.91 / -2.82 | 10.81 / -1.01 | -26.09 / -26.37 | 815 | N | N | N | N |
| `combo_to=30m_uw8_arm_adv10` | combo | live_twin | 26.43 / -1.97 | 12.58 / -1.11 | -24.59 / -24.64 | 869 | N | N | N | N |
| `gate_stack_horizon_15m` | gate_stack | flow_off_mindepth_0.012 | 90.43 / -1.85 | 43.52 / -0.96 | -6.71 / -7.74 | 760 | Y | Y | Y | N |
| `gate_stack_horizon_30m` | gate_stack | flow_off_mindepth_0.012 | 90.90 / -1.75 | 40.59 / -1.69 | -8.27 / -9.61 | 749 | Y | Y | Y | N |
| `gate_stack_horizon_45m` | gate_stack | flow_off_mindepth_0.012 | 91.57 / -1.28 | 38.60 / -1.64 | -8.59 / -11.17 | 741 | Y | Y | Y | N |
| `gate_stack_early15_to30` | gate_stack | flow_off_mindepth_0.012 | 90.43 / -1.85 | 43.52 / -0.96 | -6.71 / -7.74 | 760 | Y | Y | Y | N |
| `gate_stack_scale0.5_to30` | gate_stack | flow_off_mindepth_0.012 | 40.92 / -1.96 | 14.83 / -1.87 | -24.09 / -24.42 | 749 | N | N | N | N |
| `gate_stack_arm_adv10_to30` | gate_stack | flow_off_mindepth_0.012 | 22.92 / -3.64 | 12.72 / -3.00 | -10.03 / -11.20 | 664 | N | Y | N | N |

## Family winners (train-selected by calibrated train net)

- **arm_cancel:** `arm_cancel_gate_fail` holdout cal 5.21 / -3.47 / ll -18.56 / -19.37 (dual=False, Δll_net=-7.743642184685898)
- **combo:** `combo_to=30m_early=15m` holdout cal 36.16 / -1.41 / ll -11.57 / -11.97 (dual=False, Δll_net=-0.7507879580120225)
- **early_flatten:** `early_flat_10m_to=30m` holdout cal 35.34 / -1.35 / ll -13.87 / -14.27 (dual=False, Δll_net=-3.0517249711585563)
- **gate_stack:** `gate_stack_horizon_45m` holdout cal 38.60 / -1.64 / ll -8.59 / -11.17 (dual=True, Δll_net=2.2333762248687385)
- **horizon:** `horizon_15m` holdout cal 36.16 / -1.41 / ll -11.57 / -11.97 (dual=False, Δll_net=-0.7507879580120225)
- **partial_tp:** `partial_tp_8bps_frac=0.5_to=30m` holdout cal 9.99 / -1.95 / ll -25.98 / -26.62 (dual=False, Δll_net=-15.163873542659912)
- **scale_out:** `scale_act_frac=0.3_to=30m` holdout cal 19.23 / -1.93 / ll -19.92 / -20.66 (dual=False, Δll_net=-9.098324125595953)
- **underwater:** `underwater_12bps_to=30m` holdout cal 35.73 / -0.65 / ll -26.42 / -26.46 (dual=False, Δll_net=-15.5961266915567)

## Findings

### Live-twin exit knobs only (no entry-gate stack)

- **No dual-pass cell.** Calibrated-only wins (shorter timeout / early flatten) lose or flat on live_like; longer horizons (45–60m) improve live_like net/DD but fail calibrated net+DD vs 30m baseline.
- Best live_like Δnet on live-twin: `horizon_60m` → -5.66 / -9.27 (Δll_net=5.159067232962058).
- **Early flatten** ≈ forcing a shorter effective timeout when trail never arms (avg hold already ~2–6m); does not unlock new edge.
- **Underwater flatten** improves calibrated DD but collapses live_like (large fee/churn tax).
- **Scale-out / partial TP** cut winners under taker exit fees → large net loss both fills.
- **Arm cancel (adverse mid / gate fail)** enables resting model; fill count drops and both fills worsen vs fill-first baseline.

### Entry-gate substrate (`flow_off` + `min_depth=0.012`)

- Dual-passes holdout under both fills for horizons 15/30/45m (and early15≡timeout15).
- Best dual by live_like: **`gate_stack_horizon_15m`** (cal $43.52/−0.96; ll −$6.71/−7.74 vs base −$10.82/−11.80).
- live_like remains **negative** → does not clear live-promote bar.

## Best candidate

- **label:** `gate_stack_horizon_15m`
- **substrate:** flow_off_mindepth_0.012
- **knobs:** `{"exit_horizon_m": 15, "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}`
- **sim_kwargs:** `{}`
- holdout calibrated: 43.52 / -0.96
- holdout live_like: -6.71 / -7.74
- clear_dual: True
- live_like_positive: False

## Sensitivity (maker_touch_p, calibrated)

Baseline column is live-twin depth [0.01,0.03] / flow on / exit 30m at the same `maker_touch_p`.

| p | holdout net/dd | baseline net/dd | gate |
|--:|---------------:|----------------:|:----:|
| 0.5 | 41.77 / -0.98 | 31.25 / -1.92 | Y |
| 0.7 | 43.52 / -0.96 | 33.09 / -1.90 | Y |
| 0.9 | 45.48 / -0.96 | 35.17 / -1.87 | Y |

## PROMOTION note

**Verdict: NO LIVE PROMOTE**

Best `gate_stack_horizon_15m` substrate=flow_off_mindepth_0.012 knobs={"exit_horizon_m": 15, "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}. Holdout calibrated 43.52 / -0.96 (dual-pass Y); live_like -6.71 / -7.74 (still negative). Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. Pure live-twin: zero dual-pass; best ll Δnet `horizon_60m` -5.66 / -9.27 (Δll=5.16) fails calibrated. Scale-out / partial-TP / arm-cancel hurt both fills. Early flatten ≈ shorter timeout. NO LIVE PROMOTE (live_like not positive).

- live_like holdout **not positive** (best dual still −$6.71).
- Do **not** change live exit timeout / trail / cancel logic from this probe.
- Paper-only stack (unchanged vs entry-gates): `flow_off` + `min_depth=0.012`; optional exit 15m on that substrate only (not live).

### Sim hooks added

- `exit_early_flatten_m` / `exit_underwater_flatten_bps` (trail unarmed flatten)
- `exit_scale_on_activate` / `exit_partial_tp_bps` (partial scale-out under trail)
- `arm_cancel_adverse_bps` / `arm_cancel_on_gate_fail` (resting-arm disarm)

Live systemd / `futures_live_params` **unchanged** by this probe.

