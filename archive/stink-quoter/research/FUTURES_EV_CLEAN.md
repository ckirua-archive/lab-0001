# Futures EV entry cleaning

**Generated:** 2026-08-11T13:50:30.802075+00:00
**Elapsed:** 776.1s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100
- **Primary substrate:** entry pack `flow_off` + `min_depth=0.012`
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Actions:** full skip · 0.5× · soft EV scale (milder than skip_q=0.5)
- **Cal floor:** ≥80% of baseline calibrated holdout net
- **Live deploy:** unchanged unless dual-clear + cal floor + ll clearly better (ideally ≥0)

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Entry-pack substrate

Knobs `{"profile_min_depth": 0.012, "profile_max_depth": 0.03, "sell_flow_arm": false}`.

| fill | holdout net/dd |
|------|---------------:|
| calibrated | 40.59 / -1.69 |
| live_like | -8.27 / -9.61 |

## Verdict

**NO LIVE PROMOTE — best pack is paper-worthy (cal floor + dual/near-BE ll) but does not clear live_like≥0 promote bar; deploy frozen**

Best `entry_pack_r5__skip_half__skip=-0.048__half=-0.015` knobs={"abs": true, "floor_mult": null, "floor_thr": null, "full_thr": null, "half_thr": -0.015, "mode": "skip_half", "model": "ridge_pnl_usd", "pass5": "ladder", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "skip_thr": -0.048, "substrate": "entry_pack_r5"}. Holdout calibrated 26.63 / -1.31 (Δnet -6.46, cal_frac=0.805, floor_ok=Y); live_like -1.09 / -2.91 (Δnet +9.73). ll_positive=False; paper_worthy=True; promote_eligible=False. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. Pass5 refinement: 96 ladder/exit15m/inv cells. NO LIVE PROMOTE — best pack is paper-worthy (cal floor + dual/near-BE ll) but does not clear live_like≥0 promote bar; deploy frozen.

- **ll≥0?** False
- **paper-worthy?** True
- **promote_eligible?** False (deploy still frozen unless explicitly cleared)

### Best pack

- **label:** `entry_pack_r5__skip_half__skip=-0.048__half=-0.015`
- **knobs:** `{"abs": true, "floor_mult": null, "floor_thr": null, "full_thr": null, "half_thr": -0.015, "mode": "skip_half", "model": "ridge_pnl_usd", "pass5": "ladder", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "skip_thr": -0.048, "substrate": "entry_pack_r5"}`
- **model:** `ridge_pnl_usd`
- **dual_pass vs baseline:** False
- **cal floor (≥80% base):** Y (frac=0.805; floor=$26.48)
- **ll_positive:** False
- **paper_worthy:** True
- **promote_eligible:** False

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 26.63 / -1.31 | -6.46 | +0.59 | N |
| live_like | -1.09 / -2.91 | +9.73 | +8.89 | Y |

## Reference cells

| label | holdout cal | holdout ll | cal≥80% | dual | ll≥0 |
|-------|------------:|-----------:|:-------:|:----:|:----:|
| `entry_pack_flow_off_min012` | 40.59 / -1.69 | -8.27 / -9.61 | Y | Y | N |
| `entry_pack__skip__skip=-0.050` | 36.10 / -1.32 | -5.06 / -5.91 | Y | Y | N |
| `entry_pack__skip__skip_q=0.5__harsh_ref` | 16.92 / -1.25 | 3.23 / -1.93 | N | N | Y |

## Sensitivity (maker_touch_p on near-winners)

| label | p | cal net/dd | fills |
|-------|--:|-----------:|------:|
| `stack_ev_soft_inv_damp_mp2` | 0.5 | 28.47 / -1.21 | 826 |
| `stack_ev_soft_inv_damp_mp2` | 0.7 | 29.64 / -1.21 | 826 |
| `stack_ev_soft_inv_damp_mp2` | 0.9 | 30.98 / -1.21 | 826 |
| `entry_pack__skip_half__skip_q=0.15__half_q=0.3` | 0.5 | 25.21 / -1.31 | 631 |
| `entry_pack__skip_half__skip_q=0.15__half_q=0.3` | 0.7 | 26.57 / -1.31 | 632 |
| `entry_pack__skip_half__skip_q=0.15__half_q=0.3` | 0.9 | 27.99 / -1.31 | 632 |
| `entry_pack__skip__skip=-0.050` | 0.5 | 34.52 / -1.32 | 690 |
| `entry_pack__skip__skip=-0.050` | 0.7 | 36.10 / -1.32 | 690 |
| `entry_pack__skip__skip=-0.050` | 0.9 | 37.91 / -1.31 | 690 |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.015` | 0.5 | 26.09 / -1.32 | 690 |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.015` | 0.7 | 27.21 / -1.32 | 690 |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.015` | 0.9 | 28.63 / -1.31 | 690 |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.015` | 0.5 | 25.39 / -1.31 | 678 |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.015` | 0.7 | 26.63 / -1.31 | 678 |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.015` | 0.9 | 28.18 / -1.31 | 679 |

## Leaderboard (holdout)

| label | pass | train ll | holdout cal | holdout ll | cal≥80% | dual | ll≥0 | paper |
|-------|-----:|---------:|------------:|-----------:|:-------:|:----:|:----:|:-----:|
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.015` | 5 | 5.00 / -4.33 | 26.63 / -1.31 | -1.09 / -2.91 | Y | N | N | Y |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.015` | 4 | 5.23 / -4.33 | 27.21 / -1.32 | -1.14 / -2.92 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.015` | 5 | 5.23 / -4.33 | 27.21 / -1.32 | -1.14 / -2.92 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.015` | 5 | 5.22 / -4.33 | 27.46 / -1.31 | -1.16 / -2.91 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.018` | 5 | 4.53 / -5.12 | 26.73 / -1.31 | -1.33 / -3.43 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.018` | 5 | 4.76 / -5.09 | 27.30 / -1.32 | -1.38 / -3.44 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.018` | 5 | 4.75 / -5.09 | 27.54 / -1.31 | -1.39 / -3.43 | Y | N | N | Y |
| `entry_pack_r5__half__half=-0.010` | 5 | 2.46 / -4.85 | 27.91 / -1.50 | -1.67 / -3.41 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.012` | 5 | 5.66 / -4.33 | 26.71 / -1.53 | -1.68 / -2.77 | Y | N | N | Y |
| `stack_inv_r5__skip_half__skip=-0.050__half=-0.015` | 5 | 2.20 / -4.92 | 28.38 / -1.31 | -1.94 / -2.98 | Y | N | N | Y |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.020` | 4 | 4.40 / -5.20 | 26.94 / -1.32 | -2.01 / -3.44 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.020` | 5 | 4.40 / -5.20 | 26.94 / -1.32 | -2.01 / -3.44 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.020` | 5 | 4.55 / -5.08 | 27.18 / -1.31 | -2.03 / -3.43 | Y | N | N | Y |
| `stack_ev_soft_inv_damp_mp2` | 2 | 0.19 / -5.72 | 29.64 / -1.21 | -2.20 / -3.30 | Y | N | N | Y |
| `stack_exit15m_r5__skip_half__skip=-0.050__half=-0.015` | 5 | 2.24 / -7.15 | 29.51 / -0.96 | -2.22 / -3.32 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.25` | 4 | 3.60 / -4.72 | 27.04 / -1.40 | -2.23 / -3.55 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.35` | 4 | 2.88 / -4.58 | 27.41 / -1.25 | -2.30 / -3.60 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.30` | 4 | 3.06 / -4.55 | 27.30 / -1.23 | -2.32 / -3.56 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=+0.000__f0=0.30` | 5 | 3.06 / -4.55 | 27.30 / -1.23 | -2.32 / -3.56 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.015` | 5 | 5.33 / -4.33 | 27.76 / -1.54 | -2.33 / -3.43 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.25` | 4 | 3.23 / -4.61 | 27.32 / -1.21 | -2.33 / -3.52 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.25` | 5 | 3.23 / -4.61 | 27.32 / -1.21 | -2.33 / -3.52 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.20` | 4 | 3.40 / -4.65 | 27.44 / -1.18 | -2.38 / -3.54 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.20` | 4 | 3.63 / -4.78 | 27.21 / -1.37 | -2.40 / -3.63 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.25` | 4 | 3.34 / -4.33 | 26.62 / -1.09 | -2.42 / -3.54 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.30` | 4 | 3.10 / -4.33 | 26.70 / -1.12 | -2.46 / -3.60 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.35` | 4 | 2.85 / -4.33 | 26.87 / -1.14 | -2.54 / -3.72 | Y | N | N | Y |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.018` | 5 | 4.86 / -5.09 | 27.85 / -1.54 | -2.56 / -3.61 | Y | N | N | Y |
| `stack_inv_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.30` | 5 | -0.39 / -6.16 | 30.57 / -1.24 | -2.60 / -3.69 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.30` | 4 | 3.05 / -4.91 | 27.94 / -1.42 | -2.64 / -3.93 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.40` | 4 | 2.58 / -4.33 | 27.18 / -1.16 | -2.64 / -3.85 | Y | N | N | Y |
| `stack_exit15m_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.25` | 4 | 0.39 / -8.57 | 29.56 / -0.96 | -2.65 / -3.91 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.30` | 4 | 2.71 / -4.88 | 28.21 / -1.24 | -2.72 / -3.91 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.30` | 5 | 2.71 / -4.88 | 28.21 / -1.24 | -2.72 / -3.91 | Y | N | N | Y |
| `stack_exit15m_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.25` | 5 | 0.28 / -8.40 | 29.75 / -0.83 | -2.74 / -3.90 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.35` | 4 | 2.51 / -4.90 | 28.24 / -1.27 | -2.74 / -3.97 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=+0.000__f0=0.35` | 5 | 2.51 / -4.90 | 28.24 / -1.27 | -2.74 / -3.97 | Y | N | N | Y |
| `entry_pack_r5__half__half=-0.015` | 5 | 2.50 / -4.46 | 29.49 / -1.50 | -2.75 / -4.10 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.25` | 4 | 2.90 / -4.84 | 28.26 / -1.21 | -2.75 / -3.90 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=+0.000__f0=0.25` | 5 | 2.90 / -4.84 | 28.26 / -1.21 | -2.75 / -3.90 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.40` | 4 | 2.30 / -5.01 | 28.42 / -1.28 | -2.76 / -4.04 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.25` | 4 | 3.11 / -4.96 | 28.04 / -1.39 | -2.77 / -3.98 | Y | N | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.010__f0=0.25` | 5 | 3.11 / -4.96 | 28.04 / -1.39 | -2.77 / -3.98 | Y | N | N | Y |
| `entry_pack__skip_half__skip_q=0.15__half_q=0.3` | 1 | 4.11 / -4.73 | 26.57 / -1.31 | -2.80 / -4.99 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.30` | 4 | 2.81 / -4.50 | 27.56 / -1.13 | -2.81 / -3.93 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.20` | 4 | 3.19 / -5.07 | 28.28 / -1.36 | -2.86 / -4.01 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.35` | 4 | 2.55 / -4.51 | 27.69 / -1.16 | -2.87 / -4.01 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.40` | 4 | 2.42 / -4.25 | 26.76 / -1.11 | -2.94 / -4.03 | Y | N | N | Y |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.40` | 4 | 2.28 / -4.60 | 27.93 / -1.19 | -2.98 / -4.15 | Y | N | N | Y |
| `entry_pack__skip__skip=-0.050` | 1 | 0.69 / -8.31 | 36.10 / -1.32 | -5.06 / -5.91 | Y | Y | N | Y |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.50` | 4 | 0.02 / -7.08 | 33.53 / -1.47 | -5.17 / -6.25 | Y | Y | N | Y |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.020__f0=0.40` | 5 | 0.15 / -7.19 | 33.61 / -1.42 | -5.47 / -6.48 | Y | Y | N | Y |
| `stack_skip_neg05_inv_damp_mp2` | 2 | -2.12 / -9.17 | 37.10 / -1.31 | -5.94 / -6.78 | Y | Y | N | Y |
| `stack_exit15m__skip__skip=-0.050` | 2 | -3.67 / -12.76 | 38.77 / -0.96 | -6.19 / -6.83 | Y | Y | N | Y |
| `entry_pack_r5__half__half=-0.050` | 5 | -1.48 / -8.58 | 38.24 / -1.37 | -6.77 / -7.74 | Y | Y | N | Y |
| `entry_pack_flow_off_min012` | 0 | -4.64 / -10.27 | 40.59 / -1.69 | -8.27 / -9.61 | Y | Y | N | Y |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.35` | 4 | 2.50 / -5.17 | 28.84 / -1.44 | -3.04 / -4.31 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.35` | 4 | 2.49 / -4.41 | 27.17 / -1.09 | -3.07 / -4.12 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.45` | 4 | 1.98 / -4.78 | 28.30 / -1.21 | -3.11 / -4.31 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.30` | 4 | 2.40 / -5.18 | 29.08 / -1.25 | -3.12 / -4.26 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=+0.000__f0=0.30` | 5 | 2.40 / -5.18 | 29.08 / -1.25 | -3.12 / -4.26 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.45` | 4 | 2.08 / -4.37 | 27.25 / -1.13 | -3.12 / -4.23 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.35` | 4 | 2.18 / -5.25 | 29.09 / -1.27 | -3.12 / -4.29 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.35` | 5 | 2.18 / -5.25 | 29.09 / -1.27 | -3.12 / -4.29 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.30` | 4 | 2.60 / -5.17 | 28.88 / -1.41 | -3.13 / -4.34 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.010__f0=0.30` | 5 | 2.60 / -5.17 | 28.88 / -1.41 | -3.13 / -4.34 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.40` | 4 | 1.96 / -5.31 | 29.19 / -1.30 | -3.17 / -4.38 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=+0.000__f0=0.40` | 5 | 1.96 / -5.31 | 29.19 / -1.30 | -3.17 / -4.38 | Y | N | N | N |
| `entry_pack_force__skip_half__skip=-0.055__half=-0.020` | 4 | 4.66 / -5.08 | 27.47 / -1.55 | -3.20 / -4.00 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.020` | 5 | 4.66 / -5.08 | 27.47 / -1.55 | -3.20 / -4.00 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.35` | 4 | 2.28 / -4.79 | 28.49 / -1.17 | -3.20 / -4.31 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.25` | 4 | 2.70 / -5.23 | 29.05 / -1.38 | -3.20 / -4.34 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.010__f0=0.25` | 5 | 2.70 / -5.23 | 29.05 / -1.38 | -3.20 / -4.34 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.40` | 4 | 2.17 / -4.46 | 27.49 / -1.12 | -3.20 / -4.26 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.45` | 4 | 1.72 / -5.43 | 29.43 / -1.32 | -3.22 / -4.48 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.40` | 4 | 2.00 / -4.92 | 28.68 / -1.20 | -3.29 / -4.42 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.20` | 4 | 2.82 / -5.30 | 29.30 / -1.34 | -3.31 / -4.41 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.45` | 4 | 1.84 / -4.63 | 27.91 / -1.15 | -3.38 / -4.47 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.015__f0=0.25` | 5 | 2.56 / -5.32 | 28.91 / -1.39 | -3.39 / -4.57 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.45` | 4 | 1.70 / -5.07 | 28.98 / -1.23 | -3.42 / -4.58 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.40` | 4 | 1.95 / -5.55 | 29.75 / -1.46 | -3.44 / -4.70 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.40` | 4 | 1.94 / -4.70 | 28.21 / -1.14 | -3.47 / -4.52 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.35` | 4 | 1.89 / -5.54 | 29.90 / -1.28 | -3.48 / -4.62 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=+0.000__f0=0.35` | 5 | 1.89 / -5.54 | 29.90 / -1.28 | -3.48 / -4.62 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.35` | 4 | 2.08 / -5.53 | 29.72 / -1.43 | -3.50 / -4.69 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.010__f0=0.35` | 5 | 2.08 / -5.53 | 29.72 / -1.43 | -3.50 / -4.69 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.40` | 4 | 1.66 / -5.63 | 29.97 / -1.30 | -3.52 / -4.68 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=+0.000__f0=0.40` | 5 | 1.66 / -5.63 | 29.97 / -1.30 | -3.52 / -4.68 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.30` | 4 | 2.21 / -5.56 | 29.82 / -1.40 | -3.54 / -4.67 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.010__f0=0.30` | 5 | 2.21 / -5.56 | 29.82 / -1.40 | -3.54 / -4.67 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.50` | 4 | 1.38 / -5.28 | 29.42 / -1.25 | -3.58 / -4.76 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.50` | 4 | 1.47 / -4.90 | 28.46 / -1.18 | -3.59 / -4.69 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.40` | 4 | 1.75 / -5.20 | 29.42 / -1.21 | -3.59 / -4.70 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.45` | 4 | 1.41 / -5.71 | 30.14 / -1.33 | -3.59 / -4.79 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.25` | 4 | 2.35 / -5.55 | 30.01 / -1.37 | -3.62 / -4.72 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.010__f0=0.25` | 5 | 2.35 / -5.55 | 30.01 / -1.37 | -3.62 / -4.72 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.45` | 4 | 1.61 / -4.91 | 28.58 / -1.17 | -3.63 / -4.68 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.025` | 5 | 4.11 / -5.47 | 28.34 / -1.31 | -3.66 / -4.94 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.50` | 4 | 1.14 / -5.87 | 30.45 / -1.35 | -3.68 / -4.92 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.45` | 4 | 1.45 / -5.36 | 29.68 / -1.24 | -3.70 / -4.83 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.025` | 5 | 4.35 / -5.39 | 28.94 / -1.32 | -3.71 / -4.95 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.015__f0=0.30` | 5 | 2.08 / -5.62 | 29.69 / -1.41 | -3.71 / -4.89 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.025` | 5 | 4.50 / -5.28 | 29.18 / -1.31 | -3.72 / -4.94 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.015__f0=0.25` | 5 | 2.17 / -5.70 | 29.94 / -1.37 | -3.80 / -4.90 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.50` | 4 | 1.25 / -5.15 | 29.06 / -1.20 | -3.83 / -4.91 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.45` | 4 | 1.40 / -5.93 | 30.65 / -1.48 | -3.84 / -5.08 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.40` | 4 | 1.39 / -5.89 | 30.73 / -1.31 | -3.85 / -4.98 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=+0.000__f0=0.40` | 5 | 1.39 / -5.89 | 30.73 / -1.31 | -3.85 / -4.98 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.50` | 4 | 1.13 / -5.54 | 30.04 / -1.27 | -3.86 / -5.01 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.40` | 4 | 1.56 / -5.88 | 30.55 / -1.45 | -3.87 / -5.05 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.010__f0=0.40` | 5 | 1.56 / -5.88 | 30.55 / -1.45 | -3.87 / -5.05 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.45` | 4 | 1.40 / -5.15 | 29.24 / -1.19 | -3.87 / -4.92 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.35` | 4 | 1.72 / -5.88 | 30.59 / -1.42 | -3.88 / -5.00 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.010__f0=0.35` | 5 | 1.72 / -5.88 | 30.59 / -1.42 | -3.88 / -5.00 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.45` | 4 | 1.13 / -6.00 | 30.86 / -1.34 | -3.91 / -5.07 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.30` | 4 | 1.89 / -5.85 | 30.71 / -1.39 | -3.93 / -5.02 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.010__f0=0.30` | 5 | 1.89 / -5.85 | 30.71 / -1.39 | -3.93 / -5.02 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.45` | 4 | 1.22 / -5.61 | 30.35 / -1.25 | -3.98 / -5.08 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.025` | 5 | 2.99 / -5.51 | 27.56 / -1.33 | -4.01 / -4.98 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.50` | 4 | 0.86 / -6.12 | 31.09 / -1.36 | -4.02 / -5.20 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.020__f0=0.25` | 5 | 2.01 / -5.79 | 29.86 / -1.39 | -4.03 / -5.17 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.015__f0=0.35` | 5 | 1.60 / -5.94 | 30.47 / -1.43 | -4.04 / -5.20 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.50` | 4 | 1.04 / -5.40 | 29.67 / -1.22 | -4.05 / -5.10 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.015__f0=0.30` | 5 | 1.71 / -5.99 | 30.65 / -1.39 | -4.09 / -5.19 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.50` | 4 | 0.89 / -5.80 | 30.67 / -1.28 | -4.12 / -5.23 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.015__f0=0.25` | 5 | 1.84 / -6.00 | 30.90 / -1.36 | -4.19 / -5.25 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.40` | 4 | 1.23 / -6.21 | 31.36 / -1.44 | -4.21 / -5.33 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.010__f0=0.40` | 5 | 1.23 / -6.21 | 31.36 / -1.44 | -4.21 / -5.33 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.45` | 4 | 0.89 / -6.24 | 31.55 / -1.34 | -4.22 / -5.35 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.45` | 4 | 1.05 / -6.24 | 31.39 / -1.47 | -4.23 / -5.40 | Y | N | N | N |
| `stack_exit15m__skip_half__skip_q=0.15__half_q=0.3` | 2 | 0.04 / -8.88 | 29.16 / -0.96 | -4.23 / -5.35 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.35` | 4 | 1.42 / -6.16 | 31.42 / -1.41 | -4.24 / -5.33 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.010__f0=0.35` | 5 | 1.42 / -6.16 | 31.42 / -1.41 | -4.24 / -5.33 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.50` | 4 | 0.85 / -6.33 | 31.55 / -1.50 | -4.24 / -5.47 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.50` | 4 | 0.85 / -5.62 | 30.27 / -1.23 | -4.27 / -5.31 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.50` | 4 | 0.61 / -6.38 | 31.74 / -1.37 | -4.31 / -5.45 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.020__f0=0.30` | 5 | 1.56 / -6.08 | 30.57 / -1.41 | -4.32 / -5.44 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.015__f0=0.40` | 5 | 1.12 / -6.26 | 31.25 / -1.45 | -4.36 / -5.52 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.50` | 4 | 0.68 / -6.03 | 31.28 / -1.29 | -4.37 / -5.46 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.015__f0=0.35` | 5 | 1.26 / -6.29 | 31.36 / -1.42 | -4.39 / -5.48 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.020__f0=0.25` | 5 | 1.64 / -6.18 | 30.90 / -1.37 | -4.40 / -5.45 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.015__f0=0.30` | 5 | 1.41 / -6.27 | 31.55 / -1.38 | -4.46 / -5.52 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.40` | 4 | 0.96 / -6.47 | 32.12 / -1.43 | -4.55 / -5.63 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.010__f0=0.40` | 5 | 0.96 / -6.47 | 32.12 / -1.43 | -4.55 / -5.63 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.45` | 4 | 0.74 / -6.54 | 32.13 / -1.46 | -4.55 / -5.66 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.000__f0=0.50` | 4 | 0.39 / -6.60 | 32.37 / -1.37 | -4.59 / -5.71 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.020__f0=0.35` | 5 | 1.12 / -6.37 | 31.29 / -1.43 | -4.60 / -5.72 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=-0.010__f0=0.50` | 4 | 0.53 / -6.59 | 32.23 / -1.49 | -4.60 / -5.76 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.020__f0=0.30` | 5 | 1.22 / -6.44 | 31.54 / -1.39 | -4.66 / -5.70 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.015__f0=0.40` | 5 | 0.81 / -6.59 | 32.07 / -1.44 | -4.69 / -5.78 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.015__f0=0.35` | 5 | 0.98 / -6.55 | 32.19 / -1.40 | -4.73 / -5.79 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.020__f0=0.25` | 5 | 1.35 / -6.46 | 31.86 / -1.35 | -4.77 / -5.77 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=-0.010__f0=0.45` | 4 | 0.49 / -6.77 | 32.83 / -1.45 | -4.86 / -5.94 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=-0.020__f0=0.40` | 5 | 0.68 / -6.66 | 32.00 / -1.45 | -4.88 / -6.00 | Y | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=-0.010__f0=0.50` | 4 | 0.26 / -6.87 | 32.90 / -1.48 | -4.89 / -6.00 | Y | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.025` | 5 | 4.61 / -5.28 | 29.49 / -1.55 | -4.89 / -5.79 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.020__f0=0.35` | 5 | 0.80 / -6.71 | 32.19 / -1.41 | -4.92 / -5.96 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.020__f0=0.30` | 5 | 0.95 / -6.70 | 32.44 / -1.38 | -5.00 / -6.01 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.015__f0=0.40` | 5 | 0.55 / -6.83 | 32.84 / -1.43 | -5.00 / -6.06 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.050__hi=-0.020__f0=0.40` | 5 | 0.38 / -6.97 | 32.83 / -1.43 | -5.18 / -6.22 | Y | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.055__hi=-0.020__f0=0.35` | 5 | 0.55 / -6.95 | 33.02 / -1.40 | -5.23 / -6.24 | Y | N | N | N |
| `entry_pack_r5__half__half=-0.030` | 5 | -0.05 / -6.80 | 32.45 / -1.50 | -5.55 / -6.74 | Y | N | N | N |
| `entry_pack__skip__skip_q=0.5__harsh_ref` | 1 | 0.31 / -7.23 | 16.92 / -1.25 | 3.23 / -1.93 | N | N | Y | N |
| `entry_pack__soft__soft_lo=-0.028__hi=+0.007__f0=0.00` | 1 | 9.00 / -4.33 | 16.51 / -0.97 | 1.99 / -1.09 | N | N | Y | N |
| `entry_pack__soft__soft_lo=-0.030__hi=+0.000__f0=0.00` | 1 | 8.60 / -4.33 | 18.29 / -1.09 | 1.45 / -1.51 | N | N | Y | N |
| `entry_pack__soft__soft_lo=+0.000__hi=+0.050__f0=0.00` | 1 | 6.11 / -3.06 | 4.97 / -0.20 | 1.00 / -0.76 | N | N | Y | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=+0.000__f0=0.15` | 3 | 6.32 / -4.33 | 21.05 / -1.10 | 0.42 / -1.68 | N | N | Y | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=+0.010__f0=0.15` | 3 | 6.54 / -4.33 | 19.43 / -0.95 | 0.42 / -1.53 | N | N | Y | N |
| `entry_pack__soft__soft_lo=-0.050__hi=+0.020__f0=0.00` | 1 | 6.57 / -4.20 | 18.77 / -0.84 | 0.06 / -1.90 | N | N | Y | N |
| `entry_pack_refine__soft__soft_lo=-0.035__hi=+0.010__f0=0.15` | 3 | 6.10 / -4.33 | 20.45 / -0.97 | 0.01 / -1.85 | N | N | Y | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.010` | 5 | 4.94 / -4.33 | 25.07 / -1.31 | 0.00 / -2.38 | N | N | Y | N |
| `entry_pack__skip_half__skip=-0.050__half=-0.010` | 1 | 5.17 / -4.33 | 25.62 / -1.32 | -0.05 / -2.39 | N | N | N | N |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.010` | 4 | 5.17 / -4.33 | 25.62 / -1.32 | -0.05 / -2.39 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.010` | 5 | 5.17 / -4.33 | 25.62 / -1.32 | -0.05 / -2.39 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.035__hi=+0.020__f0=0.15` | 3 | 6.17 / -4.19 | 18.90 / -0.82 | -0.06 / -1.60 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.010` | 5 | 5.18 / -4.33 | 25.88 / -1.31 | -0.07 / -2.38 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=+0.000__f0=0.20` | 3 | 5.68 / -4.33 | 22.19 / -1.10 | -0.09 / -1.88 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=+0.010__f0=0.20` | 3 | 5.88 / -4.33 | 20.67 / -0.96 | -0.09 / -1.82 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.035__hi=+0.000__f0=0.15` | 3 | 5.79 / -4.33 | 22.13 / -1.10 | -0.10 / -2.16 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.005` | 5 | 4.43 / -4.33 | 24.39 / -1.10 | -0.12 / -2.48 | N | N | N | N |
| `entry_pack_force__skip_half__skip=-0.050__half=-0.005` | 4 | 4.66 / -4.33 | 24.96 / -1.10 | -0.13 / -2.50 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.005` | 5 | 4.66 / -4.33 | 24.96 / -1.10 | -0.13 / -2.50 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.005` | 5 | 4.67 / -4.33 | 25.21 / -1.10 | -0.15 / -2.49 | N | N | N | N |
| `entry_pack__soft__soft_lo=-0.042__hi=-0.008__f0=0.00` | 1 | 5.74 / -4.33 | 22.49 / -1.26 | -0.19 / -3.14 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=+0.020__f0=0.20` | 3 | 5.87 / -4.19 | 19.25 / -0.81 | -0.24 / -1.77 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.040__hi=+0.010__f0=0.15` | 3 | 5.59 / -4.33 | 21.59 / -0.98 | -0.29 / -2.16 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.040__hi=+0.020__f0=0.15` | 3 | 5.74 / -4.20 | 19.98 / -0.84 | -0.31 / -1.88 | N | N | N | N |
| `entry_pack_force__skip_half__skip=-0.045__half=-0.010` | 4 | 3.83 / -4.33 | 24.22 / -1.33 | -0.35 / -2.42 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.010` | 5 | 3.83 / -4.33 | 24.22 / -1.33 | -0.35 / -2.42 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.012` | 5 | 5.33 / -4.33 | 25.59 / -1.31 | -0.44 / -2.63 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.005` | 5 | 3.64 / -4.33 | 23.55 / -1.09 | -0.47 / -2.53 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.050__half=-0.012` | 5 | 5.56 / -4.33 | 26.17 / -1.32 | -0.49 / -2.64 | N | N | N | N |
| `entry_pack__soft__soft_lo=-0.050__hi=+0.000__f0=0.00` | 1 | 5.65 / -4.33 | 22.93 / -1.10 | -0.50 / -2.76 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.052__half=-0.012` | 5 | 5.55 / -4.33 | 26.40 / -1.31 | -0.51 / -2.47 | N | N | N | N |
| `entry_pack_refine__soft__soft_lo=-0.030__hi=-0.010__f0=0.15` | 3 | 6.14 / -4.33 | 22.71 / -1.37 | -0.58 / -2.31 | N | N | N | N |
| `entry_pack__soft__soft_lo=-0.030__hi=+0.020__f0=0.25` | 1 | 5.21 / -4.20 | 20.59 / -0.84 | -0.75 / -2.12 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.20` | 4 | 4.99 / -4.33 | 22.71 / -0.99 | -0.76 / -2.34 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.20` | 4 | 5.13 / -4.21 | 21.19 / -0.88 | -0.78 / -2.08 | N | N | N | N |
| `entry_pack__skip_half__skip=-0.030__half=+0.000` | 1 | 6.17 / -4.33 | 18.49 / -1.09 | -0.79 / -2.83 | N | N | N | N |
| `entry_pack_refine__skip_half__skip=-0.030__half=+0.000` | 3 | 6.17 / -4.33 | 18.49 / -1.09 | -0.79 / -2.83 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.012` | 5 | 4.22 / -4.33 | 24.77 / -1.33 | -0.79 / -2.63 | N | N | N | N |
| `entry_pack__skip_half__skip_q=0.2__half_q=0.35` | 1 | 4.80 / -4.74 | 23.69 / -1.31 | -0.84 / -3.62 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.20` | 4 | 4.61 / -4.33 | 24.36 / -1.15 | -0.93 / -2.67 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=+0.000` | 5 | 3.93 / -4.33 | 23.21 / -1.10 | -1.01 / -2.67 | N | N | N | N |
| `entry_pack__skip_half__skip=-0.050__half=+0.000` | 1 | 4.16 / -4.33 | 23.78 / -1.10 | -1.02 / -2.69 | N | N | N | N |
| `entry_pack_force__skip_half__skip=-0.050__half=+0.000` | 4 | 4.16 / -4.33 | 23.78 / -1.10 | -1.02 / -2.69 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.050__half=+0.000` | 5 | 4.16 / -4.33 | 23.78 / -1.10 | -1.02 / -2.69 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.052__half=+0.000` | 5 | 4.18 / -4.33 | 24.02 / -1.10 | -1.04 / -2.68 | N | N | N | N |
| `entry_pack__soft__soft_lo=-0.034__hi=-0.001__f0=0.25` | 1 | 4.63 / -4.33 | 24.26 / -1.16 | -1.04 / -2.49 | N | N | N | N |
| `entry_pack__soft__soft_lo=-0.010__hi=+0.050__f0=0.25` | 1 | 5.21 / -2.72 | 14.75 / -0.46 | -1.08 / -1.85 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.20` | 4 | 4.78 / -4.22 | 22.15 / -0.91 | -1.16 / -2.32 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.20` | 4 | 4.58 / -4.33 | 23.71 / -1.02 | -1.22 / -2.60 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.25` | 4 | 4.39 / -4.33 | 23.83 / -1.03 | -1.23 / -2.52 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.010` | 5 | 5.29 / -4.33 | 26.16 / -1.53 | -1.24 / -2.53 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.25` | 4 | 4.52 / -4.22 | 22.40 / -0.93 | -1.24 / -2.38 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.055__half=-0.005` | 5 | 4.77 / -4.33 | 25.49 / -1.09 | -1.32 / -2.49 | N | N | N | N |
| `entry_pack_force__skip_half__skip=-0.045__half=+0.000` | 4 | 3.19 / -4.33 | 22.40 / -1.09 | -1.36 / -2.72 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=+0.000` | 5 | 3.19 / -4.33 | 22.40 / -1.09 | -1.36 / -2.72 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.25` | 4 | 4.03 / -4.33 | 25.38 / -1.18 | -1.38 / -2.83 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.015` | 5 | 3.88 / -4.33 | 25.79 / -1.33 | -1.44 / -2.95 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.20` | 4 | 4.16 / -4.33 | 25.40 / -1.17 | -1.47 / -2.95 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.20` | 4 | 4.44 / -4.23 | 23.12 / -0.94 | -1.52 / -2.58 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.25` | 4 | 4.19 / -4.23 | 23.30 / -0.96 | -1.61 / -2.71 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.20` | 4 | 4.21 / -4.33 | 24.71 / -1.04 | -1.63 / -2.84 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.25` | 4 | 4.01 / -4.33 | 24.76 / -1.06 | -1.66 / -2.86 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.018` | 5 | 3.41 / -4.99 | 25.92 / -1.33 | -1.68 / -3.47 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.30` | 4 | 3.78 / -4.33 | 24.95 / -1.08 | -1.70 / -2.95 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.30` | 4 | 3.91 / -4.23 | 23.61 / -0.98 | -1.71 / -2.85 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=-0.010__f0=0.20` | 4 | 4.14 / -4.53 | 26.13 / -1.38 | -1.83 / -3.33 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.000__f0=0.30` | 4 | 3.46 / -4.33 | 26.39 / -1.22 | -1.84 / -3.16 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.20` | 4 | 4.14 / -4.24 | 24.08 / -0.96 | -1.87 / -2.92 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.000__f0=0.25` | 4 | 3.61 / -4.33 | 26.35 / -1.20 | -1.89 / -3.15 | N | N | N | N |
| `entry_pack_r5__soft__soft_lo=-0.045__hi=+0.000__f0=0.25` | 5 | 3.61 / -4.33 | 26.35 / -1.20 | -1.89 / -3.15 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.000__f0=0.20` | 4 | 3.75 / -4.41 | 26.44 / -1.18 | -1.93 / -3.20 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.25` | 4 | 3.88 / -4.24 | 24.22 / -0.98 | -1.94 / -3.00 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.048__half=-0.020` | 5 | 4.17 / -5.27 | 26.34 / -1.31 | -1.96 / -3.43 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.010__f0=0.20` | 4 | 3.87 / -4.33 | 25.69 / -1.05 | -2.03 / -3.16 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.010__f0=0.25` | 4 | 3.66 / -4.33 | 25.71 / -1.08 | -2.04 / -3.20 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.30` | 4 | 3.60 / -4.24 | 24.45 / -1.01 | -2.05 / -3.15 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.010__f0=0.30` | 4 | 3.43 / -4.33 | 25.82 / -1.10 | -2.10 / -3.29 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.010__f0=0.35` | 4 | 3.18 / -4.33 | 26.06 / -1.12 | -2.17 / -3.40 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.35` | 4 | 3.30 / -4.23 | 24.83 / -1.03 | -2.18 / -3.31 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.055__half=+0.000` | 5 | 4.27 / -4.33 | 24.31 / -1.09 | -2.19 / -3.32 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.25` | 4 | 3.59 / -4.24 | 25.11 / -1.00 | -2.27 / -3.32 | N | N | N | N |
| `entry_pack_r5__skip_half__skip=-0.045__half=-0.020` | 5 | 3.05 / -5.16 | 25.56 / -1.33 | -2.31 / -3.47 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.30` | 4 | 3.31 / -4.24 | 25.31 / -1.03 | -2.36 / -3.42 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.045__hi=+0.020__f0=0.35` | 4 | 3.01 / -4.24 | 25.61 / -1.06 | -2.50 / -3.59 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.040__hi=+0.020__f0=0.40` | 4 | 2.69 / -4.24 | 26.04 / -1.08 | -2.65 / -3.77 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.055__hi=+0.020__f0=0.30` | 4 | 3.04 / -4.25 | 26.14 / -1.05 | -2.67 / -3.72 | N | N | N | N |
| `entry_pack_force__soft__soft_lo=-0.050__hi=+0.020__f0=0.35` | 4 | 2.74 / -4.25 | 26.40 / -1.08 | -2.78 / -3.84 | N | N | N | N |
| `entry_pack__skip__skip_q=0.3` | 1 | 7.89 / -4.33 | 22.65 / -1.31 | -3.20 / -4.40 | N | N | N | N |
| `entry_pack__skip__skip_q=0.25` | 1 | 4.78 / -5.38 | 24.45 / -1.32 | -4.12 / -5.68 | N | N | N | N |

## Process notes

- Ridge EV fit on train **live_like** fills from entry-pack substrate only.
- Train-select top-K on live_like net; holdout both fills.
- Soft scale maps EV∈[floor,full] → size∈[floor_mult,1] continuously.
- Optional stacks: exit_15m + mild EV; EV×inventory damp (light, not main grid).
- Harsh skip_q=0.5 kept as contrast reference (known cal crush).

## Artifacts

- JSON: [`out/futures_ev_clean.json`](out/futures_ev_clean.json)
- Equity: [`out/futures_ev_clean_equity.npz`](out/futures_ev_clean_equity.npz)
- Notebook: [`notebooks/futures_ev_clean.ipynb`](notebooks/futures_ev_clean.ipynb)

**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).
