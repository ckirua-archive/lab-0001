# Futures entry gates

**Generated:** 2026-08-10T14:57:44.055255+00:00
**Elapsed:** 689.9s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Trail:** +8/−4 (fixed)
- **Exit:** `exit_horizon_m=30` (current live baseline)
- **Capital:** equity $100, max_positions=1
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Live deploy:** unchanged unless dual-pass + sensitivity clear

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Verdict

**NO LIVE PROMOTE (clear sim dual-pass + sensitivity; deploy frozen pending paper soak / Phase 7)**

Best `combo_flow_off_mindepth_0.012` knobs={"profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}. Holdout calibrated 40.59 / -1.69 (Δnet +7.50, ΔDD +0.21, gate=Y); live_like -8.27 / -9.61 (Δnet +2.56, ΔDD +2.19, gate=Y). Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. Clear dual-pass (ll Δnet≥$0.5): True. NO LIVE PROMOTE (clear sim dual-pass + sensitivity; deploy frozen pending paper soak / Phase 7).

### Best candidate

- **label:** `combo_flow_off_mindepth_0.012`
- **family / pass:** combo / 2
- **knobs:** `{"profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}`
- **dual_pass:** True

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 40.59 / -1.69 | +7.50 | +0.21 | Y |
| live_like | -8.27 / -9.61 | +2.56 | +2.19 | Y |

## Depth camps

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `depth_min=0.01_max=0.025` | 67.27 / -1.82 | 31.55 / -1.33 | -12.20 / -13.18 | N | N | N |
| `depth_min=0.008_max=0.03` | 66.19 / -2.48 | 33.27 / -2.00 | -21.65 / -22.01 | N | N | N |
| `depth_min=0.012_max=0.03` | 63.97 / -1.75 | 26.92 / -1.99 | -3.05 / -5.52 | N | Y | N |
| `depth_min=0.008_max=0.025` | 60.52 / -2.46 | 31.40 / -1.95 | -23.13 / -23.47 | N | N | N |
| `depth_min=0.012_max=0.025` | 55.84 / -1.75 | 25.59 / -1.38 | -3.31 / -5.85 | N | Y | N |
| `depth_min=0.015_max=0.03` | 42.18 / -1.28 | 13.42 / -1.31 | -1.72 / -3.88 | N | Y | N |
| `depth_min=0.015_max=0.025` | 34.50 / -1.27 | 11.55 / -1.31 | -1.86 / -3.22 | N | Y | N |

## Flow arm

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `flow_off` | 99.79 / -2.89 | 51.74 / -1.63 | -19.09 / -20.39 | Y | N | N |
| `flow_share=0.55_ratio=1.5` | 83.59 / -2.22 | 36.78 / -1.86 | -11.62 / -12.61 | Y | N | N |
| `flow_share=0.6_ratio=1.5` | 81.74 / -2.19 | 34.19 / -1.89 | -12.40 / -13.38 | Y | N | N |
| `flow_share=0.55_ratio=2` | 79.44 / -2.20 | 35.81 / -1.90 | -10.78 / -11.75 | N | Y | N |
| `flow_share=0.65_ratio=1.5` | 78.47 / -1.85 | 33.10 / -1.88 | -13.31 / -14.30 | Y | N | N |
| `flow_share=0.55_ratio=3` | 75.46 / -2.19 | 35.25 / -1.23 | -10.78 / -11.77 | Y | Y | Y |
| `min_flow_vol=2` | 75.24 / -2.18 | 33.06 / -1.98 | -10.93 / -11.91 | N | N | N |
| `min_flow_vol=5` | 75.20 / -2.18 | 32.59 / -1.98 | -11.38 / -12.36 | N | N | N |
| `flow_share=0.65_ratio=2` | 71.02 / -1.84 | 31.65 / -1.95 | -11.99 / -12.98 | N | N | N |
| `flow_share=0.6_ratio=3` | 70.94 / -2.17 | 32.58 / -1.23 | -11.15 / -12.15 | N | N | N |
| `flow_share=0.65_ratio=3` | 67.16 / -1.81 | 30.75 / -1.23 | -11.70 / -12.71 | N | N | N |

## Vol / rally gates

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `min_dd=0.005` | 86.84 / -2.19 | 36.45 / -1.91 | -10.21 / -11.18 | N | Y | N |
| `rv_q=0.75` | 76.46 / -2.41 | 30.34 / -1.37 | -7.18 / -8.08 | N | Y | N |
| `rv_q=0.66` | 76.07 / -2.32 | 32.21 / -1.99 | -7.56 / -8.54 | N | Y | N |
| `vol_gate_off` | 75.47 / -2.21 | 32.72 / -1.91 | -11.01 / -12.07 | N | N | N |
| `rv_q=0.4` | 74.15 / -2.09 | 31.84 / -1.92 | -10.67 / -11.64 | N | Y | N |
| `min_dd=0.012` | 43.71 / -1.28 | 15.34 / -1.67 | -3.78 / -5.09 | N | Y | N |

## Pass-2 combinations

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `combo_train_flow_off__min_dd=0.005` | 118.01 / -2.41 | 59.18 / -1.65 | -20.96 / -22.31 | Y | N | N |
| `combo_flow_off_exit15` | 109.64 / -1.83 | 54.97 / -1.41 | -21.99 / -22.71 | Y | N | N |
| `combo_flow_off_vol_off` | 99.40 / -2.89 | 51.48 / -1.64 | -18.85 / -20.20 | Y | N | N |
| `combo_train_flow_off__depth_min=0.01_max=0.025` | 93.13 / -2.90 | 48.14 / -1.49 | -18.81 / -20.00 | Y | N | N |
| `combo_flow_off_mindepth_0.012` | 90.90 / -1.75 | 40.59 / -1.69 | -8.27 / -9.61 | Y | Y | Y |
| `combo_rv_q0.66_depth_live` | 76.07 / -2.32 | 32.21 / -1.99 | -7.56 / -8.54 | N | Y | N |
| `combo_share0.55_ratio1.5_mindepth_0.012` | 70.36 / -1.75 | 29.76 / -1.96 | -3.54 / -6.19 | N | Y | N |
| `combo_flow_off_mindepth_0.015` | 68.35 / -1.28 | 22.23 / -1.31 | -1.43 / -4.82 | N | Y | N |
| `combo_vol_off_mindepth_0.012` | 63.33 / -1.75 | 27.01 / -1.99 | -3.52 / -6.16 | N | Y | N |

## Sensitivity (maker_touch_p, calibrated)

### `combo_flow_off_mindepth_0.012` — all_p_pass=True

| p | holdout net/dd | gate |
|--:|---------------:|:----:|
| 0.5 | 38.91 / -1.70 | Y |
| 0.7 | 40.59 / -1.69 | Y |
| 0.9 | 42.61 / -1.69 | Y |

## Artifacts

- JSON: [`out/futures_entry_gates.json`](out/futures_entry_gates.json)
- Equity: [`out/futures_entry_gates_equity.npz`](out/futures_entry_gates_equity.npz)
- Notebook: [`notebooks/futures_entry_gates.ipynb`](notebooks/futures_entry_gates.ipynb)

**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).
