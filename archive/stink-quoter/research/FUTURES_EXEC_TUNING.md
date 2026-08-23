# Futures execution tuning

**Generated:** 2026-08-11T16:49:00.311442+00:00
**Elapsed:** 383.9s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Trail:** +8/−4 (fixed)
- **Exit:** `exit_horizon_m=30`
- **Capital:** equity $100, max_positions=1, depth [0.01,0.03]
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Hooks:** `rearm_cooldown_s_after_trail`, `min_rearm_gap_s`, `arm_cancel_mid_walk_bps`
- **Overlap note:** trail cooldown and don't-chase both block same-pair re-arms after trail exits; refine avoids stacking unless gap > cooldown.
- **Live deploy:** unchanged (default NO PROMOTE)

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Entry-pack substrate

Optional substrate `flow_off` + `min_depth=0.012` (from FUTURES_ENTRY_GATES).

| fill | holdout net/dd | fills |
|------|---------------:|------:|
| calibrated | 40.59 / -1.69 | 749 |
| live_like | -8.27 / -9.61 | 691 |

## Verdict

**NO LIVE PROMOTE**

Best `entry_pack__cool=30s` knobs={"rearm_cooldown_s_after_trail": 30.0}. Holdout calibrated 34.43 / -1.77 (Δnet +1.33, ΔDD +0.12, gate=Y); live_like -9.92 / -10.90 (Δnet +0.90, ΔDD +0.89, gate=Y). Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. paper_worthy=False; promote_eligible=False. Dual-pass vs live baseline exists for short same-bar cooldown/gap on entry_pack (cool/gap ≤60s ≈ block same-bar re-arm only on 1m bars). However: (1) maker_touch_p ∈ {0.5,0.7,0.9} sensitivity vs entry_pack substrate fails; (2) holdout calibrated $34.43 < entry_pack alone $40.59 — cooldown thins the pack; (3) on raw live10 baseline (no entry_pack) no cell dual-passes. NO LIVE PROMOTE; not paper-worthy until sensitivity clears and pack does not regress entry_pack. Live deploy unchanged (FuturesExecPolicy defaults 0).

### Best pack

- **label:** `entry_pack__cool=30s`
- **family / substrate:** cooldown / entry_pack
- **knobs:** `{"rearm_cooldown_s_after_trail": 30.0}`
- **dual_pass:** 1

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 34.43 / -1.77 | +1.33 | +0.12 | Y |
| live_like | -9.92 / -10.90 | +0.90 | +0.89 | Y |

## Cooldown after trail

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `entry_pack__cool=30s` | 83.44 / -1.76 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `entry_pack__cool=60s` | 83.44 / -1.76 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `entry_pack__cool=120s` | 76.03 / -1.77 | 32.51 / -1.31 | -8.72 / -9.71 | N | Y | N |
| `entry_pack__cool=180s` | 72.29 / -1.76 | 30.26 / -1.32 | -9.12 / -10.88 | N | Y | N |
| `baseline__cool=30s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `baseline__cool=60s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `entry_pack__cool=300s` | 66.19 / -1.78 | 27.71 / -1.31 | -10.37 / -11.69 | N | Y | N |
| `baseline__cool=120s` | 64.24 / -1.78 | 26.69 / -1.45 | -13.41 / -14.48 | N | N | N |
| `baseline__cool=180s` | 60.06 / -1.83 | 25.39 / -1.60 | -13.48 / -14.58 | N | N | N |
| `baseline__cool=300s` | 58.48 / -1.81 | 24.11 / -1.57 | -14.36 / -15.43 | N | N | N |

## Don't chase (min re-arm gap)

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `entry_pack__gap=15s` | 83.26 / -2.02 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `entry_pack__gap=30s` | 83.26 / -2.02 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `entry_pack__gap=60s` | 83.26 / -2.02 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `baseline__gap=15s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `baseline__gap=30s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `baseline__gap=60s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |

## Cancel mid-walk into quote

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `entry_pack__walk=25bps` | 54.24 / -1.28 | 26.74 / -1.47 | -9.81 / -10.97 | N | Y | N |
| `entry_pack__walk=15bps` | 53.84 / -1.28 | 26.70 / -1.47 | -9.76 / -10.92 | N | Y | N |
| `baseline__walk=25bps` | 51.07 / -2.23 | 20.94 / -1.74 | -16.08 / -16.89 | N | N | N |
| `baseline__walk=15bps` | 50.50 / -2.46 | 21.98 / -1.48 | -16.05 / -17.17 | N | N | N |
| `entry_pack__walk=40bps` | 48.73 / -2.63 | 22.29 / -1.48 | -10.37 / -11.50 | N | Y | N |
| `baseline__walk=40bps` | 45.85 / -2.83 | 13.94 / -1.72 | -15.89 / -16.69 | N | N | N |

## Refine combos

| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `refine_entry_pack__cool=30s` | 83.44 / -1.76 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `refine_entry_pack__cool=60s` | 83.44 / -1.76 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `refine_entry_pack__gap=15s` | 83.26 / -2.02 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `refine_entry_pack__gap=30s` | 83.26 / -2.02 | 34.43 / -1.77 | -9.92 / -10.90 | Y | Y | Y |
| `refine_baseline__cool=30s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `refine_baseline__cool=60s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `refine_baseline__gap=15s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `refine_baseline__gap=30s` | 69.09 / -1.80 | 29.02 / -1.93 | -13.96 / -14.86 | N | N | N |
| `refine_entry_pack__walk=25bps` | 54.24 / -1.28 | 26.74 / -1.47 | -9.81 / -10.97 | N | Y | N |
| `refine_entry_pack__walk=15bps` | 53.84 / -1.28 | 26.70 / -1.47 | -9.76 / -10.92 | N | Y | N |
| `refine_baseline__walk=25bps` | 51.07 / -2.23 | 20.94 / -1.74 | -16.08 / -16.89 | N | N | N |
| `refine_baseline__walk=15bps` | 50.50 / -2.46 | 21.98 / -1.48 | -16.05 / -17.17 | N | N | N |
| `refine_entry_pack__cool=30s__walk=25bps` | 49.22 / -1.23 | 22.40 / -1.47 | -10.92 / -11.95 | N | N | N |
| `refine_entry_pack__gap=15s__walk=25bps` | 48.97 / -1.23 | 22.40 / -1.47 | -10.92 / -11.95 | N | N | N |
| `refine_baseline__cool=30s__walk=25bps` | 47.41 / -1.82 | 18.93 / -1.82 | -17.52 / -18.30 | N | N | N |
| `refine_baseline__gap=15s__walk=25bps` | 47.41 / -1.82 | 18.93 / -1.82 | -17.52 / -18.30 | N | N | N |

## maker_touch_p sensitivity

| pack | p=0.5 gate | p=0.7 gate | p=0.9 gate | all_pass |
|------|:----------:|:----------:|:----------:|:--------:|
| `entry_pack__cool=30s` | N | N | N | N |
| `entry_pack__cool=60s` | N | N | N | N |

## Promotion note

Dual-pass vs live baseline exists for short same-bar cooldown/gap on entry_pack (cool/gap ≤60s ≈ block same-bar re-arm only on 1m bars). However: (1) maker_touch_p ∈ {0.5,0.7,0.9} sensitivity vs entry_pack substrate fails; (2) holdout calibrated $34.43 < entry_pack alone $40.59 — cooldown thins the pack; (3) on raw live10 baseline (no entry_pack) no cell dual-passes. NO LIVE PROMOTE; not paper-worthy until sensitivity clears and pack does not regress entry_pack. Live deploy unchanged (FuturesExecPolicy defaults 0).

## Artifacts

- `out/futures_exec_tuning.json`
- `FUTURES_EXEC_TUNING.md`
- `notebooks/futures_exec_tuning.ipynb`
- `out/futures_exec_tuning_equity.npz`
