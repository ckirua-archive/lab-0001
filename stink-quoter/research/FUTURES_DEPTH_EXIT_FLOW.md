# Futures depth / vol-scale / exit / flow sweeps (calibrated)

**Scope:** offline sim on full 10-name live book, max_pos=1, `fill_profile=calibrated`. Live deploy untouched.

**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Baseline gate:** calibrated holdout net $37.80 / maxDD -2.14
**Generated:** unix 1786324851 (996.9s)

## Depth grid (profile_min_depth × max)

| label | min | max | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|----:|----:|-------------:|---------------:|------:|-----:|-------------:|:----:|
| min=0.008_max=0.025 | 0.008 | 0.025 | 67.51 / -1.69 | 34.58 / -2.84 | 1105 | 34.47 | -3.22 | N |
| min=0.008_max=0.03 | 0.008 | 0.03 | 69.58 / -1.87 | 37.15 / -2.66 | 1153 | 35.84 | -0.65 | N |
| min=0.008_max=0.04 | 0.008 | 0.04 | 77.18 / -1.71 | 41.65 / -3.43 | 1246 | 38.69 | +3.85 | N |
| min=0.01_max=0.025 | 0.01 | 0.025 | 70.15 / -1.23 | 35.35 / -2.16 | 831 | 25.98 | -2.45 | N |
| min=0.01_max=0.03 | 0.01 | 0.03 | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | — |
| min=0.01_max=0.04 | 0.01 | 0.04 | 84.00 / -1.23 | 42.33 / -2.74 | 961 | 29.74 | +4.53 | N |
| min=0.012_max=0.025 | 0.012 | 0.025 | 59.01 / -0.79 | 25.42 / -2.14 | 486 | 15.15 | -12.38 | N |
| min=0.012_max=0.03 | 0.012 | 0.03 | 63.78 / -0.87 | 27.46 / -2.12 | 523 | 16.25 | -10.34 | N |
| min=0.012_max=0.04 | 0.012 | 0.04 | 71.78 / -0.85 | 31.28 / -2.68 | 586 | 18.04 | -6.52 | N |
| min=0.015_max=0.025 | 0.015 | 0.025 | 38.74 / -0.38 | 12.92 / -1.41 | 203 | 6.27 | -24.88 | N |
| min=0.015_max=0.03 | 0.015 | 0.03 | 43.80 / -0.60 | 14.13 / -1.52 | 233 | 7.19 | -23.67 | N |
| min=0.015_max=0.04 | 0.015 | 0.04 | 51.28 / -0.70 | 15.79 / -1.83 | 271 | 8.40 | -22.01 | N |
| min=0.02_max=0.025 | 0.02 | 0.025 | 14.82 / -0.15 | 2.32 / -1.02 | 32 | 0.94 | -35.48 | N |
| min=0.02_max=0.03 | 0.02 | 0.03 | 19.47 / -0.60 | 4.22 / -1.02 | 57 | 1.60 | -33.58 | N |
| min=0.02_max=0.04 | 0.02 | 0.04 | 26.69 / -0.70 | 5.84 / -1.02 | 71 | 1.93 | -31.96 | N |

- **Train-selected (non-baseline):** `min=0.01_max=0.04` holdout $42.33
- **Gate passers:** none

## Vol-scaled depth (`min_depth_i = clip(k·σ_i, 0.008, 0.02)`)

- **Train-selected k:** `vol_k=8`

| label | k | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|--:|-------------:|---------------:|------:|-----:|-------------:|:----:|
| vol_k=8 | 8 | 68.00 / -1.23 | 28.18 / -2.09 | 713 | 22.05 | -9.62 | N |
| vol_k=10 | 10 | 51.97 / -0.60 | 18.15 / -1.31 | 412 | 12.72 | -19.65 | N |
| vol_k=12 | 12 | 39.84 / -0.61 | 9.48 / -1.32 | 194 | 5.81 | -28.32 | N |
| vol_k=15 | 15 | 27.32 / -0.61 | 6.01 / -1.02 | 100 | 2.97 | -31.79 | N |
| vol_k=18 | 18 | 21.51 / -0.60 | 4.13 / -1.02 | 66 | 1.83 | -33.67 | N |
| vol_k=22 | 22 | 20.39 / -0.60 | 4.22 / -1.02 | 57 | 1.60 | -33.58 | N |
| vol_k=25 | 25 | 19.47 / -0.60 | 4.22 / -1.02 | 57 | 1.60 | -33.58 | N |
| vol_k=30 | 30 | 19.47 / -0.60 | 4.22 / -1.02 | 57 | 1.60 | -33.58 | N |

- **Train-selected (non-baseline):** `vol_k=8` holdout $28.18
- **Gate passers:** none

## Exit path (trail / timeout / maker-exit fee)

| label | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|-------------:|---------------:|------:|-----:|-------------:|:----:|
| trail=+8/-4_to=15m | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | — |
| trail=+8/-4_to=15m_maker_to=30m | 76.16 / -1.23 | 38.75 / -1.61 | 853 | 26.55 | +0.95 | Y |
| trail=+8/-4_to=15m_maker_to=45m | 75.35 / -1.58 | 37.10 / -1.88 | 843 | 26.20 | -0.70 | N |
| trail=+8/-4_to=15m_exit_maker_fee | 88.51 / -1.23 | 48.14 / -1.94 | 876 | 16.98 | +10.34 | Y |
| trail=+8/-4_to=30m | 76.22 / -1.28 | 39.89 / -1.61 | 853 | 26.54 | +2.09 | Y |
| trail=+8/-4_to=30m_exit_maker_fee | 88.88 / -1.26 | 49.89 / -1.58 | 853 | 16.54 | +12.09 | Y |
| trail=+8/-4_to=45m | 74.53 / -1.58 | 37.83 / -1.65 | 841 | 26.04 | +0.03 | Y |
| trail=+8/-4_to=45m_exit_maker_fee | 87.08 / -1.58 | 47.69 / -1.64 | 841 | 16.18 | +9.89 | Y |
| trail=+10/-5_to=15m | 69.89 / -1.23 | 34.22 / -2.24 | 836 | 26.05 | -3.58 | N |
| trail=+10/-5_to=15m_maker_to=30m | 68.89 / -2.51 | 35.17 / -1.66 | 819 | 25.53 | -2.63 | N |
| trail=+10/-5_to=15m_maker_to=45m | 67.63 / -2.51 | 35.09 / -1.57 | 821 | 25.53 | -2.71 | N |
| trail=+10/-5_to=15m_exit_maker_fee | 82.40 / -1.23 | 44.02 / -2.03 | 836 | 16.25 | +6.22 | Y |
| trail=+10/-5_to=30m | 68.99 / -2.51 | 36.11 / -1.63 | 816 | 25.50 | -1.69 | N |
| trail=+10/-5_to=30m_exit_maker_fee | 81.20 / -2.50 | 45.67 / -1.58 | 816 | 15.93 | +7.87 | Y |
| trail=+10/-5_to=45m | 66.90 / -2.51 | 34.72 / -1.71 | 806 | 25.21 | -3.08 | N |
| trail=+10/-5_to=45m_exit_maker_fee | 78.93 / -2.50 | 44.17 / -1.64 | 806 | 15.76 | +6.37 | Y |
| trail=+12/-6_to=15m | 61.62 / -1.94 | 30.39 / -2.16 | 798 | 24.88 | -7.41 | N |
| trail=+12/-6_to=15m_maker_to=30m | 58.62 / -3.13 | 31.94 / -1.91 | 782 | 24.41 | -5.86 | N |
| trail=+12/-6_to=15m_maker_to=45m | 58.43 / -3.10 | 31.09 / -1.78 | 770 | 23.96 | -6.71 | N |
| trail=+12/-6_to=15m_exit_maker_fee | 73.62 / -1.94 | 39.75 / -1.97 | 798 | 15.51 | +1.95 | Y |
| trail=+12/-6_to=30m | 60.06 / -3.13 | 33.12 / -1.95 | 772 | 24.11 | -4.68 | N |
| trail=+12/-6_to=30m_exit_maker_fee | 71.69 / -3.12 | 42.18 / -1.92 | 772 | 15.05 | +4.38 | Y |
| trail=+12/-6_to=45m | 59.68 / -3.10 | 31.32 / -2.24 | 759 | 23.72 | -6.48 | N |
| trail=+12/-6_to=45m_exit_maker_fee | 71.07 / -3.10 | 40.23 / -2.04 | 759 | 14.80 | +2.43 | Y |

- **Train-selected (non-baseline):** `trail=+8/-4_to=30m_exit_maker_fee` holdout $49.89
- **Gate passers:** `trail=+8/-4_to=15m_maker_to=30m`, `trail=+8/-4_to=15m_exit_maker_fee`, `trail=+8/-4_to=30m`, `trail=+8/-4_to=30m_exit_maker_fee`, `trail=+8/-4_to=45m`, `trail=+8/-4_to=45m_exit_maker_fee`, `trail=+10/-5_to=15m_exit_maker_fee`, `trail=+10/-5_to=30m_exit_maker_fee`, `trail=+10/-5_to=45m_exit_maker_fee`, `trail=+12/-6_to=15m_exit_maker_fee`, `trail=+12/-6_to=30m_exit_maker_fee`, `trail=+12/-6_to=45m_exit_maker_fee`

## Flow arm gate (share/ratio + min_flow_vol_5m)

| label | share | ratio | min_flow | train net/dd | holdout net/dd | fills | fees | Δholdout net | gate |
|-------|------:|------:|---------:|-------------:|---------------:|------:|-----:|-------------:|:----:|
| flow_off (off) | 0.6 | 2 | 0 | 110.94 / -1.35 | 54.39 / -1.56 | 1261 | 38.98 | +16.59 | Y |
| flow_live_default (on) | 0.6 | 2 | 0 | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | — |
| share=0.55_ratio=1.5 (on) | 0.55 | 1.5 | 0 | 83.71 / -1.23 | 40.34 / -2.11 | 945 | 29.36 | +2.54 | Y |
| share=0.55_ratio=2 (on) | 0.55 | 2 | 0 | 80.82 / -1.23 | 38.68 / -2.13 | 917 | 28.47 | +0.88 | Y |
| share=0.55_ratio=3 (on) | 0.55 | 3 | 0 | 79.17 / -0.96 | 35.90 / -2.11 | 884 | 27.54 | -1.90 | N |
| share=0.6_ratio=1.5 (on) | 0.6 | 1.5 | 0 | 79.43 / -1.23 | 39.73 / -2.18 | 909 | 28.28 | +1.93 | N |
| share=0.6_ratio=3 (on) | 0.6 | 3 | 0 | 72.36 / -0.96 | 34.39 / -2.17 | 835 | 26.06 | -3.41 | N |
| share=0.65_ratio=1.5 (on) | 0.65 | 1.5 | 0 | 74.12 / -1.23 | 37.59 / -2.38 | 869 | 27.07 | -0.21 | N |
| share=0.65_ratio=2 (on) | 0.65 | 2 | 0 | 69.04 / -1.23 | 35.33 / -2.40 | 828 | 25.74 | -2.47 | N |
| share=0.65_ratio=3 (on) | 0.65 | 3 | 0 | 64.71 / -0.96 | 30.69 / -2.40 | 774 | 24.20 | -7.11 | N |
| share=0.7_ratio=1.5 (on) | 0.7 | 1.5 | 0 | 69.82 / -1.23 | 35.93 / -2.40 | 834 | 25.95 | -1.87 | N |
| share=0.7_ratio=2 (on) | 0.7 | 2 | 0 | 62.78 / -1.23 | 33.30 / -2.42 | 780 | 24.31 | -4.50 | N |
| share=0.7_ratio=3 (on) | 0.7 | 3 | 0 | 56.28 / -1.10 | 27.45 / -2.39 | 709 | 22.22 | -10.35 | N |
| min_flow_vol=0.5 (on) | 0.6 | 2 | 0.5 | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | Y |
| min_flow_vol=1 (on) | 0.6 | 2 | 1 | 75.62 / -1.23 | 37.88 / -2.14 | 876 | 27.24 | +0.08 | Y |
| min_flow_vol=2 (on) | 0.6 | 2 | 2 | 75.60 / -1.23 | 37.76 / -2.14 | 870 | 27.05 | -0.04 | N |
| min_flow_vol=5 (on) | 0.6 | 2 | 5 | 75.50 / -1.23 | 38.24 / -2.15 | 867 | 26.93 | +0.44 | N |

- **Train-selected (non-baseline):** `flow_off` holdout $54.39
- **Gate passers:** `flow_off`, `share=0.55_ratio=1.5`, `share=0.55_ratio=2`, `min_flow_vol=0.5`, `min_flow_vol=1`

## Promotion note

Sim holdout gate interest (executable): `trail=+8/-4_to=30m` ($39.89/−1.61), `trail=+8/−4_to=15m_maker_to=30m` ($38.75/−1.61), `flow_off` ($54.39/−1.56), looser share 0.55. `exit_maker_fee` cells are fee-model approx only. `min_flow_vol∈{0.5,1}` are no-ops (same as baseline).

**Live decision:** do not change systemd — see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).

Sim additions used here: `min_flow_vol_5m` (dead-LVN), `exit_horizon_maker_m` (longer timeout if maker entry), `FuturesCostModel(exit_is_taker=False)` as exit_maker_only fee approx.

