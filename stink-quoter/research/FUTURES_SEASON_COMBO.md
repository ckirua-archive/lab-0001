# Futures season combo (`season_2026q1_combo`)

**Generated:** 2026-08-11T09:51:18.785776+00:00
**Elapsed:** 304.3s

## Setup

- **Season:** `season_2026q1_combo`
- **Book:** live10 `DEFAULT_LIVE_PF`
- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** calibrated + live_like (always)
- **Live fills:** ~13 closes — calibration notes only; no refit (N≪30)
- **Live deploy:** unchanged unless dual-clear + paper soak (season default: frozen)

## Ideas screened

1. Entry pack `flow_off` + `min_depth=0.012`
2. Mild EV (half q30/q40, skip q20 / −0.05) — gentler than prior skip_q=0.5
3. Scale-in / pyramid-on-confirm (0.4–0.5× → 1×; not_uw / flow)
4. Tick-bar Binance VA gates (outside_va / outside_macro)
5. VA make → mid exit family (scored separately)
6. Light exit (15m) — no trail grid obsession
7. Optional inventory skew with capped notional

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

## Verdict

**NO LIVE PROMOTE — best `mild_ev_skip_neg05` is paper-worthy (dual-pass or near-BE live_like with healthy cal) but does not clear live_like≥0 promote bar. Deploy frozen.**

Best `mild_ev_skip_neg05` knobs={"ev_mode": "skip", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "skip_thr": -0.05}. dual_pass=True; ll_positive=False; promote_eligible=False; paper_worthy=True. NO LIVE PROMOTE — best `mild_ev_skip_neg05` is paper-worthy (dual-pass or near-BE live_like with healthy cal) but does not clear live_like≥0 promote bar. Deploy frozen.

## Top 3 packs (holdout)

| rank | label | family | holdout cal | holdout ll | dual | ll≥0 | paper | sens_all_p |
|-----:|-------|--------|------------:|-----------:|:----:|:----:|:-----:|:----------:|
| 1 | `mild_ev_skip_neg05` | mild_ev | 36.10 / -1.32 | -5.06 / -5.91 | Y | N | Y | Y |
| 2 | `exit_15m_entry_pack` | exit_light | 43.52 / -0.96 | -6.71 / -7.74 | Y | N | Y | Y |
| 3 | `entry_pack` | entry | 40.59 / -1.69 | -8.27 / -9.61 | Y | N | Y | Y |

### Top-3 detail

1. **`mild_ev_skip_neg05`** — knobs=`{"ev_mode": "skip", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false, "skip_thr": -0.05}`
   - train cal/ll: 88.63 / -1.75 / 0.69 / -8.31
   - holdout cal/ll: 36.10 / -1.32 / -5.06 / -5.91
   - dual=Y ll+=N paper=Y promote_elig=N

2. **`exit_15m_entry_pack`** — knobs=`{"exit_horizon_m": 15, "profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}`
   - train cal/ll: 90.43 / -1.85 / -7.47 / -14.91
   - holdout cal/ll: 43.52 / -0.96 / -6.71 / -7.74
   - dual=Y ll+=N paper=Y promote_elig=N

3. **`entry_pack`** — knobs=`{"profile_max_depth": 0.03, "profile_min_depth": 0.012, "sell_flow_arm": false}`
   - train cal/ll: 90.90 / -1.75 / -4.64 / -10.27
   - holdout cal/ll: 40.59 / -1.69 / -8.27 / -9.61
   - dual=Y ll+=N paper=Y promote_elig=N

## Full leaderboard

| label | family | pass | train cal | holdout cal | holdout ll | dual | ll≥0 | paper |
|-------|--------|-----:|----------:|------------:|-----------:|:----:|:----:|:-----:|
| `mild_ev_skip_neg05` | mild_ev | 1 | 88.63 / -1.75 | 36.10 / -1.32 | -5.06 / -5.91 | Y | N | Y |
| `exit_15m_entry_pack` | exit_light | 1 | 90.43 / -1.85 | 43.52 / -0.96 | -6.71 / -7.74 | Y | N | Y |
| `entry_pack` | entry | 1 | 90.90 / -1.75 | 40.59 / -1.69 | -8.27 / -9.61 | Y | N | Y |
| `va_mid_macro_h90` | va_mid | 1 | 2.73 / -12.95 | 8.70 / -6.33 | 4.52 / -7.16 | N | Y | N |
| `stack_tick_outside_va_scale_mild_half` | stack | 2 | 17.71 / -0.43 | 5.18 / -0.76 | -0.96 / -1.36 | N | N | N |
| `stack_entry_scale_mild_half_q40` | stack | 2 | 31.59 / -0.73 | 11.81 / -0.82 | -1.23 / -1.83 | N | N | N |
| `tick_va_outside_macro` | tick_va | 1 | 39.75 / -1.08 | 11.53 / -2.29 | -1.38 / -3.10 | N | N | N |
| `inv_skew_cap20` | inv_skew | 1 | 31.99 / -0.87 | 13.46 / -0.99 | -1.52 / -2.76 | N | N | N |
| `stack_entry_scale_mild_skip_q20` | stack | 2 | 39.80 / -1.24 | 14.73 / -0.67 | -1.81 / -3.39 | N | N | N |
| `stack_tick_outside_va_scale` | stack | 2 | 18.19 / -0.43 | 6.67 / -0.73 | -2.01 / -2.53 | N | N | N |
| `stack_entry_scale_skip_neg05` | stack | 2 | 36.01 / -0.70 | 14.88 / -0.53 | -2.75 / -3.30 | N | N | N |
| `mild_ev_half_q40` | mild_ev | 1 | 77.94 / -1.80 | 29.49 / -1.50 | -2.76 / -4.11 | N | N | N |
| `stack_entry_scale_mild_half_q30` | stack | 2 | 33.46 / -0.72 | 12.49 / -0.82 | -2.77 / -3.44 | N | N | N |
| `mild_ev_skip_q20` | mild_ev | 1 | 80.19 / -1.79 | 28.68 / -1.31 | -3.24 / -5.83 | N | N | N |
| `entry_scale_0.4_flow_not_uw` | entry_scale | 1 | 36.78 / -0.71 | 16.20 / -1.11 | -3.56 / -4.19 | N | N | N |
| `tick_va_outside_va` | tick_va | 1 | 44.28 / -1.08 | 16.58 / -1.83 | -4.01 / -5.11 | N | N | N |
| `stack_entry_scale_exit_15m` | stack | 2 | 36.51 / -0.76 | 17.35 / -0.75 | -4.04 / -4.62 | N | N | N |
| `entry_scale_0.4_not_uw` | entry_scale | 1 | 36.95 / -0.70 | 16.28 / -1.11 | -4.74 / -5.49 | N | N | N |
| `mild_ev_half_q30` | mild_ev | 1 | 82.39 / -1.80 | 30.97 / -1.50 | -4.79 / -5.93 | N | N | N |
| `scale_in_0.4_flow_not_uw` | scale_in | 1 | 30.08 / -0.88 | 12.91 / -1.21 | -6.17 / -6.57 | N | N | N |
| `scale_in_0.4_not_uw` | scale_in | 1 | 30.19 / -0.89 | 13.05 / -1.20 | -6.77 / -7.17 | N | N | N |
| `exit_15m` | exit_light | 1 | 76.15 / -2.00 | 36.16 / -1.41 | -11.57 / -11.97 | N | N | N |
| `scale_in_0.5_flow` | scale_in | 1 | 36.55 / -1.67 | 16.03 / -1.97 | -12.12 / -13.26 | N | N | N |

## Process notes

- Pass 1 screens families; Pass 2 stacks compatible knobs (entry+scale+mild EV, tick VA+scale, …).
- Scale-in is pyramid-on-confirm with hard 1× notional cap — not spray-3 camps.
- Trail autopsy (live N≈13): looser trail worse on sample — no trail grid this season.
- Hot paths: numba tick-bar profile + numpy sim.

## Artifacts

- JSON: [`out/futures_season_combo.json`](out/futures_season_combo.json)
- Equity: [`out/futures_season_combo_equity.npz`](out/futures_season_combo_equity.npz) / [`out/futures_season_combo_equity.png`](out/futures_season_combo_equity.png)
- Notebook: [`notebooks/futures_season_combo.ipynb`](notebooks/futures_season_combo.ipynb)
- Code: `research/futures_season_combo.py`, `ScaleInPolicy` in `stink_quoter/futures/sim.py`

