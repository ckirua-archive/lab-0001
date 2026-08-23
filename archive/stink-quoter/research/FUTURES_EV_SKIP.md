# Futures EV / skip filter

**Generated:** 2026-08-10T15:34:46.856873+00:00
**Elapsed:** 756.0s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Trail:** +8/−4 (fixed)
- **Exit:** `exit_horizon_m=30`
- **Capital:** equity $100, max_positions=1
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Scope:** arm EV proxy → skip / 0.5× size (not trail retune)
- **Live deploy:** unchanged unless holdout live_like positive (or clearly less negative + better DD) and calibrated does not regress badly

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Entry-pack substrate (prior dual-pass)

Knobs `{"profile_min_depth": 0.012, "profile_max_depth": 0.03, "sell_flow_arm": false}`.

| fill | holdout net/dd |
|------|---------------:|
| calibrated | 40.59 / -1.69 |
| live_like | -8.27 / -9.61 |

## Verdict

**NO LIVE PROMOTE — holdout live_like went positive under EV skip, but calibrated regresses beyond tol (skip thins fill count); deploy frozen**

**live_like went positive: YES** (16 cells; best +$3.23). Promote blocked: those cells cut calibrated holdout by ~$16 (tol −$5). Cal-preserving dual-pass alts remain ~−$8 live_like — not enough for promote.

### Headline discovery (live_like-positive)

- **label:** `entry_pack_refine__skip__skip_q=0.5`
- **substrate:** entry pack `flow_off` + `min_depth=0.012`
- **filter:** ridge EV on train live_like fills → **skip bottom 50%** by predicted pnl (`skip_q=0.5`, thr≈−0.0076); no half-size
- **holdout:** calibrated **$16.92 / −1.25** (Δ −16.18 vs baseline $33.09); live_like **+$3.23 / −1.93** (Δ +14.05 vs −$10.82)
- **fills:** 298 cal / 249 ll (vs baseline 803 / 714)

### Cal-preserving alt (dual-pass, still negative ll)

- **label:** `entry_pack__skip__skip=-0.050`
- **filter:** skip arms with EV score < −0.05 on entry-pack substrate
- **holdout:** calibrated **$37.36 / −1.71** (beats baseline); live_like **−$8.20 / −10.38** (beats baseline net+DD but still ~−$8)

Best `entry_pack_refine__skip__skip_q=0.5` knobs={"half_q": null, "half_thr": null, "mode": "skip", "model": "ridge_pnl_usd", "skip_q": 0.5, "skip_thr": -0.007591118074367562, "substrate": "entry_pack_refine"}. Holdout calibrated 16.92 / -1.25 (Δnet -16.18, ΔDD +0.65, gate=N); live_like 3.23 / -1.93 (Δnet +14.05, ΔDD +9.87, gate=Y). live_like_positive=True. Cal-preserving alt=`entry_pack__skip__skip=-0.050`. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. NO LIVE PROMOTE — holdout live_like went positive under EV skip, but calibrated regresses beyond tol (skip thins fill count); deploy frozen.

### Best candidate

- **label:** `entry_pack_refine__skip__skip_q=0.5`
- **knobs:** `{"half_q": null, "half_thr": null, "mode": "skip", "model": "ridge_pnl_usd", "skip_q": 0.5, "skip_thr": -0.007591118074367562, "substrate": "entry_pack_refine"}`
- **model:** `ridge_pnl_usd`
- **dual_pass vs baseline:** False
- **live_like promote gate:** `{"cal_delta": -16.179240806792386, "calibrated_ok": false, "clearly_less_negative": true, "live_like_positive": true, "ok": false, "reason": "ll net=3.23 (base -10.82); positive=True; near_be=True; cal \u0394net=-16.18 (tol \u22125)"}`

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 16.92 / -1.25 | -16.18 | +0.65 | N |
| live_like | 3.23 / -1.93 | +14.05 | +9.87 | Y |

## Train harvest (live_like fills)

- Substrate harvests: {"baseline": {"frac_neg": 0.34913793103448276, "mean_depth": 0.014074770709438265, "mean_pnl": -0.007214205034594357, "n_fills": 928}, "entry_pack": {"frac_neg": 0.319774011299435, "mean_depth": 0.016269262246456563, "mean_pnl": -0.005237327102537016, "n_fills": 885}}

## Threshold cells (holdout)

| label | train ll net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------------:|------------:|-----------:|:--------:|:-------:|:----:|
| `baseline__skip__skip_q=0.6` | 12.33 / -2.56 | 12.25 / -1.31 | -4.82 / -5.22 | N | Y | N |
| `baseline__skip_half__skip=+0.000__half=+0.020` | 12.11 / -1.69 | 10.15 / -0.66 | -1.34 / -2.23 | N | Y | N |
| `baseline__skip__skip=+0.000` | 12.00 / -2.56 | 12.73 / -1.32 | -4.13 / -4.52 | N | Y | N |
| `baseline__skip_half__skip_q=0.35__half_q=0.6` | 11.79 / -2.71 | 14.87 / -1.31 | -3.49 / -4.16 | N | Y | N |
| `baseline__skip_half__skip_q=0.35__half_q=0.5` | 11.39 / -3.00 | 16.24 / -1.31 | -3.55 / -4.21 | N | Y | N |
| `baseline__skip__skip_q=0.5` | 10.76 / -4.05 | 14.67 / -1.31 | -4.04 / -4.42 | N | Y | N |
| `baseline__skip_half__skip_q=0.35__half_q=0.4` | 9.99 / -3.84 | 17.35 / -1.31 | -6.47 / -7.47 | N | Y | N |
| `baseline__skip_half__skip=-0.020__half=+0.000` | 9.89 / -3.26 | 14.71 / -1.31 | -3.64 / -4.31 | N | Y | N |
| `baseline__skip__skip_q=0.4` | 9.75 / -4.91 | 16.32 / -1.32 | -6.16 / -7.16 | N | Y | N |
| `baseline__skip_half__skip=-0.020__half=+0.020` | 9.46 / -2.13 | 12.58 / -0.65 | -1.88 / -2.91 | N | Y | N |
| `baseline__skip__skip=+0.020` | 9.12 / -4.25 | 7.88 / -0.50 | 1.54 / -1.52 | N | Y | N |
| `baseline__skip_half__skip=+0.000__half=+0.050` | 8.15 / -1.59 | 7.23 / -0.66 | -1.86 / -2.11 | N | Y | N |
| `baseline__half__half_q=0.7` | -6.33 / -10.08 | 21.96 / -1.94 | -9.68 / -10.52 | N | Y | N |
| `baseline__skip_half__skip=+0.020__half=+0.050` | -7.06 / -8.41 | 13.59 / -1.96 | -8.86 / -9.83 | N | Y | N |
| `baseline__skip_half__skip=-0.050__half=+0.050` | -7.12 / -9.18 | 18.79 / -1.95 | -9.48 / -10.24 | N | Y | N |
| `baseline__skip_half__skip=-0.020__half=+0.050` | -7.27 / -8.86 | 17.84 / -1.94 | -9.98 / -10.74 | N | Y | N |
| `baseline__skip_half__skip=+0.000__half=+0.050` | -7.32 / -8.93 | 15.97 / -1.93 | -8.75 / -9.67 | N | Y | N |
| `baseline__half__half_q=0.6` | -8.21 / -11.51 | 24.37 / -1.91 | -9.70 / -10.57 | N | Y | N |
| `baseline__half__skip=-0.050__half=-0.050` | -8.48 / -13.24 | 30.72 / -1.90 | -11.24 / -12.21 | N | N | N |
| `baseline__half__skip=+0.000__half=+0.000` | -9.24 / -12.06 | 27.96 / -1.90 | -10.51 / -11.45 | N | Y | N |
| `baseline__skip__skip_q=0.6` | -9.33 / -10.84 | 15.98 / -1.93 | -8.96 / -10.24 | N | Y | N |
| `baseline__half__skip=+0.020__half=+0.020` | -9.33 / -12.70 | 25.57 / -1.91 | -10.69 / -11.59 | N | Y | N |
| `baseline__half__half_q=0.3` | -9.34 / -12.82 | 29.34 / -1.90 | -12.04 / -13.02 | N | N | N |
| `baseline__half__skip=-0.020__half=-0.020` | -9.55 / -12.79 | 29.78 / -1.90 | -10.87 / -11.85 | N | N | N |
| `entry_pack__skip_half__skip=-0.020__half=+0.020` | 8.29 / -2.46 | 12.40 / -0.69 | -0.25 / -1.54 | N | Y | N |
| `entry_pack__skip__skip_q=0.3` | 7.89 / -4.33 | 22.65 / -1.31 | -3.20 / -4.40 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.35__half_q=0.5` | 7.52 / -4.33 | 18.20 / -1.17 | 2.24 / -1.34 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.35__half_q=0.4` | 7.51 / -4.33 | 20.07 / -1.32 | 0.14 / -2.75 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.35__half_q=0.6` | 7.31 / -4.33 | 16.13 / -1.18 | 1.35 / -1.58 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.25__half_q=0.4` | 7.28 / -4.33 | 21.86 / -1.32 | -1.46 / -3.74 | N | Y | N |
| `entry_pack__skip_half__skip=-0.020__half=+0.000` | 7.15 / -4.33 | 15.98 / -1.21 | 0.89 / -1.79 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.25__half_q=0.5` | 7.01 / -4.33 | 20.13 / -1.09 | 0.61 / -2.26 | N | Y | N |
| `entry_pack__skip_half__skip_q=0.25__half_q=0.6` | 6.84 / -4.33 | 18.10 / -1.09 | -0.46 / -2.54 | N | Y | N |
| `entry_pack__skip__skip=-0.020` | 6.72 / -4.33 | 19.86 / -1.39 | -1.02 / -3.54 | N | Y | N |
| `entry_pack__skip_half__skip=-0.020__half=+0.050` | 6.22 / -2.17 | 10.09 / -0.69 | -0.47 / -1.77 | N | Y | N |
| `entry_pack__skip__skip_q=0.4` | 6.14 / -4.51 | 19.87 / -1.33 | 0.47 / -2.60 | N | Y | N |
| `entry_pack__skip__skip_q=0.1` | -5.36 / -12.83 | 39.17 / -1.69 | -8.70 / -10.05 | Y | Y | Y |
| `entry_pack__half__half_q=0.7` | -5.81 / -8.48 | 26.48 / -1.78 | -6.56 / -7.58 | N | Y | N |
| `entry_pack__half__skip=-0.050__half=-0.050` | -6.36 / -11.54 | 38.45 / -1.69 | -8.40 / -10.16 | Y | Y | Y |
| `entry_pack__skip__skip=-0.050` | -6.65 / -13.22 | 37.36 / -1.71 | -8.20 / -10.38 | Y | Y | Y |
| `entry_pack__skip_half__skip=-0.050__half=+0.050` | -6.81 / -9.98 | 25.90 / -1.80 | -6.93 / -8.42 | N | Y | N |
| `entry_pack__half__half_q=0.3` | -7.27 / -10.40 | 37.50 / -1.76 | -8.70 / -10.39 | Y | Y | Y |
| `entry_pack__half__skip=-0.020__half=-0.020` | -7.49 / -10.42 | 36.79 / -1.76 | -8.48 / -10.08 | Y | Y | Y |
| `entry_pack__half__skip=+0.000__half=+0.000` | -8.15 / -10.39 | 35.06 / -1.76 | -8.54 / -10.16 | Y | Y | Y |
| `entry_pack__half__half_q=0.4` | -8.27 / -10.51 | 34.98 / -1.76 | -8.57 / -10.17 | Y | Y | Y |
| `entry_pack__half__skip=+0.020__half=+0.020` | -8.34 / -10.28 | 32.13 / -1.76 | -7.80 / -9.45 | N | Y | N |
| `entry_pack__half__half_q=0.5` | -8.38 / -10.28 | 31.59 / -1.76 | -7.88 / -9.53 | N | Y | N |
| `entry_pack__skip_half__skip=-0.020__half=+0.050` | -8.50 / -9.96 | 24.14 / -1.83 | -7.61 / -8.99 | N | Y | N |
| `entry_pack_refine__skip_half__skip=-0.020__half=+0.020` | 8.28 / -2.46 | 12.40 / -0.69 | -0.25 / -1.54 | N | Y | N |
| `entry_pack_refine__skip__skip_q=0.3` | 7.90 / -4.33 | 22.68 / -1.31 | -3.20 / -4.40 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.35__half_q=0.5` | 7.86 / -4.33 | 18.20 / -1.17 | 2.24 / -1.34 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.35__half_q=0.4` | 7.43 / -4.33 | 20.07 / -1.32 | 0.14 / -2.75 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.25__half_q=0.5` | 7.34 / -4.33 | 20.12 / -1.09 | 0.61 / -2.26 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.35__half_q=0.6` | 7.31 / -4.33 | 16.13 / -1.18 | 1.42 / -1.51 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.25__half_q=0.4` | 7.19 / -4.33 | 21.85 / -1.32 | -1.46 / -3.74 | N | Y | N |
| `entry_pack_refine__skip_half__skip=-0.020__half=+0.000` | 7.14 / -4.33 | 15.98 / -1.21 | 0.89 / -1.79 | N | Y | N |
| `entry_pack_refine__skip_half__skip_q=0.25__half_q=0.6` | 6.82 / -4.33 | 18.10 / -1.09 | -0.39 / -2.48 | N | Y | N |
| `entry_pack_refine__skip__skip=-0.020` | 6.70 / -4.33 | 19.86 / -1.39 | -1.02 / -3.54 | N | Y | N |
| `entry_pack_refine__skip_half__skip=-0.020__half=+0.050` | 6.21 / -2.17 | 10.09 / -0.69 | -0.47 / -1.77 | N | Y | N |
| `entry_pack_refine__skip__skip_q=0.4` | 5.97 / -4.51 | 19.87 / -1.33 | 0.47 / -2.60 | N | Y | N |
| `entry_pack_refine__skip__skip_q=0.5` | 1.00 / -7.23 | 16.92 / -1.25 | 3.23 / -1.93 | N | Y | N |
| `entry_pack_refine__skip__skip_q=0.6` | 2.90 / -7.23 | 12.96 / -1.10 | 2.47 / -1.95 | N | Y | N |
| `entry_pack_refine__skip__skip_q=0.7` | 5.09 / -7.23 | 10.36 / -0.60 | 2.01 / -1.30 | N | Y | N |

## Artifacts

- JSON: [`out/futures_ev_skip.json`](out/futures_ev_skip.json)
- Equity: [`out/futures_ev_skip_equity.npz`](out/futures_ev_skip_equity.npz)
- Notebook: [`notebooks/futures_ev_skip.ipynb`](notebooks/futures_ev_skip.ipynb)

**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).
