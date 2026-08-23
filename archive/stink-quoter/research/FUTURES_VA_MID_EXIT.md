# Futures VA make / mid-exit

**Generated:** 2026-08-10T17:24:16.404711+00:00
**Elapsed:** 233.3s

## Idea

Quote at tick-bar VAL/VAH; exit at mid=(VAL+VAH)/2 or session VWAP or POC; optional one-sided outside-value; optional inventory lean toward mid

Primary substrate: **Binance Vision → 300-tick bars → VA** (not 1m OHLC LVN). See [`FUTURES_TICKBAR_PROFILE.md`](FUTURES_TICKBAR_PROFILE.md).

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Baseline:** trail +8/−4, exit_horizon_m=30, LVN camps
- **VA packs:** exit_mode=`fixed_tp` / `trail_from_tp`, horizon 45–90m
- **Capital:** equity $100 (inventory packs: max_pos=2, half notional/slot)
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** calibrated + live_like
- **Live deploy:** unchanged (`promote_live=false`)

## Feature diagnostics (tick-bar)

- Probe: `PF_XBTUSD` ← `BTCUSDT` @ 300-tick
- VA defined: 100.00%
- Mid defined: 100.00%
- Quote armed: long 79.53% / short 79.43%
- Mean VA width: 118.9 bps

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## Verdict

**NO LIVE PROMOTE — live_like holdout positive but calibrated/DD gate fails**

Best `trail_from_mid_va_mid_macro_h90` knobs={"exit_horizon_m": 90, "exit_mode": "trail_from_tp", "exit_trail_bps": 4.0, "max_depth": 0.08, "mid_kind": "va_mid", "one_sided": false, "substrate": "tick", "tick_n": 300, "va_source": "macro"}. Holdout calibrated 8.70 / -6.33 (Δnet -24.39, ΔDD -4.43, gate=N); live_like 4.52 / -7.16 (Δnet +15.35, ΔDD +4.64, gate=Y). dual_pass=False; ll_positive=True. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. NO LIVE PROMOTE — live_like holdout positive but calibrated/DD gate fails

### Best candidate

- **label:** `trail_from_mid_va_mid_macro_h90`
- **family:** trail_from_mid
- **knobs:** `{"exit_horizon_m": 90, "exit_mode": "trail_from_tp", "exit_trail_bps": 4.0, "max_depth": 0.08, "mid_kind": "va_mid", "one_sided": false, "substrate": "tick", "tick_n": 300, "va_source": "macro"}`
- **dual_pass:** False

| fill | holdout net/dd | Δnet | ΔmaxDD | gate |
|------|---------------:|-----:|-------:|:----:|
| calibrated | 8.70 / -6.33 | -24.39 | -4.43 | N |
| live_like | 4.52 / -7.16 | +15.35 | +4.64 | Y |

## Train mid-definition winner (make pack)

`va_make_mid_va_mid_macro` — train cal 13.18 / -6.66, ll -5.52 / -11.75; holdout cal 6.83 / -6.16, ll -5.76 / -10.23.

## VA make / mid take

| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|
| `va_make_mid_va_mid_session` | 1.04 / -6.18 | 5.91 / -8.32 | -13.36 / -21.33 | N | N | N |
| `va_make_mid_va_mid_macro` | 13.18 / -6.66 | 6.83 / -6.16 | -5.76 / -10.23 | N | Y | N |
| `va_make_mid_vwap_session` | 1.05 / -5.56 | -3.48 / -11.60 | -12.68 / -14.84 | N | N | N |
| `va_make_mid_vwap_macro` | 5.15 / -8.38 | 16.84 / -3.47 | 0.52 / -6.34 | N | Y | N |
| `va_make_mid_poc_session` | 1.87 / -6.28 | 0.48 / -10.24 | -16.36 / -22.30 | N | N | N |
| `va_make_mid_poc_macro` | 9.07 / -6.67 | 11.22 / -4.36 | -3.85 / -7.70 | N | Y | N |

## Trail-from-mid

| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|
| `trail_from_mid_va_mid_macro_h45` | 11.29 / -7.58 | 5.64 / -6.75 | -4.49 / -9.79 | N | Y | N |
| `trail_from_mid_va_mid_macro_h90` | 2.73 / -12.95 | 8.70 / -6.33 | 4.52 / -7.16 | N | Y | N |

## One-sided mean reversion into value

| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|
| `onesided_va_mid_session` | 4.84 / -4.06 | 3.13 / -5.44 | -4.71 / -10.81 | N | Y | N |
| `onesided_va_mid_macro` | 3.66 / -5.10 | 6.53 / -4.50 | -4.35 / -8.82 | N | Y | N |
| `onesided_vwap_session` | -0.12 / -5.26 | 1.46 / -5.09 | -4.15 / -7.88 | N | Y | N |
| `onesided_vwap_macro` | -0.10 / -7.17 | 9.50 / -3.88 | 1.65 / -3.79 | N | Y | N |
| `onesided_poc_session` | -1.46 / -10.15 | 5.53 / -5.64 | -1.28 / -7.10 | N | Y | N |
| `onesided_poc_macro` | 2.68 / -5.82 | 2.24 / -5.77 | -4.07 / -7.86 | N | Y | N |

## Inventory / VA skew

| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|
| `inv_skew_va_mid_macro_f0.35` | 2.24 / -3.51 | 2.27 / -3.21 | -2.64 / -4.66 | N | Y | N |
| `inv_skew_va_mid_macro_f0.50` | 2.24 / -3.51 | 2.27 / -3.21 | -2.64 / -4.66 | N | Y | N |
| `inv_skew_va_mid_macro_f0.65` | 2.24 / -3.51 | 2.27 / -3.21 | -2.64 / -4.66 | N | Y | N |

## Ablation: 1m OHLC VA (not primary)

| label | train cal | holdout cal | holdout ll | cal gate | ll gate | dual |
|-------|----------:|------------:|-----------:|:--------:|:-------:|:----:|
| `ablation_1m_va_mid_macro` | -8.51 / -13.84 | -0.94 / -6.12 | -8.03 / -10.01 | N | Y | N |

## Artifacts

- JSON: [`out/futures_va_mid_exit.json`](out/futures_va_mid_exit.json)
- Equity: [`out/futures_va_mid_exit_equity.npz`](out/futures_va_mid_exit_equity.npz)
- Levels plot: [`out/futures_va_mid_exit_levels.npz`](out/futures_va_mid_exit_levels.npz)
- Notebook: [`notebooks/futures_va_mid_exit.ipynb`](notebooks/futures_va_mid_exit.ipynb)
- Code: `stink_quoter/strategy/va_mid_exit.py`, `research/futures_va_mid_exit.py` (+ `fixed_tp` / `trail_from_tp` exit hooks)

## Live deploy

**Unchanged.** Research-only; `promote_live=false`.
