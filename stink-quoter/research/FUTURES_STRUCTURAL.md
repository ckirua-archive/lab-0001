# Futures structural (fallback track)

**Generated:** 2026-08-10T15:38:53.289949+00:00
**Elapsed:** 1048.8s

## Setup

- **Book:** live10 `DEFAULT_LIVE_PF`
- **Trail:** +8/−4 (fixed)
- **Exit:** `exit_horizon_m=30` (current live baseline)
- **Capital (baseline):** equity $100, max_positions=1, max_notional≈40
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Live deploy:** unchanged (this track does not edit systemd)

## Framing

Structural packs are the **fallback** track. Recommend a live structural change **only if** sibling EV-skip / exit-micro studies fail to make `live_like` holdout green. Primary structural gate: `live_like` holdout **net ≥ $0.5** with calibrated OK and DD not worse than baseline. Default **NO LIVE PROMOTE**.

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

Train calibrated: 75.24 / -2.18; train live_like: -6.69 / -12.92.

## PROMOTION

**NO LIVE PROMOTE — no structural pack makes live_like holdout positive; nothing clears primary gate. Keep as fallback scorecard only.**

Best structural `cap_loss0.5_notional20_maxpos1` knobs={"max_loss_usd": 0.5, "max_notional": 20.0, "max_positions": 1}. Holdout calibrated 16.55 / -0.95 fills=803 (Δnet -16.55, ΔDD +0.95, gate=N); live_like -5.41 / -5.90 fills=714 (Δnet +5.41, ΔDD +5.90, gate=Y). ll_positive=False; eligible=False. Baseline holdout cal 33.09 / -1.90, ll -10.82 / -11.80. NO LIVE PROMOTE — no structural pack makes live_like holdout positive; nothing clears primary gate. Keep as fallback scorecard only.

**PROMOTION:** Do **not** change live deploy from this structural study. Structural is scored fully now as a **fallback** catalog. Recommend a live structural change **only if** EV-skip / exit-micro (sibling studies) fail to make `live_like` holdout green. No structural pack turned live_like holdout clearly positive with acceptable DD — document as cleared-negative fallback scorecard. Tight notional/loss caps improve live_like DD but keep net negative and cut calibrated EV; closer camps and capital scale do not rescue positivity; fixed_depth 0.005 is zero-fill (invalid).

### Best structural pack

- **label:** `cap_loss0.5_notional20_maxpos1`
- **family / pass:** inventory / 1
- **knobs:** `{"max_loss_usd": 0.5, "max_notional": 20.0, "max_positions": 1}`
- **dual_pass (vs baseline):** False
- **ll_holdout_positive:** False
- **structural_promote_eligible:** False

| fill | holdout net/dd | fills | fees | Δnet | ΔmaxDD | gate |
|------|---------------:|------:|-----:|-----:|-------:|:----:|
| calibrated | 16.55 / -0.95 | 803 | 12.45 | -16.55 | +0.95 | N |
| live_like | -5.41 / -5.90 | 714 | 13.98 | +5.41 | +5.90 | Y |

## Closer camps

| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |
|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|
| `closer_min=0.004_max=0.01` | 0.21 / -3.08 | 0.82 / -2.10 | -12.99 / -13.83 | 302/272 | N | N | N | N |
| `closer_min=0.005_max=0.01` | 0.03 / -3.50 | 0.83 / -2.10 | -13.02 / -13.87 | 300/271 | N | N | N | N |
| `closer_min=0.006_max=0.01` | 0.02 / -3.72 | 0.60 / -2.00 | -13.71 / -14.21 | 301/274 | N | N | N | N |
| `closer_min=0.008_max=0.01` | 0.09 / -3.59 | 0.91 / -1.71 | -14.05 / -14.54 | 303/283 | N | N | N | N |
| `closer_min=0.004_max=0.012` | 13.96 / -2.48 | 5.89 / -2.33 | -18.79 / -19.50 | 553/488 | N | N | N | N |
| `closer_min=0.005_max=0.012` | 13.95 / -2.48 | 5.95 / -2.33 | -18.79 / -19.50 | 549/487 | N | N | N | N |
| `closer_min=0.008_max=0.012` | 13.89 / -2.49 | 7.27 / -2.27 | -18.90 / -19.04 | 561/501 | N | N | N | N |
| `closer_min=0.006_max=0.012` | 13.76 / -2.49 | 5.67 / -2.31 | -19.53 / -19.68 | 550/487 | N | N | N | N |
| `closer_min=0.005_max=0.015` | 32.32 / -2.46 | 19.38 / -2.52 | -21.21 / -22.22 | 783/679 | N | N | N | N |
| `closer_min=0.004_max=0.015` | 31.52 / -2.46 | 19.46 / -2.53 | -21.25 / -22.26 | 786/678 | N | N | N | N |
| `closer_min=0.006_max=0.015` | 32.81 / -2.46 | 19.07 / -2.53 | -22.15 / -22.50 | 782/677 | N | N | N | N |
| `closer_min=0.008_max=0.015` | 32.62 / -2.48 | 19.64 / -2.54 | -22.16 / -22.50 | 791/682 | N | N | N | N |
| `closer_min=0.005_max=0.02` | 54.35 / -2.46 | 26.16 / -2.31 | -23.16 / -24.05 | 921/799 | N | N | N | N |
| `closer_min=0.004_max=0.02` | 53.89 / -2.46 | 26.22 / -2.31 | -23.19 / -24.08 | 925/798 | N | N | N | N |
| `closer_min=0.008_max=0.02` | 54.40 / -2.48 | 26.45 / -2.27 | -23.88 / -24.23 | 930/802 | N | N | N | N |
| `closer_min=0.006_max=0.02` | 54.67 / -2.48 | 25.85 / -2.32 | -24.21 / -24.56 | 921/795 | N | N | N | N |

## Inventory / max_pos / notional

| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |
|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|
| `cap_loss0.5_notional20_maxpos1` | 37.62 / -1.09 | 16.55 / -0.95 | -5.41 / -5.90 | 803/714 | N | Y | N | N |
| `cap_notional20_maxpos1` | 42.57 / -1.24 | 17.40 / -0.95 | -5.54 / -6.03 | 803/714 | N | Y | N | N |
| `cap_notional30_maxpos1` | 63.00 / -1.81 | 26.01 / -1.42 | -8.12 / -8.85 | 803/714 | N | Y | N | N |
| `inv_maxpos2_half_slot_invscale` | 42.91 / -0.87 | 18.73 / -1.20 | -9.07 / -9.81 | 976/949 | N | Y | N | N |
| `cap_loss0.5_maxpos1` | 42.09 / -1.11 | 21.57 / -1.38 | -9.07 / -9.84 | 803/714 | N | Y | N | N |
| `inv_maxpos3_third_slot_eq` | 33.06 / -0.63 | 13.46 / -1.22 | -9.09 / -9.76 | 1005/1062 | N | Y | N | N |
| `inv_maxpos2_half_slot_eq` | 46.97 / -1.13 | 20.30 / -1.16 | -11.06 / -11.96 | 976/949 | N | N | N | N |
| `inv_maxpos2_notional20_loss1` | 52.88 / -1.32 | 21.38 / -1.15 | -11.23 / -12.13 | 976/949 | N | N | N | N |

## Capital scale sensitivity

| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |
|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|
| `capital_eq250_live_fn` | 75.24 / -2.18 | 33.09 / -1.90 | -10.82 / -11.80 | 803/714 | N | N | N | N |
| `capital_eq500_live_fn` | 75.24 / -2.18 | 33.09 / -1.90 | -10.82 / -11.80 | 803/714 | N | N | N | N |
| `capital_eq100_proportional` | 75.24 / -2.18 | 33.09 / -1.90 | -10.82 / -11.80 | 803/714 | N | N | N | N |
| `capital_eq250_proportional` | 188.11 / -5.44 | 82.74 / -4.74 | -27.05 / -29.49 | 803/714 | N | N | N | N |
| `capital_eq500_proportional` | 376.22 / -10.88 | 165.47 / -9.49 | -54.10 / -58.99 | 803/714 | N | N | N | N |

## Non-stink sibling (fixed_depth)

| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |
|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|
| `sibling_fixed_depth_0.01` | 84.47 / -4.10 | 79.81 / -2.33 | -69.65 / -70.53 | 3490/2501 | N | N | N | N |
| `sibling_fixed_depth_0.005` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0/0 | N | N | N | N |

## Pass-2 combinations

| label | train cal | holdout cal | holdout ll | fills cal/ll | cal gate | ll gate | ll>0 | dual |
|-------|----------:|------------:|-----------:|-------------:|:--------:|:-------:|:----:|:----:|
| `combo_closer_min=0.006_max=0.02__cap_notional20_maxpos1` | 29.51 / -1.40 | 13.45 / -1.16 | -12.12 / -12.30 | 921/795 | N | N | N | N |
| `combo_closer_min=0.006_max=0.02__notional20` | 29.51 / -1.40 | 13.45 / -1.16 | -12.12 / -12.30 | 921/795 | N | N | N | N |

### Capital scaling note

`futures_live_params(equity)` keeps `max_notional=min(40, eq·0.4)` and `max_loss_usd=1.0` fixed — so $250/$500 under `live_fn` mostly expands `max_open_risk` without larger per-fill size. `proportional` scales notional and max_loss with equity (true capital sensitivity).

## Artifacts

- JSON: [`out/futures_structural.json`](out/futures_structural.json)
- Equity: [`out/futures_structural_equity.npz`](out/futures_structural_equity.npz)
- Notebook: [`notebooks/futures_structural.ipynb`](notebooks/futures_structural.ipynb)

**Related:** EV-skip / exit-micro siblings remain the preferred path to green `live_like`; structural stays fallback-only unless those fail.

**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).
