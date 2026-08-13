# Futures inventory model (`futures_inventory_model`)

**Generated:** 2026-08-11T10:12:21.504163+00:00
**Elapsed:** 359.3s

## Setup

- **Model:** AS-style exponential inventory sizing + reservation/depth skew
- **Book:** live10 `DEFAULT_LIVE_PF`
- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100
- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01
- **Fill profiles:** calibrated + live_like (always)
- **Inventory:** `q` = signed open notional / clip_usd (`max_notional`≈$40); hard `|q|≤q_max`
- **Size:** bid∝exp(−κq), ask∝exp(+κq), capped at 1.0 (= live clip at q=0)
- **Skew:** depth' = depth·(1±γ·q/q_max); optional skip same-side when |q|≥0.15
- **Live deploy:** unchanged unless dual-clear + paper soak (default: frozen)

## Ideas screened

1. Virtual q (max_pos=1 + scale-in 0.4) with AS size on adds
2. True multi-clip (max_pos=2) under `|q|≤q_max` + exp size
3. Reservation / depth skew (gamma)
4. Optional stack on entry pack `flow_off` + `min_depth=0.012`
5. Crude scale-in control (no AS) for comparison

## Baseline (live twin)

| fill | holdout net | maxDD | fills | fees |
|------|------------:|------:|------:|-----:|
| calibrated | 33.09 | -1.90 | 803 | 24.90 |
| live_like | -10.82 | -11.80 | 714 | 27.95 |

## Verdict

**NO LIVE PROMOTE — best `entry_multi_size_k1.0_q2.0_mp2_noskip` is paper-worthy (dual-pass or near-BE live_like with healthy cal) but does not clear live_like≥0 promote bar. Deploy frozen.**

Best `entry_multi_size_k1.0_q2.0_mp2_noskip` knobs={"gamma": 0.0, "inventory_size_scale": false, "kappa": 1.0, "max_positions": 2, "mode": "multi_clip", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "q_max": 2.0, "sell_flow_arm": false, "skip_same_side": false, "substrate": "entry_pack"}. dual_pass=True; ll_positive=False; promote_eligible=False; paper_worthy=True.

**Holdout vs baseline:** calibrated **45.00 / -1.89** (Δnet +11.91) · live_like **-9.13 / -10.65** (Δnet +1.69, ΔDD +1.15). maker_touch_p ∈ {0.5,0.7,0.9} all gate=Y.

**Context:** entry-pack substrate alone remains stronger on live_like (−8.27 / −9.61). Plain multi-clip / virtual-q without entry pack do **not** dual-pass (multi worsens live_like; virtual crushes calibrated). Inventory is paper-worthy only as an entry-pack stack; not a live promote.

## Top 3 packs (holdout)

| rank | label | family | holdout cal | holdout ll | dual | ll≥0 | paper |
|-----:|-------|--------|------------:|-----------:|:----:|:----:|:-----:|
| 1 | `entry_multi_size_k1.0_q2.0_mp2_noskip` | entry_stack | 45.00 / -1.89 | -9.13 / -10.65 | Y | N | Y |
| 2 | `entry_virtual_q_k0.5_scale0.4` | entry_stack | 16.30 / -1.03 | -4.51 / -5.23 | N | N | N |
| 3 | `entry_virtual_skew_k0.5_g0.5_scale0.4` | entry_stack | 16.30 / -1.03 | -4.51 / -5.23 | N | N | N |

### Top-3 detail

1. **`entry_multi_size_k1.0_q2.0_mp2_noskip`** — knobs=`{"gamma": 0.0, "inventory_size_scale": false, "kappa": 1.0, "max_positions": 2, "mode": "multi_clip", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "q_max": 2.0, "sell_flow_arm": false, "skip_same_side": false, "substrate": "entry_pack"}`
   - train cal/ll: 106.87 / -1.47 / -5.71 / -12.51
   - holdout cal/ll: 45.00 / -1.89 / -9.13 / -10.65
   - dual=Y ll+=N paper=Y promote_elig=N

2. **`entry_virtual_q_k0.5_scale0.4`** — knobs=`{"gamma": 0.0, "kappa": 0.5, "max_positions": 1, "mode": "virtual_partial_scale", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "q_max": 1.0, "scale_start": 0.4, "sell_flow_arm": false, "substrate": "entry_pack"}`
   - train cal/ll: 36.84 / -0.70 / -1.21 / -4.05
   - holdout cal/ll: 16.30 / -1.03 / -4.51 / -5.23
   - dual=N ll+=N paper=N promote_elig=N

3. **`entry_virtual_skew_k0.5_g0.5_scale0.4`** — knobs=`{"gamma": 0.5, "kappa": 0.5, "max_positions": 1, "mode": "virtual_partial_scale_skew", "profile_max_depth": 0.03, "profile_min_depth": 0.012, "q_max": 1.0, "scale_start": 0.4, "sell_flow_arm": false, "substrate": "entry_pack"}`
   - train cal/ll: 36.84 / -0.70 / -1.21 / -4.05
   - holdout cal/ll: 16.30 / -1.03 / -4.51 / -5.23
   - dual=N ll+=N paper=N promote_elig=N

## Sensitivity (maker_touch_p on holdout calibrated)

| p | candidate | baseline | gate |
|--:|----------:|---------:|:----:|
| 0.5 | 43.08 / -1.90 | 31.25 / -1.92 | Y |
| 0.7 | 45.00 / -1.89 | 33.09 / -1.90 | Y |
| 0.9 | 47.34 / -1.81 | 35.17 / -1.87 | Y |

all_pass=Y

## Full leaderboard

| label | family | pass | train cal | holdout cal | holdout ll | dual | ll≥0 | paper |
|-------|--------|-----:|----------:|------------:|-----------:|:----:|:----:|:-----:|
| `entry_pack_flow_off_min012` | entry_substrate | 0 | 90.90 / -1.75 | 40.59 / -1.69 | -8.27 / -9.61 | Y | N | Y |
| `entry_multi_size_k1.0_q2.0_mp2_noskip` | entry_stack | 3 | 106.87 / -1.47 | 45.00 / -1.89 | -9.13 / -10.65 | Y | N | Y |
| `entry_virtual_q_k0.5_scale0.4` | entry_stack | 3 | 36.84 / -0.70 | 16.30 / -1.03 | -4.51 / -5.23 | N | N | N |
| `entry_virtual_skew_k0.5_g0.5_scale0.4` | entry_stack | 3 | 36.84 / -0.70 | 16.30 / -1.03 | -4.51 / -5.23 | N | N | N |
| `entry_virtual_skew_k0.5_g1.0_scale0.4` | entry_stack | 3 | 36.84 / -0.70 | 16.30 / -1.03 | -4.51 / -5.23 | N | N | N |
| `virtual_q_k2.0_scale0.4` | virtual_q | 1 | 30.10 / -0.89 | 13.18 / -0.97 | -5.48 / -5.88 | N | N | N |
| `virtual_q_k1.5_scale0.4` | virtual_q | 1 | 30.11 / -0.89 | 13.16 / -1.01 | -5.73 / -6.13 | N | N | N |
| `virtual_q_k1.0_scale0.4` | virtual_q | 1 | 30.14 / -0.89 | 13.13 / -1.06 | -6.01 / -6.41 | N | N | N |
| `virtual_q_k0.5_scale0.4` | virtual_q | 1 | 30.16 / -0.89 | 13.10 / -1.13 | -6.35 / -6.75 | N | N | N |
| `virtual_skew_k0.5_g0.5_scale0.4` | virtual_skew | 2 | 30.16 / -0.89 | 13.10 / -1.13 | -6.35 / -6.75 | N | N | N |
| `virtual_skew_k0.5_g1.0_scale0.4` | virtual_skew | 2 | 30.16 / -0.89 | 13.10 / -1.13 | -6.35 / -6.75 | N | N | N |
| `scale_in_0.4_not_uw_control` | scale_control | 1 | 30.19 / -0.89 | 13.05 / -1.20 | -6.77 / -7.17 | N | N | N |
| `multi_skew_k2.0_q2.0_g0.5_mp2` | multi_skew | 2 | 80.02 / -1.82 | 35.25 / -1.95 | -10.67 / -11.64 | N | N | N |
| `multi_skew_k2.0_q2.0_g1.0_mp2` | multi_skew | 2 | 80.02 / -1.82 | 35.25 / -1.95 | -10.67 / -11.64 | N | N | N |
| `multi_skew_k1.5_q2.0_g0.5_mp2` | multi_skew | 2 | 81.05 / -1.82 | 35.60 / -1.95 | -10.88 / -11.86 | N | N | N |
| `multi_skew_k1.5_q2.0_g1.0_mp2` | multi_skew | 2 | 81.05 / -1.82 | 35.60 / -1.95 | -10.88 / -11.86 | N | N | N |
| `multi_skew_k1.0_q2.0_g0.5_mp2` | multi_skew | 2 | 82.65 / -1.82 | 36.14 / -1.95 | -11.22 / -12.20 | N | N | N |
| `multi_skew_k1.0_q2.0_g1.0_mp2` | multi_skew | 2 | 82.65 / -1.82 | 36.14 / -1.95 | -11.22 / -12.20 | N | N | N |
| `multi_skew_k0.5_q2.0_g0.5_mp2` | multi_skew | 2 | 85.14 / -1.82 | 37.01 / -1.95 | -11.77 / -12.75 | N | N | N |
| `multi_skew_k0.5_q2.0_g1.0_mp2` | multi_skew | 2 | 85.14 / -1.82 | 37.01 / -1.95 | -11.77 / -12.75 | N | N | N |
| `multi_size_k1.5_q1.5_mp2` | multi_size | 1 | 82.30 / -1.47 | 36.01 / -1.90 | -12.88 / -13.86 | N | N | N |
| `multi_size_k1.5_q2.0_mp2` | multi_size | 1 | 82.30 / -1.47 | 36.01 / -1.90 | -12.88 / -13.86 | N | N | N |
| `multi_size_k2.0_q1.5_mp2` | multi_size | 1 | 81.32 / -1.48 | 34.86 / -1.92 | -13.08 / -14.06 | N | N | N |
| `multi_size_k2.0_q2.0_mp2` | multi_size | 1 | 81.32 / -1.48 | 34.86 / -1.92 | -13.08 / -14.06 | N | N | N |
| `multi_size_k1.0_q1.5_mp2` | multi_size | 1 | 83.88 / -1.47 | 36.55 / -1.90 | -13.20 / -14.18 | N | N | N |
| `multi_size_k1.0_q2.0_mp2` | multi_size | 1 | 83.88 / -1.47 | 36.55 / -1.90 | -13.20 / -14.18 | N | N | N |
| `multi_size_k0.5_q1.5_mp2` | multi_size | 1 | 85.97 / -1.47 | 37.23 / -1.90 | -13.63 / -14.61 | N | N | N |
| `multi_size_k0.5_q2.0_mp2` | multi_size | 1 | 86.34 / -1.47 | 37.41 / -1.90 | -13.71 / -14.69 | N | N | N |
| `multi_size_k1.0_q2.0_mp2_noskip` | multi_size | 1 | 85.12 / -1.77 | 36.90 / -2.06 | -16.39 / -17.64 | N | N | N |

## Process notes

- Pass 1: virtual q (scale-in) vs true multi-clip size-only κ×q_max.
- Pass 2: gamma reservation skew on train-best size packs.
- Pass 3: stack survivors on entry pack `flow_off`+`min_depth=0.012`.
- Hot paths: numba inventory math (`stink_quoter/futures/inventory.py`) + numpy sim.
- PROMOTION: research/paper only unless dual-clear + sensitivity + paper soak.

## Artifacts

- JSON: [`out/futures_inventory_model.json`](out/futures_inventory_model.json)
- Equity: [`out/futures_inventory_model_equity.npz`](out/futures_inventory_model_equity.npz)
- Notebook: [`notebooks/futures_inventory_model.ipynb`](notebooks/futures_inventory_model.ipynb)
- Code: `research/futures_inventory_model.py`, `InventoryPolicy` in `stink_quoter/futures/inventory.py`

