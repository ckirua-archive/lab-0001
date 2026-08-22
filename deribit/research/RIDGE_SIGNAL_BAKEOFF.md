# Causal ridge signal bakeoff

**Forecast run:** 2026-08-21 17:05 UTC (`research/run_ridge_signal_bakeoff.py`, 29.7s).
**Strategy run:** 2026-08-21 17:24 UTC (`research/run_carry_target_mm_sim.py --ridge-bakeoff`).

**LIVE unchanged** — research-only ridge fair-value offset. Forecast quality PASS; ridge-attributable executable MM equity FAIL on frozen holdout (see Strategy bakeoff).

## Scope

- Panel: causal BTC-PERPETUAL feature/label rows (Wave 1).
- Preprocessing (train only): median impute (panel missing_* flags kept as features), 0.5%/99.5% clip, mean/std scale.
- Models: closed-form ridge `alpha ∈ [0.01, 0.1, 1.0, 10.0, 100.0]`, caps `[0.25, 0.5, 1.0, 2.0]` bps, horizons `[1, 5]` s; plus OLS and equal-weight controls.
- Selection: validation QLIKE-style squared loss (MSE) subject to nonzero sign accuracy ≥ 0.5; freeze before holdout.

## Data

- Panel: `/home/dev/dev/lab/deribit/research/out/causal_ridge_panel/panel.parquet`
- Feature columns (22): `['microprice_disp_bps', 'l1_imbalance', 'spread_bps', 'basis_bps', 'basis_ewma_resid_bps', 'binance_age_s', 'binance_stale', 'mo_alpha', 'flow_imbalance', 'ret_1s_bps', 'ret_3s_bps', 'ret_10s_bps', 'trade_intensity_1s', 'trade_intensity_3s', 'trade_intensity_10s', 'rv_bps', 'range_bps', 'risk_score', 'ewma_sigma', 'missing_binance', 'missing_sizes', 'missing_trades']`
- Splits: train=120,601, validation=57,938, holdout=101,130
- Candidates scored on validation: 256

## Selected model (frozen)

| field | value |
|-------|-------|
| schema | `1` |
| tag | `ridge|all|h1|a0.01|c0.5` |
| family | `all` |
| kind | `ridge` |
| horizon_s | **1** |
| alpha | **0.01** |
| cap_bps | **0.5** |
| target | `y_ret_1s_bps` |
| intercept | 0.000233221 |
| n_features | 22 |

### Forecast metrics

| split | n | MSE | RMSE | corr | R² | sign_acc_nz |
|-------|---|-----|------|------|----|-------------|
| train | 120,601 | 0.101428 | 0.318477 | 0.246655 | 0.0608385 | 0.772684 |
| validation | 57,938 | 0.0338415 | 0.183961 | 0.200337 | -0.00125085 | 0.885873 |
| holdout | 101,130 | 0.0912905 | 0.302143 | 0.263608 | 0.0686338 | 0.811355 |

### Top coefficients (standardized space)

| feature | coefficient |
|---------|-------------|
| `risk_score` | 0.0738901 |
| `range_bps` | -0.0623008 |
| `basis_ewma_resid_bps` | -0.0467651 |
| `microprice_disp_bps` | 0.0436372 |
| `ret_1s_bps` | 0.0169057 |
| `ret_3s_bps` | 0.01393 |
| `rv_bps` | -0.0118452 |
| `flow_imbalance` | 0.00908702 |
| `l1_imbalance` | -0.00435375 |
| `mo_alpha` | 0.00281359 |
| `missing_trades` | 0.00172277 |
| `spread_bps` | 0.00119747 |
| `binance_stale` | -0.00108527 |
| `missing_binance` | -0.00108527 |
| `ewma_sigma` | -0.00106269 |

## Feature-family ablations (ridge winners)

| family | h | alpha | cap | val MSE | val sign_nz | val corr | holdout MSE | holdout sign_nz |
|--------|---|-------|-----|---------|-------------|----------|-------------|---------------|
| `local` | 1 | 100.0 | 0.5 | 0.0346953 | 0.863605 | 0.128556 | 0.094307 | 0.805509 |
| `cartea_flow` | 1 | 100.0 | 0.25 | 0.0338452 | 0.722338 | 0.0751116 | 0.0971834 | 0.633839 |
| `binance_basis` | 1 | 100.0 | 0.25 | 0.0333903 | 0.763396 | 0.179244 | 0.0930217 | 0.71602 |
| `local_flow` | 1 | 100.0 | 0.5 | 0.0347488 | 0.86778 | 0.130717 | 0.0942593 | 0.803935 |
| `local_binance` | 1 | 0.01 | 0.5 | 0.0337665 | 0.888657 | 0.19896 | 0.0913515 | 0.811017 |
| `all` | 1 | 0.01 | 0.5 | 0.0338415 | 0.885873 | 0.200337 | 0.0912905 | 0.811355 |

**Best single-family ridge:** `ridge|binance_basis|h1|a100.0|c0.25` (family=`binance_basis`, h=1, alpha=100.0, cap=0.25; val MSE=0.0333903).

## Controls

| control | tag | val MSE | val sign_nz | holdout MSE |
|---------|-----|---------|-------------|-------------|
| `ols` | `ols|all|h1|a0|c0.25` | 0.0835583 | 0.555324 | 0.137859 |
| `equal_weight` | `equal_weight|all|h1|a0|c0.25` | 0.0801961 | 0.557411 | 0.130561 |

## Strategy bakeoff (Wave 3)

**Run:** 2026-08-21 17:24 UTC (`research/run_carry_target_mm_sim.py --ridge-bakeoff`, frozen `model.json`, no retrain).

**Holdout tape:** Aug 10 00:00 → Aug 11 09:00 UTC (`--window-hours 66`, holdout frac 0.5) — books=673,403 trades=53,603. Maker fees ON. Conventional fee-on metrics (not `markout_adj_pnl` alone).

**LIVE unchanged.**

### Forecast vs executable

| lens | verdict |
|------|---------|
| Forecast quality (Wave 2 freeze) | **PASS** — holdout corr 0.264 / sign_nz 0.811 (`ridge_all` h=1s α=0.01 cap=0.5bps) |
| Ridge-attributable MM equity | **FAIL** — every ridge overlay matched its non-ridge twin on fills/equity/5s markout (join_as + ≤0.5bps fair offset → no tick-level quote change) |
| `ridge_carry_on_fair_tox` promote | **FAIL** (worse fee-on equity and 5s markout than `mid_raw`; fade control dominates) |

### Verdict table (primary holdout)

| arm | verdict | fee-on equity | max DD | signed mo5 USD | fills | fill ratio | inv TW \|Δ\| | max \|Δ\| | hard-fuse | notes |
|-----|---------|---------------|--------|----------------|-------|------------|-------------|-----------|-----------|-------|
| `mid_raw` | BASELINE | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.005373 | 0.006258 | 0.0000 | reference (no predictive mid offset) |
| `fixed_cartea` | REF | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.005373 | 0.006258 | 0.0000 | ≡ mid_raw on this freeze |
| `equal_weight_all` | **FAIL** | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.005373 | 0.006258 | 0.0000 | no improve vs mid_raw |
| `best_single_family_ridge` | **FAIL** | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.005373 | 0.006258 | 0.0000 | no improve vs mid_raw |
| `ridge_all` | **FAIL** | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.005373 | 0.006258 | 0.0000 | ≡ fixed_cartea; no executable edge |
| `fair_tox` | REF | 2.2685 | 3.4609 | 0.00124212 | 6174 | 0.0130 | 0.005292 | 0.006287 | 0.0000 | tox+fair_full beats mid_raw |
| `ridge_fair_tox` | **FAIL** | 2.2685 | 3.4609 | 0.00124212 | 6174 | 0.0130 | 0.005292 | 0.006287 | 0.0000 | formal promote vs mid_raw would PASS, but ridge≡fair_tox |
| `carry_on_fair_tox` | REF | −7.0566 | 10.0022 | 0.00101764 | 8855 | 0.0186 | 0.004779 | 0.011054 | 0.0000 | worse equity/mo5 vs mid_raw |
| `ridge_carry_on_fair_tox` | **FAIL** | −7.0566 | 10.0022 | 0.00101764 | 8855 | 0.0186 | 0.004779 | 0.011054 | 0.0000 | promote FAIL; ≡ carry twin; fade dominates |
| `ridge_carry_fade_control` | CONDITIONAL | 4.3878 | 6.6550 | 0.00116324 | 7053 | 0.0148 | 0.010016 | 0.013310 | 0.0000 | fade control — not promote |

### Frozen promotion rule (applied)

A ridge arm **formal** PASS vs `mid_raw` requires all of:

1. Higher fee-on equity **and** higher signed 5s markout than `mid_raw`
2. Beats or matches `best_single_family_ridge` on those two
3. Fills ≥ 75% of `mid_raw`
4. Inventory TW \|Δ\| and max \|Δ\| ≤ 1.2× `mid_raw`
5. Max drawdown ≤ 1.2× `mid_raw`
6. Hard-fuse rate ≤ baseline + 2pp
7. Improves a majority of holdout UTC sessions (Aug 10, Aug 11)
8. Not dominated by `ridge_carry_fade_control` (fade strictly better on equity **and** mo5)

**Ridge-attributable** strategy PASS additionally requires positive incremental fee-on equity and 5s markout vs the non-ridge twin. Formal PASS with ridge≡twin is scored **FAIL** (forecast ≠ executable).

| ridge arm | formal vs mid_raw | ridge vs twin | strategy |
|-----------|-------------------|---------------|----------|
| `equal_weight_all` | FAIL | ≡ mid_raw path | FAIL |
| `best_single_family_ridge` | FAIL | ≡ mid_raw path | FAIL |
| `ridge_all` | FAIL | ≡ `fixed_cartea` | FAIL |
| `ridge_fair_tox` | PASS | ≡ `fair_tox` | **FAIL** (no ridge incremental) |
| `ridge_carry_on_fair_tox` | **FAIL** | ≡ `carry_on_fair_tox` | **FAIL** |
| `ridge_carry_fade_control` | FAIL | — | CONDITIONAL (not promote) |

### Conventional decomposition notes

Reported per arm in `strategy_bakeoff_summary.json`: fee-on equity, max drawdown, gross spread capture, maker fees, inventory MTM, signed 1s/5s/30s markouts, fills/fill ratio, inventory TW abs, max abs net delta, hard-fuse rate. Do not promote on `markout_adj_pnl` alone.

## Artifacts

- Model (frozen): `research/out/ridge_signal_bakeoff/model.json`
- Forecast metrics: `research/out/ridge_signal_bakeoff/forecast_metrics.json`
- Strategy summary: `research/out/ridge_signal_bakeoff/strategy_bakeoff_summary.json`
- Equity PNG: `research/out/ridge_signal_bakeoff/strategy_bakeoff_equity.png`
- This memo: `research/RIDGE_SIGNAL_BAKEOFF.md`

## Fair-mid consumer contract

```text
fair_mid = mid * exp(clipped_prediction_bps * 1e-4)
```

Families for sim arms: `['local', 'cartea_flow', 'binance_basis', 'local_flow', 'local_binance', 'all']`. Load via `ridge_signal_model.load_ridge_model` (variants: `ridge_all`, `best_single_family_ridge`, `equal_weight_all`).

## Follow-up: visibility / AS cap (2026-08-21)

See [`RIDGE_VISIBILITY.md`](RIDGE_VISIBILITY.md). Confirmed: under `join_as`, L0 BBO overwrite makes ridge fair mute (ridge≡twin). Under `as`, frozen ridge improves vs `mid_raw_as` but still loses to join baseline; larger caps do not bind (`|pred|` p99 < 0.5bps). **Still do-not-promote.**
