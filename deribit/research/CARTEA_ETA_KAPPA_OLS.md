# Cartea eta/kappa rolling OLS vs fixed defaults

**Run:** 2026-08-20 22:41 UTC (script `research/run_cartea_eta_kappa_ols_sim.py`).

**LIVE unchanged** — `DERIBIT_MM_MO_ALPHA_OLS` defaults **OFF**; no paper/LIVE restart.
No ClickHouse MCP (native `~/.env` client).

## Equations (Cartea + OLS)

Latent MO alpha (discrete AR(1), `mo_alpha.alpha_step`):

```text
alpha_{t+dt} = exp(-kappa * dt) * alpha_t + eta+ * n_buy_t - eta- * n_sell_t
```

OLS calibration (latent alpha unobserved) — unit-jump filters + short-horizon mid return:

```text
f+_t = exp(-kappa * dt) * f+_{t-1} + n_buy_t
f-_t = exp(-kappa * dt) * f-_{t-1} + n_sell_t
r_{t->t+h} (bps) = eta+ * f+_t - eta- * f-_t + eps
```

- Bin `dt=0.1s`, forward horizon `h=1.0s`.
- kappa grid `[0.2, 0.5, 1.0, 2.0, 5.0]` by max in-sample R^2; eta+/- ridge OLS.
- Window `rolling`, lookback `1800.0s`, refit every `60.0s` (causal).

## Data

- ClickHouse deribit_btc (3 names, last 4h)
- Full window: `2026-08-11 05:00:18.400000+00:00` → `2026-08-11 09:00:20.200000+00:00` (4.0h)
- Holdout frac=0.5; holdout books=35,477 trades=9,115
- OLS spot instrument: `BTC-PERPETUAL`

## Arms (holdout)

| arm | final equity | max DD | markout-adj | fills | inv_TW | max\|net\| | fuse |
|-----|--------------|--------|-------------|-------|--------|-----------|------|
| `cartea_fixed` | 0.8370 | 0.4813 | 0.1420 | 519 | 0.00238347 | 0.00902178 | 0.0000 |
| `cartea_ols_rolling` | -0.4500 | 1.8979 | -1.3777 | 618 | 0.00710216 | 0.0106529 | 0.0000 |

**Winner (markout-adj):** `cartea_fixed` (delta adj=-1.5196776842298736).

## OLS diagnostics

- fits=120 ok=120 | kappa mean/med=3.788/5.000 | eta+ mean=0.043 eta- mean=0.049 | R^2 mean/med=0.0297/0.0306

## Gate

**Verdict: FAIL** — Rolling OLS does not clear gates vs fixed (adj -1.3777 vs 0.1420; fills 618/519; hard 2/4). Prefer fixed Cartea. Winner=cartea_fixed.

- markout-adj better: `False`
- fills not collapsing (>= 0.75x fixed): `True`
- inv_TW <= 1.2x fixed: `False`
- max\|net\| <= 1.2x fixed: `True`
- multi-window: `False` (1/3 — majority of evaluated windows: OLS markout-adj >= fixed and fills >= 0.75x)

## Artifacts

- JSON: `cartea_eta_kappa_ols_summary.json`
- PNG: `cartea_eta_kappa_ols_summary.png`
- Notebook: `notebooks/cartea_eta_kappa_ols.ipynb`
- Module: `deribit_mm/strategy/mo_alpha_ols.py` (default OFF)
- Tests: `tests/test_mo_alpha_ols.py`

## Next deploy (paper-cartea A/B — not tonight)

1. Keep LIVE `MO_ALPHA=0` / no OLS.
2. On paper-cartea soak only: shadow-log OLS fits; compare journal markout vs fixed env knobs.
3. If multi-day PASS: dual paper units (`paper-cartea` fixed vs `paper-cartea-ols`) with `DERIBIT_MM_MO_ALPHA_OLS=1` on the OLS unit only.
4. Promote only if OLS beats fixed on markout-adj + participation; then consider LIVE.

## Explicit non-goals

- No LIVE / paper systemd restart from this script
- No enabling `DERIBIT_MM_MO_ALPHA_OLS` on LIVE

