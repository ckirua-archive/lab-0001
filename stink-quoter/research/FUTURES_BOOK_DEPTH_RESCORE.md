# Futures book + depth rescore (calibrated)

**Scope:** offline sim only — live futures deploy untouched.

**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Frozen:** max_positions=1, trail +8/−4 bps else 15m, mode=both
**Primary fill profile:** `calibrated` (also report `live_like` stress)
**Generated:** unix 1786323516 (158.7s)

## Winner (train-selected)

- **Config:** `full10__shared_0.01`
- **Book:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD
- **Depth:** shared min_depth=0.01 max=0.03
- **Train calibrated:** net $75.62 / maxDD -1.23 (fills=1154, fees=34.01)
- **Holdout calibrated:** net $37.88 / maxDD -2.14 (fills=876, fees=27.24)

## vs calibrated live baseline

- **Baseline holdout:** net $37.80 / maxDD -2.14
- **Winner Δ holdout net:** $+0.08
- **Winner Δ holdout maxDD:** +0.00 (higher is better)

**Promotion gate (`calibrated`):** FAIL — holdout net and/or maxDD does not beat baseline

## Trim pack vs baseline (holdout calibrated)

Train selected the live twin (`full10__shared_0.01`). Every keep6 / deeper-depth cell is **worse on train calibrated net**, and also **worse on holdout calibrated net** vs baseline ~$37.80 — so the trim pack does **not** clear the promotion gate (need holdout net **and** maxDD to beat baseline).

## Matrix (max_positions=1)

| config | train cal net/dd | holdout cal net/dd | holdout live_like net/dd | holdout cal fills |
|--------|-----------------:|-------------------:|-------------------------:|------------------:|
| full10__shared_0.01 | 75.62 / -1.23 | 37.88 / -2.14 | -24.15 / -24.57 | 876 |
| full10__shared_0.015 | 43.80 / -0.60 | 14.13 / -1.52 | -4.72 / -5.50 | 233 |
| full10__per_symbol | 43.94 / -0.60 | 15.36 / -1.56 | -6.22 / -6.96 | 293 |
| keep6__shared_0.01 | 57.99 / -1.23 | 18.63 / -1.44 | -14.19 / -14.65 | 508 |
| keep6__shared_0.015 | 31.58 / -0.61 | 7.65 / -1.14 | -2.99 / -3.81 | 122 |
| keep6__per_symbol | 32.21 / -0.61 | 9.04 / -1.01 | -4.75 / -5.41 | 185 |

## Notes

- Books: full 10-name live book vs keep {XBT,ETH,XRP,ADA,ZEC,SUI} from prior `live_like` study.
- Depth: shared `[0.01,0.03]` vs shared min_depth `0.015` vs frozen per-symbol mins from `FUTURES_PER_SYMBOL_TUNING.md` (XBT→0.008, others→0.015).
- Train selects the winner; holdout scores the gate. Live unchanged.
