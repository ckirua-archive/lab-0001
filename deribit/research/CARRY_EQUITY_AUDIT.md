# Carry equity audit — mid / RV / hedge / features

**Date:** 2026-08-21  
**Scope:** Diagnosis only (no LIVE / no sim “fix” of PnL).  
**Source curve:** `research/out/carry_target_mm_summary.json` → `arms_full[carry_target_mm].equity_curve`  
**Producer:** `research/run_carry_target_mm_sim.py`  
**Viewer:** `notebooks/carry_target_equity_quotes.ipynb`

## Verdict

Ugly equity is **(a) expected** for this thin carry overlay on fee-on join_as + XS inventory control — **not** a clear mid/hedge accounting bug.

- `carry_target_mm` ends **−0.25 USD** (fees ~0.62) on the Aug-11 ~2h holdout — **better** than `xs_delta_hedge` (−0.68) and `xs_cont_phi` (−0.64).
- Absolute profit was never the promote metric; **markout-adj** vs XS / Cont-φ was (`PASS` at adj=−0.93 ≥ phi=−1.49).
- Richer lab sims that turn on Binance fair mid / full fair-mid / Cartea-α-only can show **positive** equity on the same tape; this carry run does **not** enable those.

## What the notebook plots

| Panel | Clock | Meaning |
|-------|-------|---------|
| §2 Carry multi-arm equity | **2026-08-11** sim holdout | Offline reproducible PnL (all five arms) |
| §3 Fair-mid / AS features | same holdout (when JSON aligned) | Absolute MM story |
| §4 Track B (`fair_tox` vs `carry_on_fair_tox`) | same holdout | filled from `carry_on_fair_mm_summary.json` — see notebook §4 |
| §5 Bid/ask + hides (CH) | **pinned to sim `[t0,t1]`** or skipped | No silent cross-day mix |
| §6 Account snapshots (CH) | same pinned window | Shared-account BTC equity — **not** carry sim |

Do not read quote aesthetics and sim equity as one continuous story.

## PnL accounting (what is in / out)

**In `equity_usd`:**

- Cash from fills at quote price ± **maker fees**
- Mark-to-**raw Deribit BBO mid**: `cash + Σ pos[n] × last_mid[n]`
- Sampled every 2s (`EQUITY_STRIDE_MS`)

**Out:**

- Funding / basis carry cashflows
- Markout inside the curve (markout is a **separate** diagnostic: `markout_adj = maker_pnl − Σ 5s fill markouts`)
- Fair-mid / Binance / toxicity / OLS regressions as pricing inputs

No accounting bug found: same mark-to-mid + maker-fee convention as other deribit research sims.

## Mid model — **no** (not “proper” research fair mid)

| Component | Carry sim |
|-----------|-----------|
| Reservation reference | Local book mid (join_as / AS) |
| `DERIBIT_MM_FAIR_MID` | **OFF** (default) |
| `DERIBIT_MM_BASIS_FEATURES` / Binance blend | **OFF**; sim never passes `binance_*` |
| Inventory skew | AS reservation around that mid + XS soft/hard / RO |

## Vol / RV — split roles

| Estimator | Feeds |
|-----------|--------|
| **EWMA σ from consecutive mids** (`update_vol_from_mids`) | AS reservation / half-spread |
| **RV24** (CH `price_indexes` 1m log-return std × √(365.25·24·60)·100) | **Carry target Δ\* only** (with DVOL → premium → z → score) |

RV24 does **not** reprice the mid. Pricing vol ≠ carry RV.

## Hedge — **yes** for XS-style inventory, **no** for full economic hedge PnL

On for `carry_target_mm`: `XS_DELTA_HEDGE`, reduce-only, inventory withdraw, Cont-φ, soft/hard bands on `|net − Δ*|`.

Hedge “valuation” = same mark-to-mid equity (no funding, no options gamma). Target is a small tilt (`tilt_frac=0.15` of 0.05 BTC equity).

## MM features / regressions

| Feature | Carry arm |
|---------|-----------|
| Cartea MO-α (`MO_ALPHA=1`) | **ON** |
| Cont-φ | **ON** |
| Toxicity gate | **OFF** |
| Fair-mid / microprice / Binance blend | **OFF** |
| Toxicity / RV-widen / OLS feature arms | **OFF** (those live in `run_as_features_equity_sim.py` / `run_fair_mid_equity_sim.py`) |

Carry is an **inventory-target overlay**, not a full MM feature bake-off.

## Notebook map (Track A)

See `notebooks/carry_target_equity_quotes.ipynb`:

| Section | Content |
|---------|---------|
| **§2 Panel A** | Multi-arm carry overlay (`arms_full` ×5) + end-level equity / markout-adj / verdict table |
| **§3 Panel B** | Absolute MM: `fair_mid_equity_summary.json` + `as_strategy_features_equity.json` (same holdout when aligned) |
| **§4 Panel C** | Track B overlay: `fair_tox` vs `carry_on_fair_tox` from `carry_on_fair_mm_summary.json` (PASS: adj −0.57 ≥ fair_tox −1.32) |
| **§5 Quotes** | CH quotes **pinned** to sim `[t0,t1]`; skipped with callout if no rows (no Aug-21/Aug-11 mix) |

Fair-mid / AS JSON on disk already match the carry holdout clock (2026-08-11 07:00→09:00); refresh only if misaligned.

Track B memo: `research/CARRY_ON_FAIR_MM.md`. Notebook §4 is the filled equity overlay.

## Ridge equity note (Wave 3 — 2026-08-21)

Forecast quality **PASS**; ridge-attributable executable MM equity **FAIL** — every ridge arm matched its non-ridge twin on fee-on equity / fills / 5s markout (join_as + ≤0.5bps offset → no tick-level quote change). `ridge_carry_on_fair_tox` promote **FAIL**.

Do not read forecast metrics as equity evidence. Detail: [`RIDGE_SIGNAL_BAKEOFF.md`](RIDGE_SIGNAL_BAKEOFF.md); strategy arms: `out/ridge_signal_bakeoff/strategy_bakeoff_summary.json`.

## Multi-strat risk allocator (research — 2026-08-21)

Phase A capital-split ERC on bakeoff fee-on equity curves; Phase B maps weights → clip/tilt under a **single** mid (`fair_tox`) and re-sims on the same holdout.

- Allocator JSON: [`out/multi_strat_risk_alloc/multi_strat_risk_alloc.json`](out/multi_strat_risk_alloc/multi_strat_risk_alloc.json)
- Budget re-sim: [`out/multi_strat_risk_alloc/budget_resim.json`](out/multi_strat_risk_alloc/budget_resim.json)
- Notebook: [`notebooks/multi_strat_risk_alloc.ipynb`](../notebooks/multi_strat_risk_alloc.ipynb)

**Interpretation:** Phase A is an **upper bound** (independent books). Phase B is the executable single-book check — upper bound ≠ single-book. Research diagnostic only (no paper/LIVE promote).
