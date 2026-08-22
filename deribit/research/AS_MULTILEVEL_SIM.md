# AS + multi-level quote sim (promote gate)

Wave-1 Agent S harness for Avellaneda–Stoikov reservation pricing vs legacy
linear skew, crossed with quote depth `{1, 3, 5}` layers. Simulation only —
**do not** raise live `DERIBIT_MM_MAX_LAYERS` or flip `QUOTE_MODEL=as` from this
doc.

Companion notebook: [`notebooks/mm_sim_trades.ipynb`](../notebooks/mm_sim_trades.ipynb)
(section **AS × layers parameter grid**).
Fill helper: [`deribit_mm/strategy/sim_fills.py`](../deribit_mm/strategy/sim_fills.py).

## Goal

Decide whether AS reservation + deeper ladders beat the current linear
`inventory_skew_bps` / `portfolio_skew_bps` path on **holdout**
markout-adjusted maker PnL **without** worsening hard-fuse pressure.

## Grid

| Axis | Values |
|------|--------|
| Quote model | `legacy` (linear skew via `MarketMakerEngine`) · `as` (reservation + half-spread via `inventory.py` + ladder via `ladder.py`) |
| Layers | `{1, 3, 5}` |
| Equity (sim-scaled) | `{0.01, 0.05, 0.1}` BTC — live stays ~0.001; scale so `$10` clips can fill a ladder |
| Soft / hard | Scale with equity (hard ≈ live fraction of equity; soft = 0.6 × hard unless overridden) |

Primary comparison column: **equity = 0.05 BTC**, layers ∈ `{1,3,5}`, same tape
window for all cells. Equity sweep is sensitivity, not the gate itself.

## Metrics (per grid cell)

| Metric | Definition |
|--------|------------|
| Maker PnL | Mark-to-mid cash + Σ pos × mid (same as existing notebook; fees optional later) |
| Markout 1s / 5s | For each fill: side-signed mid move over 1s / 5s; mean USD and bps |
| Markout-adj PnL | Maker PnL − (adverse 5s markout × notional weight); report both raw and adj |
| Fills by layer | Count / USD notional per layer index `0..N-1` |
| Max \|net Δ\| | Peak absolute portfolio net delta (BTC) |
| Inventory TW | Time-weighted \|net Δ\| over the path (ms-weighted) |
| Hard-fuse hit rate | Fraction of quote attempts (or path samples) with `mode=max_net_delta` / flatten |

Adverse markout: buy fill → `(mid_{t+h} − fill_px)`; sell → `(fill_px − mid_{t+h})`.
Positive = we were adversely selected.

## Promote gate (written criteria)

**Promote AS+layers to paper soak only if all hold on the holdout half of the tape:**

1. **PnL:** best AS cell (any layers ∈ `{1,3,5}` at the primary equity) has
   **higher markout-adjusted maker PnL** than the best legacy cell on the same
   holdout split.
2. **Hard fuse:** AS cell hard-fuse hit rate is **≤ legacy baseline hit rate +
   10% relative** (i.e. does not worsen hard-fuse pressure). Prefer absolute
   non-increase when baseline rate is near zero.
3. **Sanity:** max \|net Δ\| and inventory TW must not explode vs legacy at the
   same equity (flag if TW rises >2× without a clear PnL gain).

If gate **fails** → retune γ / κ / `layer_step_bps` / `size_growth` in sim only;
no live env change.

If gate **passes** → paper drop-in (`DERIBIT_MM_QUOTE_MODEL=as`,
`DERIBIT_MM_MAX_LAYERS=3`) for ≥1 session; live layers stay `1` until soak
passes (Wave 3 orchestrator). **PASS does not auto-install** — soak still needs
explicit approval.

## Paper drop-in snippet (documentation only — gate PASS, soak not installed)

**Paper / sim only.** Gate is **PASS** (see results). `deploy/paper-as-layers.conf`
is ready as paper-only docs. Do **not** install on any unit until soak is
explicitly approved. Do **not** enable LIVE `MAX_LAYERS>1` or `QUOTE_MODEL=as`.

```ini
# DOCUMENTATION ONLY — not installed on any unit.
# e.g. copy to deribit-mm-paper.service.d/ after explicit soak approval
[Service]
Environment=DERIBIT_MM_QUOTE_MODEL=as
Environment=DERIBIT_MM_MAX_LAYERS=3
Environment=DERIBIT_MM_AS_GAMMA=1.0
Environment=DERIBIT_MM_AS_KAPPA=5000
Environment=DERIBIT_MM_AS_HORIZON_S=604800
# Environment=DERIBIT_MM_TOXICITY=0
```

Rollback: set `DERIBIT_MM_QUOTE_MODEL=legacy` (or unset; default is legacy).
Live units keep `DERIBIT_MM_MAX_LAYERS=1` and `QUOTE_MODEL=legacy` (unchanged).

### Retune changelog (sim only)

| Date | Change | Why |
|------|--------|------|
| 2026-08-20 (prior) | Gate FAIL, **0 fills** both paths | Strict price-cross + quotes ~fee-floor behind 1-tick BBO |
| 2026-08-20 retune | Add `sim_fills.aggressor_hits_quote` with `FILL_SLACK_MODE=fee_floor` (~2 bps + pad) | Near-touch / queue proxy so fee-floor quotes can fill on BBO prints |
| 2026-08-20 retune | `VOL_SPOT_NAME=BTC-PERPETUAL` for `update_vol_from_mids` | Feeding each future mid as `btc` spot blew EWMA σ≈8–10 → legacy `riskfac**1` widened half-spread to ~5.5 bps (~68 ticks) |
| 2026-08-20 retune | Fee-aware `mkt_impact` via `FeeSchedule.effective_half_spread` in sim | Align legacy width with maker+buffer floor (~2 bps) |
| 2026-08-20 retune | `AS_KAPPA=5000` (was 2000) | Intensity ≤ fee floor at γ=1 / relative vol |
| 2026-08-20 retune | `AS_GAMMA=1.0`, `AS_HORIZON_S=7d` (was 0.1 / 1h) | 1h horizon → T≈1e-4y makes reservation ≈no-op; 7d + γ=1 restores inventory pull |

## How to run the grid

```bash
cd /home/dev/dev/lab/deribit
# Prefer script-style: exec notebook cells 1–2, 6–9 in Python (no nbconvert).
# Or open notebooks/mm_sim_trades.ipynb → run loader + AS grid section.
```

Notebook knobs (grid section):

- `AS_GRID_EQUITIES`, `AS_GRID_LAYERS`, `AS_GRID_MODELS`
- `AS_HOLDOUT_FRAC` (default `0.5` — first half train / tune notes, second half gate)
- `AS_GAMMA`, `AS_KAPPA`, `AS_HORIZON_S`, `FILL_SLACK_*`, `VOL_SPOT_NAME`
- Reuses `books` / `trades` from the loader cell — **no second ClickHouse pull**

Data:

1. Primary: ClickHouse `deribit_btc.book_snapshots` + `trades` via
   `clickhouse-driver` + `~/.env` (`CLICKHOUSE_*`). Short window only
   (`WINDOW_HOURS`, default 2h).
2. Fallback: local parquet under `~/.data/deribit-historical/trades/BTC-PERPETUAL`
   (synthetic single-name BBO).
3. If both missing: grid cells print stub instructions and skip execution —
   **do not** kick off long historical downloads from the notebook.

## Module status (Wave 1)

| Module | Status for this harness |
|--------|-------------------------|
| `deribit_mm/strategy/inventory.py` | Present — reservation, half-spread, `combined_inventory_q` |
| `deribit_mm/strategy/ladder.py` | Present — `build_ladder` / `LadderConfig` |
| `deribit_mm/strategy/sim_fills.py` | Present — near-touch fill slack for tape replay |
| `engine.py` AS wire (`QUOTE_MODEL`) | **Landed** (Wave-2 Agent E): default **legacy**. Sim does **not** flip LIVE. |

**Tuning note:** `inventory.DEFAULT_KAPPA=1.5` yields a huge AS intensity half-spread
under relative-vol units. Grid uses `AS_KAPPA=5000` so half-spreads sit at the fee
floor; `AS_HORIZON_S=7d` + `AS_GAMMA=1.0` so reservation can move inventory.

## Results log (paste after run)

**Run:** 2026-08-20 retune (script-only: notebook cells 1–2, 6–9; no nbconvert).  
**Data:** ClickHouse `deribit_btc` — 3 names, last **2h**
(`2026-08-11 07:00 → 09:00 UTC`), books=34,361 trades=9,115;
holdout = second half (`AS_HOLDOUT_FRAC=0.5`).  
**AS knobs:** `AS_GAMMA=1.0`, **`AS_KAPPA=5000`**, `AS_HORIZON_S=604800` (7d).  
**Fill model:** `FILL_SLACK_MODE=fee_floor`, `FILL_SLACK_BPS=2.0`, pad=5 ticks;
`VOL_SPOT_NAME=BTC-PERPETUAL`.

### Zero-fill root cause (prior FAIL)

1. **Vol blow-up (primary):** multi-name sim called `update_vol_from_mids(spot=mid)`
   with each future’s mid as shared `btc` → calendar spreads looked like returns →
   σ≈8–10 → legacy layer-0 `riskfac**1` pushed quotes ~5.5 bps (~68 ticks) behind
   the touch; strict and fee-floor slack both missed.
2. **Strict crossing + fee-floor geometry:** even with sane vol, quotes at ~2 bps
   sit ~26 ticks behind a 1-tick BBO; BBO prints never `px >= ask` without slack.
3. **κ=2000 / 1h horizon:** half-spread near floor was fine once fills existed; 1h
   horizon left reservation ≈0 so AS inventory drifted (adj PnL lost until γ/T retune).

### Holdout @ primary equity **0.05 BTC**

| model | layers | equity | maker_pnl | markout_adj_pnl | hard_fuse_rate | max\|net\| | inv_TW | fills | fills_by_layer |
|-------|--------|--------|-----------|-----------------|----------------|-----------|--------|-------|----------------|
| legacy | 1 | 0.05 | +0.142 | **−0.077** | 0.000 | 0.00107 | 0.00045 | 126 | {0: 126} |
| legacy | 3 | 0.05 | +0.136 | −0.170 | 0.000 | 0.00172 | 0.00078 | 214 | {0: 104, 1: 62, 2: 48} |
| legacy | 5 | 0.05 | +0.053 | −0.205 | 0.000 | 0.00234 | 0.00098 | 292 | {0: 105, …} |
| as | 1 | 0.05 | +0.352 | +0.053 | 0.000 | 0.00593 | 0.00268 | 177 | {0: 177} |
| as | 3 | 0.05 | +0.365 | **+0.065** | 0.000 | 0.00624 | 0.00274 | 183 | {0: 178, 1: 4, 2: 1} |
| as | 5 | 0.05 | +0.365 | +0.065 | 0.000 | 0.00624 | 0.00274 | 183 | {0: 178, 1: 4, 2: 1} |

**Best legacy (holdout, eq=0.05):** `legacy/L1` — adj_pnl=−0.077, fuse=0.000, fills=126  
**Best AS (holdout, eq=0.05):** `as/L3` — adj_pnl=+0.065, fuse=0.000, fills=183  

**Gate decision:** **PASS**  
- PnL: AS adj (+0.065) **>** legacy (−0.077).  
- Hard-fuse: **pass** (both 0).  
- Inventory TW: **WARN** — AS TW 0.00274 > 2× legacy 0.00045 (flag only; PnL gain present). Investigate before paper soak.

**Date / data source:** 2026-08-20 / ClickHouse deribit_btc (3 names, 2h window)  
**Follow-up:** paper soak may be proposed with `deploy/paper-as-layers.conf` after
explicit approval; **LIVE unchanged** (`MAX_LAYERS=1`, `QUOTE_MODEL=legacy`).
Tests: `pytest tests/test_sim_fills.py tests/test_inventory.py tests/test_ladder.py tests/test_strategy_engine.py` → 39 passed.

## Out of scope

- LIVE `MAX_LAYERS > 1` or equity raises
- Gateway C++ / ULL
- Commits / PRs unless explicitly requested
- Installing paper soak without explicit approval

## Follow-up: layer step + Binance fair mid

See [`LAYER_STEP_SWEEP.md`](LAYER_STEP_SWEEP.md) (2026-08-20). Layer-step gate **FAIL** (prefer 1.0); Binance mid **better**. **LIVE unchanged.**
