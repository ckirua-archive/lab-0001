# MM Papers steals — equity time-series sim

**Run:** 2026-08-20 23:05 UTC (script `research/run_mm_papers_steals_sim.py`).

**LIVE unchanged** — no systemd / live drop-in / overnight paper soak changes. No ClickHouse MCP (native `~/.env` client).

## Data

- ClickHouse deribit_btc (3 names, last 4h, BBO sizes)
- Full window: `2026-08-11 05:00:18.400000+00:00` → `2026-08-11 09:00:20.200000+00:00` (4.0h)
- Holdout frac=0.5; holdout books=35,477 trades=9,115
- BBO size coverage: 100.0% (71089/71089 books)

## Freeze

- `QUOTE_MODEL=as`, layers=3, step=1.0, equity=0.05, γ=1.0, κ=5000.0, T=7d, fee_floor slack
- Volume-clock window_vol=0.5 BTC; OFI pause |contrib|>=0.12
- **Equity balance curve** = cash + Σ pos × mid (mark-to-mid), sampled every 2000 ms — same definition as `as_strategy_features_equity`.

## Path honesty (not synthetic)

- **Engine:** `MarketMakerEngine` + AS `inventory`/`ladder` quote layers + `sim_fills.aggressor_hits_quote` (fee-floor slack) on ClickHouse books/trades.
- **Not toy smoke:** fills, inventory, fuse, and equity balance are path integrals on the holdout tape (same family as discrete_hedge / AS features).
- **Arms that need BBO sizes** (ρ, OFI): run only when size coverage ≥50%; otherwise marked **CONDITIONAL** with blocker (no fake sizes).
- Notebook §8 module unit-checks are **import smoke only** — they are not the strategy PnL path and do not replace this sim.

## Arms (holdout)

| arm | final equity | max DD | markout-adj | fills | inv_TW | max\|net\| | fuse | verdict | notes |
|-----|--------------|--------|-------------|-------|--------|-----------|------|---------|-------|
| `baseline` | -0.4442 | 1.9024 | -1.3711 | 616 | 0.00707277 | 0.0106529 | 0.0000 | **REFERENCE** | — |
| `cartea_fixed` | 0.8370 | 0.4813 | 0.1420 | 519 | 0.00238347 | 0.00902178 | 0.0000 | **REFERENCE** | mo_s=18774/p=0 |
| `tox` | -0.2147 | 1.2402 | -0.8453 | 419 | 0.00638637 | 0.0106444 | 0.0000 | **FAIL** | tox_w=3695/p=977 |
| `rho_side_filter` | -0.9874 | 1.3246 | -1.3727 | 218 | 0.00733848 | 0.0106509 | 0.0000 | **FAIL** | rho_p=15893 |
| `volume_clock_cartea` | -0.4029 | 1.8623 | -1.3259 | 687 | 0.0066965 | 0.0108232 | 0.0000 | **FAIL** | mo_s=9621/p=0, vc=218 |
| `volume_clock_tox` | -0.7250 | 1.3593 | -1.2859 | 342 | 0.0054445 | 0.0106539 | 0.0000 | **FAIL** | tox_w=9888/p=3393, vc=25206 |
| `inventory_withdraw` | 0.0966 | 1.0939 | -0.6744 | 461 | 0.00412079 | 0.00580307 | 0.0000 | **PASS** | inv_w=5787 |
| `tox_ofi` | -0.1214 | 0.3758 | -0.2507 | 69 | 0.0020197 | 0.00280679 | 0.0000 | **FAIL** | tox_w=3695/p=977, ofi_p=17889 |

## Skipped / deferred (4–5)

- **Fodra E[S(T)] drift reservation**: Near-dup of B1@0.50 PASS (Binance mid blend + inventory skew already covers reservation drift economics). Document-only — no new LIVE flag.
- **Risk-Alerts resilience pause**: High risk of rebranding RV_WIDEN FAIL (both-side pause / widen on range spike). Default SKIP unless clearly orthogonal to RV proxy.

## Promote candidates (paper unit tomorrow)

- `inventory_withdraw` — cleared holdout gate vs baseline / chrono twin.

## Artifacts

- JSON: `research/mm_papers_steals_summary.json`
- PNG: `research/mm_papers_steals_summary.png`
- Notebook: `notebooks/mm_papers_steals_equity.ipynb`

## Code hooks (default OFF)

| steal | module | env master |
|-------|--------|------------|
| ρ side-filter | `strategy/book_imbalance.py` | `DERIBIT_MM_RHO_FILTER` |
| volume clock | `strategy/volume_clock.py` | `DERIBIT_MM_VOLUME_CLOCK` |
| inventory withdraw | `strategy/inventory_withdraw.py` | `DERIBIT_MM_INVENTORY_WITHDRAW` |
| OFI features | `strategy/ofi_features.py` | `DERIBIT_MM_OFI` |

Not wired into LIVE runner / overnight paper units.

