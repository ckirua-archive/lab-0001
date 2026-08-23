# AS strategy features — equity time-series sim

**Run:** 2026-08-20 21:30 UTC (script `research/run_as_features_equity_sim.py`).

**LIVE unchanged** — no systemd / live drop-in / live order changes. No ClickHouse MCP (native `~/.env` client).

## Data

- ClickHouse deribit_btc (3 names, last 4h)
- Full window: `2026-08-11 05:00:18.400000+00:00` → `2026-08-11 09:00:20.200000+00:00` (4.0h)
- Holdout frac=0.5; holdout books=35,477 trades=9,115
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 68427, 'load_s': 0.17797207832336426, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}

## Freeze

- `QUOTE_MODEL=as`, layers=3, step=1.0, equity=0.05, γ=1.0, κ=5000.0, T=7d, fee_floor slack
- Equity curve = mark-to-mid cash + Σ pos × mid, sampled every 2000 ms (true time series, not endpoint bars).

## Arms (holdout)

| arm | final equity | max DD | markout-adj | fills | inv_TW | max\|net\| | fuse | notes |
|-----|--------------|--------|-------------|-------|--------|-----------|------|-------|
| `baseline` | -0.4442 | 1.9024 | -1.3711 | 616 | 0.00707277 | 0.0106529 | 0.0000 | — |
| `binance_blend_0.5` | 0.1373 | 0.6707 | 0.1109 | 232 | 0.00161463 | 0.00585309 | 0.0000 | α=0.5 |
| `toxicity` | -0.2147 | 1.2402 | -0.8453 | 419 | 0.00638637 | 0.0106444 | 0.0000 | tox_w=3695/p=977 |
| `rv_widen` | -0.8786 | 1.7221 | -1.5209 | 407 | 0.00769383 | 0.0106545 | 0.0000 | rv=11694 |
| `cartea_alpha` | 0.8370 | 0.4813 | 0.1420 | 519 | 0.00238347 | 0.00902178 | 0.0000 | mo_s=18774/p=0 |
| `combo_tox_rv` | -0.5950 | 1.2790 | -1.0538 | 282 | 0.00729047 | 0.0106434 | 0.0000 | tox_w=3695/p=977, rv=11694 |

**Best markout-adj on this window:** `cartea_alpha` (0.1420).

## Artifacts

- JSON (curves + table): `research/as_strategy_features_equity.json`
- Summary PNG: `research/as_strategy_features_equity_summary.png`
- Notebook (load + plot): `notebooks/as_strategy_features_equity.ipynb`

## Equity curves are real time series

Yes — each arm stores a downsampled `equity_curve` of `(ts_ms, equity_usd, n_fills, net_delta, …)` over the holdout clock. Prior notebooks mostly showed endpoint bars / feature paths; this run adds the missing cumulative equity path.

