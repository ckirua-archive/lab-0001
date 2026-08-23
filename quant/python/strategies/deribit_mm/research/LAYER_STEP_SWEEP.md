# Layer step sweep + Binance fair mid (sim only)

**Run:** 2026-08-20 20:15 UTC (script `research/run_layer_step_binance_mid.py`; no nbconvert).

**LIVE unchanged** — no systemd / live drop-in / live order changes.

## Data

- ClickHouse deribit_btc (3 names, last 24h)
- Window: `2026-08-10 09:00:18+00:00` → `2026-08-11 09:00:20.200000+00:00` (UTC)
- books=515,271 trades=41,358; holdout frac=0.5
- holdout books=224,886 trades=17,110
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 412959, 'load_s': 2.262180805206299, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}

## Freeze (A + B)

- `QUOTE_MODEL=as`, layers=3, equity=0.05, γ=1.0, κ=5000.0, T=7d
- `FILL_SLACK_MODE=fee_floor` (2.0 bps + pad)

## Experiment A — `AS_LAYER_STEP_BPS` ∈ {1.0, 2.0, 2.5}

| step | markout_adj_pnl | maker_pnl | fills | fills_by_layer | mean 5s mo by layer | L≥1 share | inv_TW | max\|net\| | fuse |
|------|-----------------|-----------|-------|----------------|---------------------|----------|--------|-----------|------|
| 1.0 | -2.5266 | 2.0333 | 2840 | `{0: 2570, 1: 210, 2: 60}` | `{0: 0.001626060989158123, 1: 0.0013167550631940667, 2: 0.0017390547310700928}` | 0.095 | 0.00456777 | 0.0110208 | 0.0000 |
| 2.0 | -2.6546 | 1.4895 | 2627 | `{0: 2533, 1: 71, 2: 23}` | `{0: 0.0016118109144511515, 1: 0.001148392054316288, 2: -0.000878579620525585}` | 0.036 | 0.00474129 | 0.0106376 | 0.0000 |
| 2.5 | -2.7030 | 1.3949 | 2612 | `{0: 2541, 1: 51, 2: 20}` | `{0: 0.001608700583466787, 1: 0.0005624385760115736, 2: -0.0009260456012492264}` | 0.027 | 0.00468898 | 0.0106461 | 0.0000 |

**Gate (prefer 2.0 vs 1.0):** **FAIL** — prefer step **1.0**

- adj_pnl 2.0 -2.6546 < 1.0 -2.5266; L≥1 markout improve=True share_drop=True fills_ok=True → depth_ok=True; inv_TW 2.0 0.00474129 ≤ 1.2× 1.0 0.00456777
- Diagnostic: step 2.5 adj=-2.7030 fills=2612 inv_TW=0.00468898

## Experiment B — Binance USDM mid as fair / reservation mid

Sim-only: reservation uses `blend_fair_mid(deribit, binance, α)` via `deribit_mm.strategy.sim_fair_mid`. Deribit BBO still used for fill matching and quote clamps. Layer step = winner of A (1.0).

| fair mid | α | markout_adj_pnl | maker_pnl | fills | fills_by_layer | inv_TW | max\|net\| | fuse | bn lookups |
|----------|---|-----------------|-----------|-------|----------------|--------|-----------|------|------------|
| deribit_mid | 0.0 | -2.5266 | 2.0333 | 2840 | `{0: 2570, 1: 210, 2: 60}` | 0.00456777 | 0.0110208 | 0.0000 | 0 |
| blend_0.5 | 0.5 | -1.8314 | -1.4594 | 439 | `{0: 284, 1: 105, 2: 50}` | 0.00890381 | 0.010947 | 0.0000 | 159740 |
| binance_mid | 1.0 | -1.9933 | -1.8144 | 364 | `{0: 195, 1: 115, 2: 54}` | 0.00895375 | 0.0109525 | 0.0000 | 159740 |

**Verdict: better** on holdout **markout-adj PnL** (best = `blend_0.5` −1.83 vs Deribit −2.53; pure Binance −1.99 also beats baseline).

Caveats (same holdout): Binance/blend **raw maker PnL turns negative**, fill count drops ~85% (quotes often off Deribit touch when fair mid leads), and **inv_TW ≈2×**. So “better” here means less adverse selection / adj score, not higher clip volume. Fuse stays 0.

## Code

- Helper: `lab/quant/.../deribit_mm/strategy/sim_fair_mid.py`
- Runner: `research/run_layer_step_binance_mid.py`
- Tests: `tests/test_sim_fair_mid.py`

## Explicit non-goals

- LIVE `QUOTE_MODEL` / `MAX_LAYERS` / systemd drop-ins
- Commits unless requested

