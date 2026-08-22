# Binance B1 skew sim (sim only)

**Run:** 2026-08-20 22:00 UTC (`research/run_binance_b1_sim.py`).

**LIVE unchanged** — no systemd / feed / LIVE flag flips.

## What B1 means

From `BINANCE_BASIS_HVN_FEATURES.md`:

- **A0:** Deribit mid fair (α=0), no basis skew
- **A1:** α=0.5 Binance USDM fair blend, skew off (prior CONDITIONAL winner on adj PnL, fills ≈−85%)
- **B1:** α=0.5 + EWMA basis skew `scale ∈ {0.05, 0.1}` (`skew_bps = scale · ewma_basis_bps`; fair × exp(−skew·bp))

Code path: `basis_features.compute_basis_snapshot` / `BasisEwma` (hl=30s).

## Data

- ClickHouse deribit_btc (3 names, last 24h)
- Holdout books=224886 trades=17110 (frac=0.5)
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 412959, 'load_s': 1.1281402111053467, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}

## Freeze

- `QUOTE_MODEL=as`, layers=3, step=1.0, equity=0.05, γ=1.0, κ=5000.0, T=7d

## Holdout results

| arm | α | skew_scale | markout_adj | maker_pnl | fills | inv_TW | max|net| | fuse | mean|skew|bps |
|-----|---|------------|-------------|-----------|-------|--------|----------|------|----------------|
| `A0` | 0.0 | 0.0 | -2.5266 | 2.0333 | 2840 | 0.00456777 | 0.0110208 | 0.0000 | 0.000 |
| `A1` | 0.5 | 0.0 | -1.8314 | -1.4594 | 439 | 0.00890381 | 0.010947 | 0.0000 | 0.000 |
| `B1_0.05` | 0.5 | 0.05 | -0.1466 | 0.1767 | 819 | 0.0105669 | 0.0117216 | 0.0000 | 3.172 |
| `B1_0.1` | 0.5 | 0.1 | -0.2120 | -0.3363 | 486 | 0.0106777 | 0.0115845 | 0.0000 | 6.343 |

**A1 vs A0:** A1 adj -1.8314 > A0 -2.5266

## Gate (B1 vs A1)

- **B1_0.05: PASS** — adj_pnl B1 -0.1466 ≥ A1 -1.8314; fills B1 819 ≥ 0.7×A1 307.3; inv_TW B1 0.0105669 ≤ 1.2×A1 0.0106846; fuse B1=0.0000 A1=0.0000 ok=True
- **B1_0.1: PASS** — adj_pnl B1 -0.2120 ≥ A1 -1.8314; fills B1 486 ≥ 0.7×A1 307.3; inv_TW B1 0.0106777 ≤ 1.2×A1 0.0106846; fuse B1=0.0000 A1=0.0000 ok=True

## Verdict: **PASS**

- Best B1 arm: `B1_0.05`
- Paper unit `deribit-mm-paper-basis`: **stand_up** (scaffold allowed)

## Feed requirements (runner — for tape/distributed agent)

Do **not** invent a second architecture. Align to distributed stack / tape bus when present:

1. **Binance USDM L1 mid** (BTCUSDT) into MM process as kwargs `binance_mid=` (+ optional bid/ask/sz) on `compute_quotes`.
2. Preferred: separate **feed process** writing mid to SHM / bus that runner reads (matches gateway split); fallback research path is CH `binance.book_snapshots`.
3. Engine already has `DERIBIT_MM_BASIS_FEATURES` + `basis_features` — runner must pass feed; do not flip LIVE.
4. TODO for tape agent: document bus topic for Binance mid alongside Deribit prints.

## Artifacts

- `research/binance_b1_holdout.json`
- `research/binance_b1_sim_summary.png`
- this file

Elapsed 41.93s.

