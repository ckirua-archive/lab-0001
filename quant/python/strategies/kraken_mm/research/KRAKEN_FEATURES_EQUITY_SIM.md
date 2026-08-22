# Kraken MM features — equity / markout sim

**Run:** 2026-08-20 22:55 UTC (script `research/run_features_equity_sim.py`).

**LIVE unchanged** — no systemd / drop-in / order changes. No ClickHouse MCP.

## Data

- Public Kraken Futures REST history + ticker poll; dense BBO synth from last-trade mid +/-0.5 tick when polls sparse. CH kraken_eu unused for PF (no PF_ / stale).
- Window: `2026-08-20T19:34:15.457000+00:00` → `2026-08-20T22:55:44.408000+00:00` (201.5m public tape)
- Holdout frac=0.5; holdout books=22330 trades=496
- Binance: {'status': 'blocked', 'blocker': 'empty binance window', 'load_s': 0.008728981018066406}
- Live book snapshot (poll): {'FF_XBTUSD_260925': {'mean_bps': 1.872568257608655, 'p50_bps': 0.8212990212853329, 'n': 71}, 'PF_XBTUSD': {'mean_bps': 0.1528599891530159, 'p50_bps': 0.13739188975674765, 'n': 71}}

## Freeze (match tiny-live drop-in)

- fee-floor half-spread, layers=1, equity=$100.0, clip=0.0001, hard=0.0004, quote_bps=10.0, maker+buffer=2.0+1.0, max_book=25.0bps
- Symbols: PF_XBTUSD + FF_XBTUSD_260925 (Dec26 excluded — live `book_too_wide`)

## Arms (holdout)

| arm | final equity | max DD | markout-adj | fills | mean q-spread bps | inv_TW | max\|net\| | notes |
|-----|--------------|--------|-------------|-------|-------------------|--------|-----------|-------|
| `baseline` | -0.0065 | 0.0138 | 0.0129 | 3 | 20.07 | 5.61527e-06 | 0.0001 | qspr~20.1bps |
| `tighter_fee_floor` | -0.0363 | 0.0518 | 0.0149 | 12 | 6.33 | 4.23198e-05 | 0.0002 | qspr~6.3bps |
| `tighter_quote_5` | -0.0369 | 0.0369 | 0.0008 | 6 | 10.13 | 6.91709e-05 | 0.0002 | qspr~10.1bps |
| `cartea_alpha` | -0.0065 | 0.0138 | 0.0129 | 3 | 20.10 | 5.61527e-06 | 0.0001 | mo_s=1580/p=0, qspr~20.1bps |
| `toxicity` | -0.0065 | 0.0138 | 0.0129 | 3 | 20.10 | 5.61527e-06 | 0.0001 | tox_w=254/p=171, qspr~20.1bps |
| `rv_widen` | -0.0065 | 0.0138 | 0.0129 | 3 | 21.39 | 5.61527e-06 | 0.0001 | rv=982, qspr~21.4bps |
| `basis_binance_0.5` | -0.0065 | 0.0138 | 0.0129 | 3 | 20.07 | 5.61527e-06 | 0.0001 | bn=0, qspr~20.1bps |
| `discrete_soft_0.4` | -0.0077 | 0.0150 | 0.0129 | 3 | 20.07 | 5.61527e-06 | 0.0001 | qspr~20.1bps |

**Best markout-adj on this window:** `tighter_fee_floor` (0.0149).

## Verdict

**Yes — current quoting looks too wide on this PF tape:** `tighter_fee_floor` (quote_bps=3.0) beats baseline on markout-adj (0.0149 vs 0.0129) with fills **12 vs 3**. Live half-spread floor is **10.0 bps** vs live PF book **~0.14 bps** (~70× outside touch). Mean resting quote spread: baseline **20.1 bps** vs fee-floor **6.3 bps**.

**Cartea is neutral here** (identical adj/fills to baseline). At 10 bps half-spread, MO skew/pause does not change participation — quotes are already too far from the tape for α to matter. Tox / RV / discrete-soft likewise leave fills unchanged.

**Basis arm blocked:** Binance CH `book_snapshots` also stale (~Aug 13); no overlapping mid for today’s public tape (`bn=0`).

### Blocked / caveats

- `kraken_eu` CH has **no PF_** books/trades and futures snapshots look stale (~Aug 13) / often qty=0; primary tape is **public REST** + optional poll dump.
- Binance CH mid feed also stale through ~Aug 13 — basis blend not evaluable on this window.
- Cartea/toxicity/RV are **sim-only overlays** imported from `deribit_mm` (not wired into live `kraken_mm` runner).
- Discrete hedge bands already exist in the Kraken engine; this arm only tightens `soft_frac` (0.4 vs 0.6).
- Short public-history window + micro clip → small absolute PnL; ranking is directional, not a size-up mandate.

## Artifacts

- JSON: `kraken_features_equity_summary.json`
- PNG: `kraken_features_equity_summary.png`
- Notebook: `../notebooks/kraken_features_equity.ipynb`

