# Cross-sectional delta-neutral carry book (research)

Research-only unified simulator: PF↔FF basis sleeves (XBT Sep+Dec, ETH Sep), cross-sectional `kalman_sleeve_ou` skew, convergence-hold gates.

**No LIVE:** `PAIR_RESIDUAL` stays off; no deploy/OE changes.

## Latest verdicts (25h tape, pages=4500)

| Track | Verdict | Notes |
|-------|---------|-------|
| **Data gate** | **PASS** | 25.01h aligned overlap; real FF 99.6%; synthetic 0.37% |
| **hold_carry (primary)** | **CONDITIONAL** | Holdout net −$0.86; basis +$0.03, execution −$0.88, funding ~$0 |
| **MM overlay (secondary)** | **PASS** | `carry_book` beats baseline on score (−$166 vs −$307 fee PnL holdout) |

**72h overlap:** not available from Kraken public history API (~24h rolling window). Extended via merged p800 + p4000 → `tick_cache/*_p4500.jsonl`.

## Regenerate

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. python -m kraken_mm.research.check_carry_book_coverage --pages 4500
PYTHONPATH=. python -m kraken_mm.research.run_carry_book_hold_bakeoff --pages 4500
PYTHONPATH=. python -m kraken_mm.research.run_carry_book_bakeoff --pages 4500
pytest kraken_mm/tests/test_carry_book.py -q
```

## Artifacts

- `research/out/cross_sectional_carry_book/DATA_CONTRACT.md`
- `research/out/cross_sectional_carry_book/hold_carry_bakeoff.md` — economic waterfall
- `research/out/cross_sectional_carry_book/pnl_waterfall.png`
- `research/out/cross_sectional_carry_book/carry_book_bakeoff.md` — MM overlay
- `notebooks/kraken_cross_sectional_carry_book.ipynb`

## Interpretation

- **hold_carry** on 25h: not profitable on holdout; `random_entry_control` (+$0.02) competitive with signal — basis carry alone does not clear execution on this window.
- **MM overlay** with fixed per-underlying delta bands: materially better than baseline MM churn, but still negative fee PnL — secondary track only.
- For longer windows: need journal/CH archival PF mids, not more public-history pages.
