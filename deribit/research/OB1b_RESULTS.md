# OB1b — join-touch L0 + cum-size notch L1/L2 (sim only)

**Run:** 2026-08-20 20:59 UTC (script `research/run_ob1b_placement.py`; no nbconvert).

**LIVE unchanged** — no systemd / live drop-in / live order changes.

## Data

- ClickHouse deribit_btc (3 names, last 24h, depth)
- Window: `2026-08-10 09:00:18+00:00` → `2026-08-11 09:00:20.200000+00:00` (UTC)
- books=515,271 trades=41,358; L2+ books=515,271; holdout frac=0.5
- holdout books=224,886 trades=17,110
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 412959, 'load_s': 1.210062026977539, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}

## Freeze

- `QUOTE_MODEL=as`, layers=3, equity=0.05, γ=1.0, κ=5000.0, T=7d, size_growth=1.5
- Geometric step=1.0 bps (G1/G1b); OB notches `[1.0, 3.0]×` clip; L0=`join`
- `FILL_SLACK_MODE=fee_floor`; AS fair mid + fee-floor clamp vs `r`

## Results (holdout)

| arm | placement | α | markout_adj_pnl | maker_pnl | fills | fills_by_layer | L≥1 share | sep≥1tick | med L1−L0 ticks | inv_TW | max\|net\| | fuse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | geom | 0.0 | -2.5266 | 2.0333 | 2840 | `{0: 2570, 1: 210, 2: 60}` | 0.095 | 0.9824 | 13.0 | 0.00456777 | 0.0110208 | 0.0000 |
| G1b | geom | 0.5 | -1.8314 | -1.4594 | 439 | `{0: 284, 1: 105, 2: 50}` | 0.353 | 0.8323 | 13.0 | 0.00890381 | 0.010947 | 0.0000 |
| OB1b | ob | 0.5 | -1.8492 | -1.2649 | 457 | `{0: 204, 1: 133, 2: 120}` | 0.554 | 1.0000 | 1.0 | 0.00864965 | 0.0106333 | 0.0000 |

**Primary gate (adj PnL vs G1∩G1b AND L1−L0 ≥1 tick on ≥95% quotes):** **FAIL**

- adj_pnl OB1b -1.8492 ≥ G1 -2.5266 and < G1b -1.8314; sep_ok_frac=1.0000 ≥ 0.95 (median L1−L0 ticks=1.0); depth share_ok=True markout_better=False → depth_ok=True; inv_ok=False fuse_ok=True
- Full doc criteria (depth/inv/fuse): **FAIL**

## Code

- Helper: `lab/quant/.../deribit_mm/strategy/ladder.py` (`place_ob_ladder`, `depth_notch_price`)
- Runner: `research/run_ob1b_placement.py`
- Harness reuse: `research/run_layer_step_binance_mid.py` + `sim_fair_mid`
- Artifacts: `research/OB1b_RESULTS.md`, `research/ob1b_holdout.json`

## Explicit non-goals

- LIVE `QUOTE_MODEL` / systemd / `MAX_LAYERS`
- HVN / Cartea / toxicity / RV siblings
- Commits unless requested
