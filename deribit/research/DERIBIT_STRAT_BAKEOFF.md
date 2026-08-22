# Deribit strategy bake-off

**Run:** 2026-08-21 13:05 UTC (`research/run_deribit_strat_bakeoff.py`).

**LIVE untouched — research/sim only.** No ClickHouse MCP (native `~/.env`).

## Why `kraken_style_deribit_sim` looked wrong

1. **Deribit BTC books are ~1 tick wide** (~0.07 bps on perp). Fee floor (~2.0–2.5 bps) forces join_as quotes **outside** touch.
2. **Strict post-only slack=0** only fills when a public aggressor **crosses** our resting price. On 1-tick books that almost never happens → **0 fills**. That is honest microstructure, not a strategy that 'worked'.
3. **Prior AS equity sims used fee-floor queue slack** (~tens of ticks) to approximate near-touch participation. Comparing slack=0 Kraken port to those arms without saying so is apples-to-oranges / misleading.
4. **Fat AS γ=1** (`fat_as_l3`) quotes ~15–18 bps half — the LIVE fill drought. It can still print sim fills under queue slack while being uncompetitive LIVE.
5. This bake-off charges **maker fees on equity** and puts all arms on the **same holdout tape** so the ranking is not vibes.

## Data

- ClickHouse deribit_btc (3 names, last 4h, BBO sizes)
- Window: `2026-08-11 05:00:18.400000+00:00 → 2026-08-11 09:00:20.200000+00:00` (4.0h), holdout frac=0.5
- Holdout books=35,477 trades=9,115
- Size coverage=100.0%
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 68427, 'load_s': 0.13890457153320312, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}

## Freeze

- Equity=0.05 BTC, layers=3, step=1.0, κ=5000.0, T=7d
- Maker fee charged on each fill; fee floor = maker+buffer (2.0 bps)
- Fill model: `aggressor_hits_quote` — `fee_floor` slack (2.0 bps+pad) unless arm sets slack=off
- join_as buffer=1.0 bps; γ_join=0.1; γ_fat=1.0

## Verdict table (holdout)

| arm | verdict | final equity | markout-adj | fills | fees | maxDD | inv_TW | notes |
|-----|---------|-------------:|------------:|------:|-----:|------:|-------:|-------|
| `fat_as_l3` | **FAIL** | -1.2909 | -2.0748 | 452 | 0.6780 | 2.1620 | 0.00829376 | LIVE drought class: AS γ=1 half ~15–18 bps vs ~0.07 bps book — not a competitive maker on Deribit 1-tick books |
| `mid_pm_half` | **FAIL** | -2.6026 | -2.9132 | 194 | 0.2910 | 4.1580 | 0.0166036 | worse markout-adj than AS L3 baseline |
| `kraken_strict_slack0` | **FAIL** | -0.0057 | -0.0077 | 1 | 0.0015 | 0.0165 | 0.000106086 | strict slack=0 → 1 fills on 1-tick books (fee floor sits outside touch; honest empty tape, not a strategy win) |
| `kraken_participate` | **FAIL** | -1.3494 | -2.1660 | 477 | 0.7170 | 2.2909 | 0.00953447 | adj -2.1660 ≤ base -2.0748 or inv/fuse gate fail |
| `join_as_qslack` | **FAIL** | -1.3494 | -2.1660 | 477 | 0.7170 | 2.2909 | 0.00953447 | adj -2.1660 ≤ base -2.0748 or inv/fuse gate fail |
| `baseline_as_l3` | **REFERENCE** | -1.2909 | -2.0748 | 452 | 0.6780 | 2.1620 | 0.00829376 | AS L3 γ=1 research freeze (fees ON) |
| `cartea_fixed` | **PASS** | -0.1251 | -0.7362 | 355 | 0.5325 | 0.8410 | 0.00261832 | prior winner confirmed: adj -0.7362 > base -2.0748 |
| `basis_b1_0.05` | **CONDITIONAL** | -1.5504 | -1.7738 | 123 | 0.1860 | 2.5777 | 0.0104269 | adj better, fills soft |
| `inventory_withdraw` | **PASS** | -0.5276 | -1.2498 | 417 | 0.6255 | 1.1675 | 0.00425125 | max|net| down + adj ≥ baseline + fuse ok |
| `bait_defense_join` | **FAIL** | -1.3426 | -2.1677 | 477 | 0.7170 | 2.2861 | 0.0095307 | adj -2.1677 ≤ base -2.0748 or inv/fuse gate fail |

### Exact params (arm 1 — yesterday-style)

- **`fat_as_l3`**: `QUOTE_MODEL=as`, γ=1.0, κ=5000.0, T=604800s, layers=3, step=1.0, equity=0.05, fee_floor slack ON. This is the LIVE drought math (half ≈ γσ²T/2 ≫ book).
- **`mid_pm_half`**: L1 at mid±`min_half_spread_bps` (2.0 bps), never cut inside BBO.

## Recommended next LIVE candidate

- **Candidate:** `cartea_fixed`
- **Next step:** **paper soak** (not LIVE yet) — dual with **`deribit-mm-paper-xs-delta`** (Cartea + XS Δ hedge + inv_withdraw + join_as; see `XS_DELTA_HEDGE.md`)
- **Rationale:** Best evidence arm `cartea_fixed` (adj=-0.7362, fills=355). Still paper-soak before any LIVE attempt. XS sim is **CONDITIONAL** vs cartea-only (inventory better, adj behind on same window).

### Gates remaining

- Multi-day paper soak markout vs shadow join_as / baseline
- Confirm fee-ON equity matches paper unit accounting
- 1-tick book participation: do not promote slack=0 Kraken port as LIVE winner
- Sibling LIVE stop confirmed; no LIVE flip until soak gate clears

### Do not promote

- kraken_strict_slack0 (0 fills / misleading if treated as success)
- fat_as_l3 (LIVE fill drought class)

## Multi-window check (8.0h holdout subset)

| arm | markout-adj | equity | fills | verdict |
|-----|------------:|-------:|------:|---------|
| `kraken_participate` | -2.7777 | -1.1172 | 934 | **FAIL** |
| `join_as_qslack` | -2.7777 | -1.1172 | 934 | **FAIL** |
| `baseline_as_l3` | -2.4943 | -0.9290 | 869 | **REFERENCE** |
| `cartea_fixed` | -1.4279 | -0.1075 | 743 | **PASS** |
| `basis_b1_0.05` | -1.7288 | -1.4150 | 169 | **CONDITIONAL** |
| `inventory_withdraw` | -1.8155 | -0.3370 | 830 | **PASS** |

## Artifacts

- JSON: `research/deribit_strat_bakeoff_summary.json`
- Equity PNG: `research/deribit_strat_bakeoff_equity.png`
- Quotes/fills PNG: `research/deribit_strat_bakeoff_quotes_fills.png`
- Notebook: `notebooks/deribit_strat_bakeoff.ipynb`

## Honesty

- Verdicts from this holdout (+ optional multi-window); do not invent PASS.
- Queue slack is a **research participation proxy**, not LIVE routing.
- Prior sims without fee drag will not match fee-ON equity here.

