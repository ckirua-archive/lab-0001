# Fair mid (trade-aware green line) — research note

**Run:** 2026-08-20 23:22 UTC (`research/run_fair_mid_equity_sim.py`).

**LIVE / paper soaks unchanged.** No ClickHouse MCP (native `~/.env`).

## Model

$$
f_t = (1-\alpha)\, m^{\mathrm{micro}}_t + \alpha\, m^{\mathrm{BN}}_t + \eta\cdot\widehat{\mu}_t - \gamma\sigma^2 T q_t
$$

| Term | Source | Notes |
|------|--------|-------|
| $m^{micro}$ | Deribit BBO sizes | classic size-weighted microprice |
| $m^{BN}$ | Binance USDM mid (CH / tape bus) | B1-style $\alpha$ blend |
| $\widehat{\mu}$ | Cartea MO-$\alpha$ on **trades** | aggressor prints → latent drift |
| $\eta\widehat{\mu}$ | `eta_bps · μ̂ · mid · BP` | same units as MO reservation skew |
| $-\gamma\sigma^2 T q$ | light inventory in fair | relative-vol AS form; **not** width |

**Width** stays `join_as` / fee-floor (`join_half_spread_bps`); γ does not set base half.

### Why trade-based

- Microprice alone is book-state; prints carry short-horizon adverse-selection / momentum.
- Cartea $\widehat{\mu}$ is defined on MO arrivals — books alone cannot rebuild it.
- Prior equity sim already showed fixed Cartea α as best feature arm; this folds it into fair.

## Experiment design

- Window: `2026-08-11 05:00:18.400000+00:00 → 2026-08-11 09:00:20.200000+00:00` (4.0h), holdout frac=0.5
- Data: ClickHouse deribit_btc (3 names, last 4h); size coverage=1.0
- Binance: {'status': 'ok', 'symbol': 'BTCUSDT', 'n': 68427, 'load_s': 0.14099907875061035, 'source': 'ClickHouse binance.book_snapshots (BTCUSDT mid)'}
- Freeze: `QUOTE_MODEL=join_as`, layers=3, γ=0.1, κ=5000.0, join_buffer=1.0, BN α=0.5, η=0.5 bps/α
- Equity = cash + Σ pos×mid (true MTM, not synthetic smoke)
- Gates vs `mid_raw`: adj≥base, fills≥0.7×, inv_TW≤1.2×, fuse not +2pp worse

## Arms / verdicts

| arm | final equity | max DD | markout-adj | fills | inv_TW | fuse | gate | fair-lead 5s hit |
|-----|--------------|--------|-------------|-------|--------|------|------|------------------|
| `mid_raw` | -0.6324 | 2.0443 | -1.4490 | 477 | 0.00953447 | 0.0000 | **BASELINE** | — |
| `microprice` | -0.6169 | 2.0468 | -1.4354 | 477 | 0.00952331 | 0.0000 | **PASS** | 0.225 |
| `cartea_mu` | -0.4325 | 1.8570 | -1.1814 | 448 | 0.00935181 | 0.0000 | **PASS** | 0.181 |
| `binance_blend` | 1.3963 | 0.3624 | 0.9372 | 266 | 0.00306709 | 0.0000 | **CONDITIONAL** | 0.162 |
| `fair_full` | 1.4173 | 0.3624 | 1.0299 | 235 | 0.00380427 | 0.0000 | **CONDITIONAL** | 0.163 |
| `fair_full_ema` | 1.4793 | 0.3625 | 1.0919 | 243 | 0.00422571 | 0.0000 | **CONDITIONAL** | 0.162 |

### Gate detail

- `microprice`: **PASS** — adj -1.4354 ≥ base -1.4490; fills 477 ≥ 0.7×477; inv_TW 0.00952331 ≤ 1.2×0.00953447; fuse 0.0000 vs 0.0000
- `cartea_mu`: **PASS** — adj -1.1814 ≥ base -1.4490; fills 448 ≥ 0.7×477; inv_TW 0.00935181 ≤ 1.2×0.00953447; fuse 0.0000 vs 0.0000
- `binance_blend`: **CONDITIONAL** — adj 0.9372 ≥ base -1.4490; fills 266 < 0.7×477; inv_TW 0.00306709 ≤ 1.2×0.00953447; fuse 0.0000 vs 0.0000
- `fair_full`: **CONDITIONAL** — adj 1.0299 ≥ base -1.4490; fills 235 < 0.7×477; inv_TW 0.00380427 ≤ 1.2×0.00953447; fuse 0.0000 vs 0.0000
- `fair_full_ema`: **CONDITIONAL** — adj 1.0919 ≥ base -1.4490; fills 243 < 0.7×477; inv_TW 0.00422571 ≤ 1.2×0.00953447; fuse 0.0000 vs 0.0000

**Best markout-adj:** `fair_full_ema`.

## Wire-into join_as next

1. **Paper first — `fair_full_ema` (or `fair_full`)**: best markout-adj on 4h (+8h for `fair_full`); **CONDITIONAL** because fills ≈50% of `mid_raw`. Needs soak / participation check before LIVE.
2. **Safe PASS path — `cartea_mu`**: trade-driven μ̂ alone; clears fill/inv gates on both windows; smaller edge.
3. **LIVE**: keep exchange mid + `join_as` width until paper markout confirms; do not fight LIVE drop-ins.

Module: `strategy/fair_mid.py` (`DERIBIT_MM_FAIR_MID=0` default). API: `FairMidState.update(trades via push_trade, bbo, bn_mid, inv) -> f`.

## Artifacts

- JSON: `research/fair_mid_equity_summary.json`
- Equity PNG: `research/fair_mid_equity_summary.png`
- Quotes/fills PNG: `research/fair_mid_quotes_fills.png`
- Notebook: `notebooks/fair_mid_trade_model.ipynb`
- Tests: `tests/test_fair_mid.py`


## Multi-window (8h holdout)

| arm | markout-adj | equity | fills | gate |
|-----|-------------|--------|-------|------|
| `mid_raw` | -1.3677 | 0.2928 | 934 | **BASELINE** |
| `microprice` | -1.3474 | 0.3201 | 935 | **PASS** |
| `cartea_mu` | -0.9819 | 0.5439 | 870 | **PASS** |
| `binance_blend` | 0.5412 | 1.3584 | 465 | **CONDITIONAL** |
| `fair_full` | 1.1270 | 1.8989 | 444 | **CONDITIONAL** |
| `fair_full_ema` | 1.1202 | 1.9075 | 458 | **CONDITIONAL** |

**8h best adj:** `fair_full` (1.1270).

## Honesty

- Verdicts computed from this holdout only — do not invent PASS.
- If Binance blocked, blend/full arms degrade to local micro/mid (logged).
- Multi-window: primary window above; extend only with fresh CH tape.

