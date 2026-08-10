# Live futures config — `live_like` backtest

**Scope:** offline sim of the **currently live** futures book/knobs. Live services untouched.

**Generated:** unix 1786322475 (342.0s)

## Live config (exact)

| knob | value | source |
|------|-------|--------|
| pairs | PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD | `DEFAULT_LIVE_PF` (no `--pairs` override) |
| mode | both | systemd `--mode both` |
| equity | $100 | `--equity 100` / `STINK_FUTURES_EQUITY_USD` |
| max_notional | $40 | `futures_live_params` (~0.4x equity, cap $40) |
| max_daily_loss | $15 | `STINK_FUTURES_MAX_DAILY_LOSS_USD` |
| max_positions | 1 | `futures_live_params` |
| max_loss_usd (per trade) | $1 | `futures_live_params` |
| strategy | vol5_lb48_lvn | `futures_live_params` → `vol5_lb48_lvn_params` |
| LVN depth band | [0.01, 0.03] | shared (not research per-symbol) |
| exit trail | +8/−4 bps else 15m | live startup log |
| fill profile (primary) | `live_like` | arm_delay=1, post_only_reject, taker_cross_fill |
| fees (sim) | maker 2 / taker 5 bps + funding @1x | `default_cost_model` |

Confirmed running now (journal): 10 PF_ names, equity=100, max_notional=40, max_pos=1, mode=both, exit_trail=+8/−4, poll_active=3s.

## Windows

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Full Q1 (spot-flow zip):** 2026-01-01 → 2026-04-01
- **Full available (probed):** 2026-01-01T00:00:00+00:00 → 2026-07-31T23:59:00+00:00 (10 symbols)

## Results

| split/profile | fills | win% | net_usd | avg_bps | sharpe | maxDD | fees |
|---------------|------:|-----:|--------:|--------:|-------:|------:|-----:|
| train/live_like | 999 | 64.5 | -5.64 | -1.2 | -0.63 | -6.63 | 37.59 |
| train/optimistic | 1154 | 89.1 | 79.54 | 19.3 | 17.23 | -1.23 | 30.09 |
| holdout/live_like | 778 | 54.6 | -24.15 | -8.0 | -4.65 | -24.57 | 30.53 |
| holdout/optimistic | 876 | 84.2 | 41.17 | 12.1 | 12.98 | -2.11 | 23.95 |
| full_q1/live_like | 1780 | 60.2 | -29.72 | -4.2 | -3.22 | -30.58 | 68.24 |
| full_q1/optimistic | 2035 | 87.0 | 121.13 | 16.2 | 21.45 | -2.11 | 54.18 |
| full_available/live_like | 1794 | 62.4 | -37.66 | -5.2 | -3.77 | -39.06 | 67.79 |
| full_available/optimistic | 2095 | 87.8 | 124.98 | 16.5 | 24.03 | -1.71 | 54.92 |

## Top line

- **`live_like` train:** net $-5.64, 999 fills, win 64.5%, maxDD $-6.63
- **`live_like` holdout:** net $-24.15, 778 fills, win 54.6%, maxDD $-24.57
- **`live_like` full Q1:** net $-29.72, 1780 fills, win 60.2%, maxDD $-30.58
- **`live_like` full available (→2026-07-31):** net $-37.66, 1794 fills, win 62.4%, maxDD $-39.06
- **optimistic full Q1 (side-by-side):** net $121.13, 2035 fills, win 87.0%, maxDD $-2.11
- **optimistic full available:** net $124.98, 2095 fills, win 87.8%, maxDD $-1.71

## Notes

- Matches **live shared depth** `[0.01, 0.03]` — not the research per-symbol depth overrides.
- Same book as live (full 10), not the research-trimmed 6-name subset.
- `live_like` is harsh vs optimistic; absolute $ are not a live forecast.
- Spot 2026Q1 zip limits aggressor-flow / LVN proxy; Jan–Jul bars load, but fill count barely rises past Apr (1794 vs 1780) — post-Q1 flow/LVN signals are thin.

