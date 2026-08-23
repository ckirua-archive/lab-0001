# Live cross-section session — 2026-08-20 ~20:22 CEST

## Answer: all futs or N=?

**Not all futures.** Universe has **13** BTC futures. At ~0.001 BTC equity and Deribit **$10** min clips (~0.000138 BTC @ 72.7k):

| lim (tighter side) | max N with empty-book min clip |
|--------------------|--------------------------------|
| 50% (prior deploy) | **3** |
| 100% (archival long) | **7** |
| ≥179% | **13** (rejected — >equity) |

`example.py` quotes every future with `equity/N` capacity; on this account that is
impossible without oversizing. We take the archival **100%/200%** lims and
`PORTFOLIO=all` (auto-trims to capacity) → **N=7**.

## Session config

| Env | Value |
|-----|-------|
| `DERIBIT_MM_PORTFOLIO` | `all` (trim to N_cap) |
| `DERIBIT_MM_PORTFOLIO_MAX_N` | `13` |
| `DERIBIT_MM_PCT_LIM_LONG/SHORT` | `100` / `200` |
| `DERIBIT_MM_MAX_LAYERS` | `1` |
| `DERIBIT_MM_MAX_NET_DELTA_BTC` | `0.00055` |
| `DERIBIT_MM_LIVE_ORDERS` | **1** (gateway + mm drop-ins) |

Expected book (perp + inventory + longer-dated empties): PERP, SEP26, DEC26,
MAR27, JUN27, OCT26, 11SEP26.

Pre-start residual was flat after market-flatten of three +10 USD longs
(PERP/DEC/MAR) that accrued during an early SHM-stale cancel storm; net → **0**.

## Live start

- **Start (local):** 2026-08-20 20:24 CEST / 18:24 UTC (post-flatten restart)
- First LIVE attempt ~20:22 CEST; kill-tripped after fills → flatten → restart
- Units: `deribit-gateway-cpp.service`, `deribit-mm.service` (`Restart=always`)
- Runner: soft SHM stale uses RPC BBO (no book-wide cancel_all unless `REQUIRE_SHM_MD`)

## Watching PnL

```bash
journalctl --user -u deribit-mm.service -f | grep --line-buffered ' pnl '
# or
PYTHONPATH=/home/dev/dev/lab/deribit /home/dev/.venvs/dev/bin/python -m deribit_mm.tools.pnl_watch --every 15
```

Metrics: account `equity` / `session_upl` / `total_pl` (**fee-inclusive**), session
`equity-equity_init`, estimated `fees_est` (maker on `|Δsize|`), futures
`pos_upl`/`pos_rpnl`, net `delta`. Cadence: `DERIBIT_MM_PNL_EVERY_S=30`.

## Fees / spreads (Aug 2026 standard tier)

| Knob | Default | Role |
|------|---------|------|
| `DERIBIT_MM_MAKER_FEE_BPS` | **1.5** | Post_only fill cost |
| `DERIBIT_MM_TAKER_FEE_BPS` | **3.5** | Flatten / cross awareness |
| `DERIBIT_MM_FEE_BUFFER_BPS` | **0.5** | Min edge above maker |
| Half-spread floor | **2.0 bps** | `max(mkt_impact, maker+buffer)` |

`session_pnl` already nets fees via equity; `fees_est` is a separate drag line
(do not subtract twice).
