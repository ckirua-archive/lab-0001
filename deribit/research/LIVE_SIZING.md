# Live sizing — delta-neutral portfolio @ ~0.001 BTC (2026-08-20)

Supersedes single-instrument perpetual-only soak. See also
`DELTA_NEUTRAL_PORTFOLIO.md` and `LIVE_CROSS_SECTION_2026-08-20.md`.

## Constraint

| Item | Value |
|------|-------|
| Equity | ≈ 0.001 BTC |
| Min trade | **10 USD** / name ≈ **0.00014 BTC** @ 72.5k |
| Strategy | Multi-future MM (example.py), not single perp |
| Universe | **13** BTC futures |

Full 13-future book needs tighter-side lim ≥ ~179% of equity for one min clip
per name → **not used**. Archival **100%/200%** lims → capacity N ≈ **7**.

## Params (live hours session)

| Env | Value |
|-----|-------|
| `DERIBIT_MM_EQUITY_BTC` | `0.001` |
| `DERIBIT_MM_PORTFOLIO` | `all` (falls back to auto trim at N_cap) |
| `DERIBIT_MM_PORTFOLIO_MAX_N` | `13` |
| `DERIBIT_MM_PORTFOLIO_MIN_NAMES` | `2` |
| `DERIBIT_MM_MAX_LAYERS` | `1` |
| `DERIBIT_MM_MAX_POSITION_BTC` | `0.0008` (per name) |
| `DERIBIT_MM_MAX_NET_DELTA_BTC` | `0.00055` |
| `DERIBIT_MM_PCT_LIM_LONG/SHORT` | `100` / `200` |
| `DERIBIT_MM_INVENTORY_SKEW_BPS` | `5` |
| `DERIBIT_MM_PORTFOLIO_SKEW_BPS` | `8` |
| `DERIBIT_MM_LIVE_ORDERS` | **1** via systemd drop-ins while soaking |

LIVE is **blocked in runner** if portfolio has `<2` instruments.

Both **gateway-cpp** and **deribit-mm** read `DERIBIT_MM_LIVE_ORDERS` (mutations dry at the gateway if `0`).

## Do not

- Do not set `DERIBIT_MM_INSTRUMENTS=BTC-PERPETUAL` alone for “the” strategy.
- Do not leave `LIVE_ORDERS=1` on a single-name path.
- Do not raise lim above ~100% just to force N=13 on this equity.
