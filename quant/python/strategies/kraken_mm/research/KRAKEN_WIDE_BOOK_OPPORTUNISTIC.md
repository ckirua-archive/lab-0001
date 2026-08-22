# Wide-book opportunistic FF quoting (join BBO)

**Unit:** `kraken-mm` LIVE (`QUOTE_MODEL=join_as`, XBT PF + dated FFs)

## Why

Dated FF books (esp. near Sep) often sit **~200–250 bps** wide. A global
`MAX_BOOK_SPREAD_BPS≈55` skipped Sep as `book_too_wide` while PF/Dec stayed
tight. Raising the *global* gate would also loosen PF carelessly.

## Policy

1. **Per-instrument book gates** via `KRAKEN_MM_MAX_BOOK_SPREAD_BPS_BY_SYMBOL`
   (default LIVE: `PF_XBTUSD:55`, `FF_XBTUSD_261225:80`, `FF_XBTUSD_260925:280`).
   Global `KRAKEN_MM_MAX_BOOK_SPREAD_BPS` remains the fallback.
2. **`join_as` places L0 at best bid / best ask** (join touch). Do **not** cut
   inside the spread. If joining touch violates the maker fee floor vs mid,
   step **outside** to the fee-floor distance (never inside).
3. Books wider than `KRAKEN_MM_WIDE_BOOK_OPPORTUNISTIC_BPS` (default 55) log
   reason `wide_book_join`. A fill there is **lucky / stink**: leave inventory
   to portfolio skew + soft/hard bands. Do not specially chase-flatten that
   clip. Hard-band `AUTO_FLATTEN` and antifarm (≥6 bps / 900s) still apply.
4. Antifarm on a reverse side **steps to the safe bound** instead of blanking
   the whole instrument (keeps the allowed side + a safe reverse quote).

## Knobs

| Env | LIVE intent |
|-----|-------------|
| `KRAKEN_MM_QUOTE_MODEL=join_as` | Join BBO + fee floor outside |
| `KRAKEN_MM_MAX_BOOK_SPREAD_BPS=55` | Default / PF fallback |
| `KRAKEN_MM_MAX_BOOK_SPREAD_BPS_BY_SYMBOL=…` | Sep 280, Dec 80, PF 55 |
| `KRAKEN_MM_WIDE_BOOK_OPPORTUNISTIC_BPS=55` | Tag `wide_book_join` |
| `KRAKEN_MM_CLIP_COIN=0.0001` | Tiny size |

## Keep

Mid-freshness gate, antifarm memory, no ETH, no fixed 50/150 stink layers,
Deribit untouched.
