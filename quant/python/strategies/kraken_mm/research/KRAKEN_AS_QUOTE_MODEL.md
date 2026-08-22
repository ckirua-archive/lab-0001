# Kraken AS / join quote model (LIVE)

**When:** 2026-08-21  
**Unit:** `kraken-mm` with `KRAKEN_MM_LIVE_ORDERS=1`, `KRAKEN_MM_QUOTE_MODEL=join_as`

## Model

```
fee_floor = maker_fee_bps + fee_buffer_bps          # e.g. 2+1 = 3
half      = max(fee_floor, book_half + join_buffer) # join/touch, never undercut fees
fair      = light AS reservation (inv + portfolio skew; optional vol term)
```

- **Safety unchanged:** `MAX_BOOK_SPREAD_BPS` skip, soft/hard delta fuses, tiny clip/equity.
- **Reasons:** `as_join` (near-zero skew), `as_skew` (|skew|≥0.25bps), `book_too_wide`, `hedge_mode`.
- **`QUOTE_BPS`:** ignored for width under `join_as` (fee floor owns the minimum). Kept in env for flat rollback.

Code: `strategy/as_quote.py`, `strategy/engine.py` (`quote_model=join_as`).

## Before / after (PF)

| Era | Half | Full | Notes |
|-----|------|------|-------|
| Prior LIVE flat | ~10.1 bps | ~20.2 bps | `QUOTE_BPS=10` |
| Flat fee-floor | ~3.1 bps | ~6.2 bps | `QUOTE_BPS=3` only |
| **join_as LIVE** | ~3.1 bps (tight book) | ~6.2 bps | fee floor + join; skew reasons when inventory |

On wider books (still &lt;25bps skip): half rises to `book½+join` so quotes sit outside touch.

## Rollback

```bash
# A) flat + old 10bps width
# in live-orders.conf:
#   KRAKEN_MM_QUOTE_MODEL=flat
#   KRAKEN_MM_QUOTE_BPS=10
systemctl --user daemon-reload && systemctl --user restart kraken-mm

# B) keep join_as but disable vol term
#   Environment=KRAKEN_MM_AS_USE_VOL_TERM=0
```

## Paper A/B

`kraken-mm-sim` left **disabled** for optional later A/B (`QUOTE_MODEL=join_as`, `LIVE_ORDERS=0`). Do not enable unless comparing paper fills.


## Journal proof (2026-08-21 ~01:05 CEST)

```
quote_model=join_as fee_floor_bps=3.00 live_orders=True dry_run=False
requote PF_XBTUSD ... reason=as_join model=join_as half_bps=3.00 book_bps=0.14 live=True
requote FF_XBTUSD_260925 ... reason=as_skew model=join_as half_bps=3.00 skew_bps=-0.85 live=True
```

PF resting ~3.0 half / ~6.1 full (was ~10.1 / ~20.2 under flat `QUOTE_BPS=10`).
