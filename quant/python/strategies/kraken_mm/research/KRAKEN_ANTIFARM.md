# Kraken LIVE anti-farm (post-fill same-level avoid)

> Superseded after the second 2026-08-21 incident. See
> `KRAKEN_ANTIFARM_INCIDENT.md`. The current implementation uses 900-second
> multi-fill price memory and a final mutation gate across every layer/source;
> `kraken-mm` remains under a strict no-restart gate.

**When:** 2026-08-21  
**Unit:** `kraken-mm` LIVE (`QUOTE_MODEL=join_as`, XBT only — no ETH)

## Fill pattern (evidence)

Journal `state=filled` + place/edit within 8s (last ~1h before change):

| Event | Pattern |
|-------|---------|
| 01:15:42 buy FF@73173 → sell@73179 in **4.7s** | reverse within **0.82 bps** |
| 01:16:40 sell FF@73184 → buy@73180 in **2.0s** | reverse within **0.55 bps** |
| 01:17:21 sell FF@73156 → buy@73162 in **4.7s** | reverse within **0.82 bps** |
| 01:21:09 sell PF@72886 → buy@72880 in **3.9s** | reverse within **0.82 bps** |

Opposite fills within 60s: **buy@73173 → sell@73184** in 58s → **+1.50 bps** gross vs ~**4 bps** maker round-trip fees → toxic.

Gateway fills also showed same-price flip risk (e.g. sell then buy near the hit level while `half_bps=3.00`).

## Shipped mechanism (lead)

After our fill on side S at price P (from `fills_since` / edit `state=filled`):

1. Arm antifarm for **`KRAKEN_MM_ANTIFARM_COOLDOWN_S`** (default **20s**)
2. Opposite-side quotes must clear **`min(edge_bps, ban_ticks)`**:
   - after **sell@P**: max bid ≤ min(`P*(1−edge)`, `P − ban_ticks·tick`)
   - after **buy@P**: min ask ≥ max(`P*(1+edge)`, `P + ban_ticks·tick`)
3. Defaults: `MIN_EDGE_BPS=4.0`, `BAN_TICKS=2`
4. Resting quotes stay **post-only** limits; antifarm only steps away / drops layers (does not introduce taker closes — flatten `mkt reduce_only` unchanged)

Code: strategy package safety definitions, wired in `runner.py`
(`antifarm arm`, `antifarm_block`, and `antifarm_final_block` logs).

## Secondary mild widen

| Knob | Before | After |
|------|--------|-------|
| `FEE_BUFFER_BPS` | 1.0 | **2.0** |
| fee floor (`maker+buffer`) | **3.0** half | **4.0** half |
| `BOOK_JOIN_BUFFER_BPS` | 1.0 | **1.5** |
| Typical tight-book half | ~3.0 | **~4.0** (~8 full) |

Still `join_as`: `half = max(fee_floor, book½+join)`.

## Rollback revoked

Do not disable anti-farm or restart `kraken-mm`. The unit is masked under the
strict no-restart gate in `KRAKEN_ANTIFARM_INCIDENT.md`.

## LIVE proof (restart 2026-08-21 ~01:25:40 CEST)

```
kraken-mm starting ... symbols=['PF_XBTUSD', 'FF_XBTUSD_261225', 'FF_XBTUSD_260925']
  quote_model=join_as fee_floor_bps=4.00 antifarm=True cooldown_s=20.0 min_edge_bps=4.00 ban_ticks=2
requote PF_XBTUSD ... model=join_as half_bps=4.00 ... live=True
antifarm arm sell PF_XBTUSD@73120 ... src=maker
antifarm apply PF_XBTUSD antifarm_buy@73104
requote PF_XBTUSD ... reason=as_skew+antifarm ... half_bps=4.00
```

No ETH in instrument list. Resting `send_order` still sets `postOnly=true`.
