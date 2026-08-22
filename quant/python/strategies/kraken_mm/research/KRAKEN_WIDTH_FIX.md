# Kraken MM width fix → AS join model

**Superseded in part by:** `KRAKEN_AS_QUOTE_MODEL.md` (LIVE now runs `join_as`, not flat `QUOTE_BPS=3` alone).

## Timeline

1. **Before:** LIVE `QUOTE_BPS=10` → ~10.1 half / ~20.2 full on PF.
2. **Interim:** flat `QUOTE_BPS=3` (sim `tighter_fee_floor`) → ~3.1 / ~6.2.
3. **Now:** `KRAKEN_MM_QUOTE_MODEL=join_as` — `half = max(fee_floor, book½+join)` + light AS inventory skew on LIVE.

Sim ref: `KRAKEN_FEATURES_EQUITY_SIM.md`.

## Rollback to prior 10 bps flat

```bash
# live-orders.conf: QUOTE_MODEL=flat QUOTE_BPS=10
systemctl --user daemon-reload && systemctl --user restart kraken-mm
```
