# Kraken mid freshness (stale SHM / LIVE start gate)

**When:** 2026-08-21  
**Unit:** `kraken-mm` LIVE (`MD_VIA_GATEWAY=1`)

## Incident

LIVE started against a long-lived `kraken-gateway-cpp` and quoted PF at
**SHM mid ~73253** while REST/ticker was **~77900+** (~600 bps). Age-only
staleness (`KRAKEN_MD_STALE_MS`) did not catch it: the MD ring kept delivering
ticks, so local `ts_mono` looked fresh.

Evidence (`journalctl --user -u kraken-mm`, ~12:47 CEST):

```
requote PF_XBTUSD ... mid=73253.5 ... md=gateway live=True
...
requote PF_XBTUSD ... mid=77963.5 ... md=gateway live=True
```

Residual short `PF_XBTUSD 0.0001 @ 77963` was flatten-closed reduce-only; book
confirmed flat + 0 orders before restart.

## Root cause

`mid_source.resolve_tickers` preferred SHM whenever cache age <= stale_ms, with
**no REST cross-check**. Overnight / long-uptime gateway SHM can publish a
wrong BBO that still updates the ring.

## Fix

In `kraken_mm/mid_source.py` + `runner.py`:

1. **Age bound:** `KRAKEN_MD_MAX_AGE_S` (default 2s) marks SHM `gateway_stale`.
2. **Cross-check:** `KRAKEN_MD_CROSS_CHECK_BPS` (default **75**). If
   `|shm-rest|/rest` exceeds the cap, reject SHM and fall back to REST
   (`source=rest_after_divergent_shm`).
3. **LIVE start gate:** `assert_mids_fresh_for_live` before OE; refuses start
   when mids are unusable (restart gateway to clear SHM garbage).
4. **Per-cycle gate:** LIVE skips place/edit when `mid_usable_for_live` fails.
5. **Ops:** Restart `kraken-gateway-cpp` before LIVE unmask when SHM diverges.

| Env | Default | Role |
|-----|---------|------|
| `KRAKEN_MD_STALE_MS` | 500 | Soft SHM cache age |
| `KRAKEN_MD_MAX_AGE_S` | 2 | Hard SHM age for LIVE |
| `KRAKEN_MD_CROSS_CHECK_BPS` | 75 | Max SHM vs REST divergence |
| `KRAKEN_MD_LIVE_ALLOW_REST_AFTER_DIVERGE` | 1 | Allow REST after SHM reject |

Tests: `tests/test_mid_freshness.py` (stale reject, divergent reject, agreeing
allow).

## LIVE restart checklist

1. Confirm flat + 0 orders.
2. `systemctl --user restart kraken-gateway-cpp` -> wait healthy.
3. Prove SHM mid ~= REST mid (div << 75 bps) on PF_XBTUSD.
4. Unmask + start `kraken-mm` with LIVE drop-in (XBT-only, join_as,
   antifarm >=6 bps / 900 s memory, `MAX_LAYERS=1`, no stink 50/150, no ETH).
5. If unsafe recur: stop + mask + cancel_all.
