# Kraken stink + multi-layer outer quotes

**Status:** RETIRED from LIVE after the 2026-08-21 anti-farm incident  
**Scope now:** simulation/shadow research only  
**Date:** 2026-08-21

## Intent vs what we had

| | Stink / multi (wanted) | What LIVE was doing |
|--|------------------------|---------------------|
| Goal | Rest tiny post-only clips at **wick-tip distances** so spike candles fill outer sells/buys | Tight **join_as** fee-floor (~4 bps) twin clips |
| Layers | L0 near fair; **outers** at tens–hundreds of bps | `MAX_LAYERS=1` (and legacy multi was only `half*(1+0.25*i)` ≈ 4–6 bps) |
| Anti-farm | Every layer/source | Unsafe opposite orders are blocked at final mutation |

Original Kraken stink research lives under `lab/stink-quoter/` (`StinkParams.depths ≈ 1–2%`, LVN profile). Gateway was reused; strategy units stay masked. This restores the **quoting regime** inside `kraken_mm`.

## Historical knobs (do not deploy LIVE)

| Env | Role | LIVE stink |
|-----|------|------------|
| `KRAKEN_MM_MAX_LAYERS` | Quote depth | `3` |
| `KRAKEN_MM_LAYER_OFFSET_BPS` | Absolute half-distance from fair per layer (`0` = use join/fee half) | `0,50,150` |
| `KRAKEN_MM_PCT_LIM_LONG/SHORT` | Equity share per name (need room for 3 clips) | `1.0` |
| `KRAKEN_MM_CLIP_COIN` | Size per layer | `0.0001` |
| `KRAKEN_MM_ANTIFARM*` | L0 reverse-edge after fill | unchanged / on |

Generic layer code remains in `strategy/engine.py`; the deploy drop-in now
forces one layer and clears fixed offsets. This document is not a LIVE
recommendation.

## Distances (BTC ~73k)

| Layer | Offset | ≈ $ from mid |
|-------|-------:|-------------:|
| L0 | ~4 bps (fee floor) | ~$29 |
| L1 | 50 bps | ~$365 |
| L2 | 150 bps | ~$1,095 |

The 50/150 grid was arbitrary/conditional research and is not LIVE-safe by
evidence. Explore alternatives only in simulation or read-only shadow mode.

## Verify

```bash
journalctl --user -u kraken-mm -f | rg 'layer_offset|bid_bps|ask_bps|bids=3'
# Expect: max_layers=3 layer_offset_bps=[0.0, 50.0, 150.0]
# Expect: bid_bps=[L0=-4.0 L1=-50.0 L2=-150.0] ask_bps=[L0=+4.0 L1=+50.0 L2=+150.0]
```

## Quick wick sim (OHLC)

`research/run_stink_wick_sim.py` — counts how often 1m upper/lower wicks would touch tight-only vs stink outers on PF_XBTUSD public OHLC.

## Sim snapshot (2026-08-21)

Spot XBTUSD 1m OHLC (~2000 bars, public):

| Offset | Upper-wick hit rate | Lower-wick hit rate |
|-------:|--------------------:|--------------------:|
| 4 bps (tight) | 9.10% | 7.70% |
| 50 bps | 0.80% | 0.50% |
| 150 bps | 0.30% | 0.25% |

Stink outers are sparse by design — chart-scale tips never reach a 4bps join.

## LIVE journal proof

```
max_layers=3 layer_offset_bps=[0.0, 50.0, 150.0]
requote PF_XBTUSD bids=3 asks=3 ... bid_bps=[L0=-6.3 L1=-52.3 L2=-152.3] ask_bps=[L0=+1.8 L1=+47.8 L2=+147.8]
```
