# Inventory + quote spacing control

**Date:** 2026-08-21  
**Scope:** `kraken_mm` LIVE BTC (PF+Sep+Dec); ETH paper unchanged (knobs default off).

## Problem

`join_as` L0 always joined BBO. AS inventory skew only moved `fair`, which L0
ignored — so quotes stayed glued ~fee-floor (~4 bps) even as net Δ climbed.
Wick L1 only needed one tick outside L0, so shallow wicks (~8 bps) sat almost on
touch and left no ladder / follow budget. Soft hedge only blanked the add side
at soft (≥0.6·hard); before that both sides still stacked tight.

## Knobs (env → `MmConfig` / `EngineConfig`)

| Env | LIVE default | Effect |
|-----|-------------:|--------|
| `KRAKEN_MM_MIN_LAYER_SEP_BPS` | 12 | Min L0↔L1 gap (bps); pushes shallow wick out |
| `KRAKEN_MM_L0_INV_WIDEN_BPS` | 8 | Max extra outside-touch on **add** L0 as \|net\|→soft |
| `KRAKEN_MM_EARLY_SOFT_FRAC` | 0.5 | At ≥frac·soft: drop add-side L0 (keep RO close + optional L1) |
| `KRAKEN_MM_MAX_SAME_SIDE_NON_RO` | 2 | Cap non-RO layers/side (L0+L1); RO unlimited |

Code defaults are `0` (legacy). LIVE enables via `live-orders.drop-in.conf`.
Clip unchanged (`0.0001`). Soft/hard hedge + antifarm step/cap unchanged.

## Verify

```bash
journalctl --user -u kraken-mm -b | rg 'min_layer_sep_bps|early_soft|requote'
# Expect startup: min_layer_sep_bps=12.0 l0_inv_widen_bps=8.0 early_soft_frac=0.50
# Flat book + inventory: reason=early_soft, bid L0 absent or widened, L1 sep ≥12
```
