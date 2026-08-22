# Early soft + lean clip (tick tape)

**Verdict: AMBIGUOUS** — live_ok=`False`

fills 16→17; notional 247.59→131.54; m1 -1.27→-1.41; m5 -1.20→-1.34

Kills: `inventory_not_farther`

## Sizing

- Equity ref: `$297`
- Soft/hard/pos: `0.0017399999999999998` / `0.0029` / `0.0029`
- Baseline clip=`0.0002` early_soft=`0.5`
- Candidate clip=`0.0001` early_soft=`0.7`

## Tape

- `PF_XBTUSD` trades n=`25000` 2026-08-21T16:17:32.583000+00:00 → 2026-08-21T18:35:20+00:00
- Source: `kraken_futures_v3_history`

## Table

| Arm | clip | soft | n_fills | uniq px | same-px top% | max|net| | two-sided | m1 | m5 | notional | hard |
|-----|-----:|-----:|--------:|--------:|-------------:|--------:|----------:|---:|---:|---------:|-----:|
| baseline_live | 0.0002 | 0.50 | 16 | 16 | 6% | 0.0006 | 100% | -1.27 | -1.20 | 247.59 | 0 |
| soft70_lean | 0.0001 | 0.70 | 17 | 16 | 12% | 0.0003 | 100% | -1.41 | -1.34 | 131.54 | 0 |

## LIVE recipe (apply only on PASS)

```
KRAKEN_MM_EARLY_SOFT_FRAC=0.70
KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0
KRAKEN_MM_CLIP_COIN=0.0001
```

- LIVE applied: **False**
- Antifarm / fee floor: **unchanged**

## Artifacts

- `research/out/early_soft_lean_tick_summary.json`

