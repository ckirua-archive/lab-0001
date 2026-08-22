# Inventory hygiene surf

**Verdict: HYGIENE-ONLY** — winner=`D_dense_toxic` — label=`HYGIENE-ONLY`

D_dense_toxic improves inventory hygiene vs live_like but fee-adj still -0.9759 (baseline -1.1505) — NOT edge; do not promote as P&L

## Philosophy → policy

| Philosophy | Policy / flag |
|------------|---------------|
| Many small orders that follow mid | `DENSE_OFFSETS` + `MID_FOLLOW_REQUOTE_BPS` (default OFF) |
| Prefer flat; trade optional | `STRICT_FLAT_EARLY_SOFT` / early_soft close-only (default OFF) |
| Toxic inventory → withdraw | `TOXIC_INV_WITHDRAW` + gate (default OFF) |
| Outer-first as soft pressure rises | `INV_OUTER_FIRST` (default OFF) |
| LIVE unchanged unless hygiene PASS | all flags default OFF; no drop-in |

## Sizing freeze

- Equity reference: `$297.00`
- Lean clip: `0.0001` hard=`0.0029` soft=`0.00174` pos=`0.0029`
- early_soft_frac=`0.5` mid_follow_bps=`3.0`

## Data

- `PF_XBTUSD`: kraken_futures:PF_XBTUSD n=2000
- `FF_XBTUSD_260925`: kraken_futures:FF_XBTUSD_260925 n=2000
- `FF_XBTUSD_261225`: kraken_futures:FF_XBTUSD_261225 n=2000

## Arm table (mean across windows) — hygiene primary

| Arm | Time flat | Time-in-ok | max|net| | Toxic fill% | MO 5s | Churn | Fee-adj eq | Hard |
|-----|----------:|-----------:|---------:|------------:|------:|------:|-----------:|-----:|
| A_live_like | 12.49% | 100.00% | 0.00103333 | 51.7% | -1.34 | 458 | -1.1505 | 0 |
| B_dense_sticky | 1.36% | 100.00% | 0.0004 | 50.0% | -23.57 | 0 | -0.8002 | 0 |
| C_dense_follow | 11.58% | 100.00% | 0.0015 | 50.0% | -0.67 | 459 | -1.5593 | 0 |
| D_dense_toxic | 31.54% | 100.00% | 0.000466667 | 50.8% | -1.55 | 360 | -0.9759 | 0 |
| E_strict_flat | 11.74% | 100.00% | 0.00123333 | 50.4% | -0.85 | 459 | -1.2391 | 0 |

## Kill / caution flags

- none

## Promote recommendation

- Verdict: **HYGIENE-ONLY**
- HYGIENE-ONLY: inventory metrics improve but fee-adj still negative — do NOT call this edge. Leave LIVE alone; keep paper soak OFF. Knobs documented default OFF.

### Documented knobs (default OFF — do not apply to LIVE)

```
KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0
KRAKEN_MM_CLIP_COIN=0.0001
KRAKEN_MM_MAX_LAYERS=5
KRAKEN_MM_DENSE_OFFSETS=1
KRAKEN_MM_LAYER_OFFSET_BPS=0,8,20,40,80
KRAKEN_MM_INV_OUTER_FIRST=1
KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS=3.0
KRAKEN_MM_TOXIC_INV_WITHDRAW=1
KRAKEN_MM_STRICT_FLAT_EARLY_SOFT=0
KRAKEN_MM_EARLY_SOFT_FRAC=0.5
KRAKEN_MM_MAX_SAME_SIDE_NON_RO=5
KRAKEN_MM_MIN_LAYER_SEP_BPS=12.0
KRAKEN_MM_WICK_STINK=0
```

- LIVE drop-in changed: **False**
- Paper soak: **OFF**

## Artifacts

- `research/out/inventory_hygiene_surf_summary.json`
- `research/out/inventory_hygiene_surf_summary.png`

Supersedes fee-adj ranking in `LEAN_CLIP_SURF.md` for promote decisions.

