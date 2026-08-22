# Lean clip / multi-layer surf

> **Superseded for promote decisions** by [`INVENTORY_HYGIENE_SURF.md`](INVENTORY_HYGIENE_SURF.md).
> Prior bake-off ranked fee-adj among all-losing arms (`dense_grid` least-bad) —
> that is **not edge**. Paper `kraken-mm-paper-lean-surf` stays **OFF**.
> LIVE BTC unchanged. Hygiene redesign: mid-follow + toxic withdraw + prefer-flat.

**Verdict: CONDITIONAL** — winner=`dense_grid`

CONDITIONAL here means least-negative fee-adj among all-losing arms (not promote-to-run); paper soak withdrawn for that reason.

dense_grid edges baseline equity (+1.5689) but promote only via paper dual / documented recipe (not LIVE drop-in)

## Sizing freeze

- Equity reference: `$297.00`
- Baseline (clip follows equity): clip=`0.0002` net=`0.0029` pos=`0.0029`
- Lean (`CLIP_FOLLOWS_EQUITY=0`): clip=`0.0001` (bands same as baseline)
- Soft=`0.00174` early_soft_frac=`0.5`

## Data

- `PF_XBTUSD`: kraken_futures:PF_XBTUSD n=2000
- `FF_XBTUSD_260925`: kraken_futures:FF_XBTUSD_260925 n=2000
- `FF_XBTUSD_261225`: kraken_futures:FF_XBTUSD_261225 n=2000

## Arm table (mean across windows)

| Arm | Fee-adj eq | MO 5s | MO 60s | Fills | max|net| | Hard | Time-in-ok |
|-----|-----------:|------:|-------:|------:|---------:|-----:|-----------:|
| baseline | -2.3013 | -1.42 | -0.94 | 565.3 | 0.00133333 | 0 | 100.00% |
| lean_2 | -1.2219 | -1.10 | -1.05 | 591.3 | 0.000966667 | 0 | 100.00% |
| dense_grid | -0.7323 | -0.25 | 0.67 | 696.7 | 0.0017 | 0 | 99.85% |
| wide_surf | -0.8966 | -0.30 | -0.23 | 588.7 | 0.00113333 | 0 | 100.00% |
| hybrid_inv | -1.0468 | -0.49 | -0.46 | 591.3 | 0.0013 | 0 | 100.00% |

## Kill flags

- none

## Geometry rule (this tape)

- **Denser near-touch** (`dense_grid` 0/8/20/40/80) beat **wider surf** (0/25/60/120) on fee-adj equity and 5s markout.
- `hybrid_inv` (wide + outer-first) did not beat dense on this sample; keep outer-first for paper when stacking ≥4 layers.
- Lean clip alone (`lean_2`) already beats fat baseline — clip scale-down is the first-order win; extra layers are second-order.

## Inventory rule (hybrid_inv)

- `KRAKEN_MM_INV_OUTER_FIRST=1` (default **off**): as `|net|/soft` crosses `early_soft_frac`, drop add-side **outer** layers first; keep L0 join longer.
- Legacy (`INV_OUTER_FIRST=0`): blank add-side L0 at early soft, keep outers.
- Soft hedge still blanks the entire add side; hard still flatten.
- Soft/hard remain on **portfolio net**, not per-layer PnL.

## Lean clip behavior

- `KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0`: `portfolio_value` scales soft/hard/max_pos; clip stays bootstrap `CLIP_COIN` (0.0001).
- Default remains **on** (clip scales) so current BTC LIVE is unchanged.

## Promote recommendation

- Verdict: **CONDITIONAL** (fee-adj least-bad only — **not edge**)
- Do **not** promote or paper-soak on this ranking. See `INVENTORY_HYGIENE_SURF.md`
  for the inventory-hygiene redesign (`HYGIENE-ONLY` on `D_dense_toxic`; paper stays OFF).
- LIVE drop-in unchanged; all new hygiene flags default OFF.

### Exact env recipe (do not apply to LIVE unless PASS)

```
KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0
KRAKEN_MM_CLIP_COIN=0.0001
KRAKEN_MM_MAX_LAYERS=5
KRAKEN_MM_LAYER_OFFSET_BPS=0,8,20,40,80
KRAKEN_MM_INV_OUTER_FIRST=0
KRAKEN_MM_EARLY_SOFT_FRAC=0.5
KRAKEN_MM_MAX_SAME_SIDE_NON_RO=5
KRAKEN_MM_MIN_LAYER_SEP_BPS=12.0
KRAKEN_MM_WICK_STINK=0
```

- LIVE drop-in changed: **False**
- Paper dual unit: **False** (OFF; superseded by inventory hygiene surf)

## Artifacts

- `research/out/lean_clip_surf_summary.json`
- `research/out/lean_clip_surf_summary.png`

