# Inventory MM exit-mode grid (Kraken PF holdout)

Generated: `2026-08-19T17:52:23.596427+00:00` (grid JSON `2026-08-19T17:42:03.771742+00:00` · exit-sweep hb=1 `2026-08-19T17:43:43.585970+00:00` · XBT sens hb=0.15 `2026-08-19T17:52:04.306948+00:00`)

## Scope

- **Full matrix:** 3 symbols × 3 exit modes × quote_bps `{grid['quote_bps_grid']}` × hard_band `{grid['hard_band_grid']}` × fill profiles (see `research/out/inventory_mm_exit_grid.json`, 108 rows).
- **Exit-sweep (hb=1.0):** same modes/quotes on holdout (`research/out/inventory_mm_exit_sweep_hb1_full.json`, 54 rows) — confirms grid at default band width.
- **Sensitivity:** PF_XBTUSD only, `hard_band_frac=0.15` (`research/out/inventory_mm_exit_sensitivity_xbt_hb015.json`) to stress hard-band exits.

- Window: `2026-02-15` → `2026-04-01`
- Symbols: `PF_XBTUSD, PF_ETHUSD, PF_HYPEUSD`

## Top 5 configs (portfolio live_like net Σ, then lower max DD)

| rank | exit_mode | quote_bps | hard_band | ll net Σ | ll max DD | cal net Σ | cal max DD |
|------|-----------|-----------|-----------|----------|-----------|-----------|------------|
| 1 | maker_only | 15 | 0.8 | -11.52 | 9.14 | -13.03 | 10.11 |
| 2 | maker_only | 15 | 1 | -11.52 | 9.14 | -13.03 | 10.11 |
| 3 | hard_band_limit | 15 | 0.8 | -11.52 | 9.14 | -13.03 | 10.11 |
| 4 | hard_band_limit | 15 | 1 | -11.52 | 9.14 | -13.03 | 10.11 |
| 5 | hard_band_market | 15 | 0.8 | -11.52 | 9.14 | -13.03 | 10.11 |

## Exit-mode differentiation

At **hard_band_frac 0.8 and 1.0**, `maker_only`, `hard_band_limit`, and `hard_band_market` produce **identical** portfolio live_like PnL and DD on this holdout (winner always **quote_bps=15**). Inventory never hits the band aggressively enough for limit vs market to diverge.

At **hard_band_frac=0.15** (XBT only), `maker_only` and `hard_band_limit` remain identical; **`hard_band_market` records taker exits** (1 taker fill per quote width) with ~0.0003 USD worse net at 15 bps vs maker-only. Prefer **maker_only** unless shadow shows repeated band breaches.

### PF_XBTUSD live_like @ hard_band_frac=0.15

| exit_mode | quote_bps | net USD | max DD | taker fills |
|-----------|-----------|---------|--------|-------------|
| maker_only | 8 | -3.049 | 3.099 | 0 |
| maker_only | 12 | -1.577 | 1.601 | 0 |
| maker_only | 15 | -0.840 | 0.879 | 0 |
| hard_band_limit | 8 | -3.049 | 3.099 | 0 |
| hard_band_limit | 12 | -1.577 | 1.601 | 0 |
| hard_band_limit | 15 | -0.840 | 0.879 | 0 |
| hard_band_market | 8 | -3.049 | 3.099 | 1 |
| hard_band_market | 12 | -1.577 | 1.601 | 1 |
| hard_band_market | 15 | -0.840 | 0.879 | 1 |

## Recommendation

**Sim/shadow default:** `maker_only` · **quote_bps=`15`** · **hard_band_frac=`0.8`** (1.0 is equivalent on holdout).

Portfolio holdout live_like net **-11.52 USD** (max pair DD **9.14 USD**). Loss is dominated by **PF_HYPEUSD** (~9.14 USD); XBT/ETH are ~1–1.5 USD each at 15 bps.

Do **not** change live MM from this research alone; use shadow soak and promotion gates in `INVENTORY_MM_KRAKEN.md`.

### Per-pair live_like (recommended config)

| pair | net | max_dd | fills | taker |
|------|-----|--------|-------|-------|
| PF_XBTUSD | -0.84 | 0.88 | 1743 | 0 |
| PF_ETHUSD | -1.54 | 1.57 | 2759 | 0 |
| PF_HYPEUSD | -9.14 | 9.14 | 3742 | 0 |

## Reproduce

```bash
cd research
python3 inventory_mm_kraken.py --exit-grid \
  --symbols PF_XBTUSD,PF_ETHUSD,PF_HYPEUSD \
  --exit-mode maker_only,hard_band_limit,hard_band_market \
  --quote-bps-sweep 8,12,15 \
  --hard-band-sweep 0.8,1.0

python3 inventory_mm_kraken.py --exit-sweep \
  --symbols PF_XBTUSD,PF_ETHUSD,PF_HYPEUSD \
  --exit-mode maker_only,hard_band_limit,hard_band_market \
  --quote-bps-sweep 8,12,15 --hard-band-frac 1.0

python3 inventory_mm_kraken.py --exit-sweep \
  --symbols PF_XBTUSD \
  --exit-mode maker_only,hard_band_limit,hard_band_market \
  --quote-bps-sweep 8,12,15 --hard-band-frac 0.15
```

- Grid JSON: `research/out/inventory_mm_exit_grid.json`
- Sweep hb=1: `research/out/inventory_mm_exit_sweep_hb1_full.json`
- XBT sens: `research/out/inventory_mm_exit_sensitivity_xbt_hb015.json`

