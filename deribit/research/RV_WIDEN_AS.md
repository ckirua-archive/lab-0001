# Short-horizon RV / range → AS widen + size

Steal from auto-research
[`lab/vol-forecast/experiments/strategy_selector.py`](../../../auto-research/lab/vol-forecast/experiments/strategy_selector.py):

```text
risk_z = max(0, (pred_abs − risk_median) / risk_iqr)
half_spread = half_spread_bps + vol_widen_bps · min(risk_z, 4)
```

Live/paper MM has no fold-trained `pred_abs`. This module substitutes a
**realized** short-horizon proxy from recent mids (and optional prints):

| Feature | Definition |
|---------|------------|
| `rv_bps` | `1e4 · √Σ (Δlog mid)²` over `window_s` |
| `range_bps` | `(high/low − 1)·1e4` on mids, enriched by print high/low |
| `risk_proxy` | `max(rv_bps, range_bps)` |
| `risk_z` | `max(0, (proxy − median) / iqr)` capped at `Z_CAP` |

Baseline median/IQR: rolling deque of prior proxies (`BASELINE_S`), else env
fallback median/IQR. Size shrinks with `risk_z`; AS σ can be scaled the same way.

**Default off.** No LIVE enable from this doc.

## Module

Canonical code:
[`quant/python/strategies/deribit_mm/strategy/vol_widen.py`](../../quant/python/strategies/deribit_mm/strategy/vol_widen.py)

Thin AS helpers in
[`inventory.py`](../../quant/python/strategies/deribit_mm/strategy/inventory.py):
`optimal_half_spread_widened`, `bump_sigma_for_risk_z`.

## API

```python
from deribit_mm.strategy.vol_widen import (
    RvWidenConfig,
    RvWidenTracker,
    evaluate_rv_widen,
    apply_rv_widen_half_spread,
    apply_rv_widen_size,
    apply_rv_widen_sigma,
)
from deribit_mm.strategy.inventory import optimal_half_spread_widened

cfg = RvWidenConfig.from_env()          # DERIBIT_MM_RV_WIDEN=0 → disabled
tr = RvWidenTracker(cfg)
tr.push_mid(ts, mid)
tr.push_print(ts, price)               # optional range enrichment
d = tr.evaluate(now=ts)

half_bps = optimal_half_spread_widened(vol, T, fee_floor, params, widen_bps=d.widen_half_spread_bps)
# equivalent: apply_rv_widen_half_spread(optimal_half_spread(...), d)
qtybtc = apply_rv_widen_size(qtybtc, d)
vol = apply_rv_widen_sigma(vol, d)     # optional AS risk bump before reservation
```

`RvWidenDecision` fields: `risk_z`, `rv_bps`, `range_bps`, `risk_proxy_bps`,
`widen_half_spread_bps`, `size_mult`, `sigma_mult`, `reason`.

## Env knobs

| Variable | Default | Meaning |
|----------|---------|---------|
| `DERIBIT_MM_RV_WIDEN` | `0` | Master switch (`1`/`true`/`on`) |
| `DERIBIT_MM_RV_WIDEN_WINDOW_S` | `15` | Mid/print lookback; **clamped to [5, 30]** |
| `DERIBIT_MM_RV_WIDEN_BASELINE_S` | `300` | History for median/IQR |
| `DERIBIT_MM_RV_WIDEN_BPS` | `2` | `vol_widen_bps` scale on `risk_z` |
| `DERIBIT_MM_RV_WIDEN_Z_CAP` | `4` | Cap on `risk_z` (selector used 4) |
| `DERIBIT_MM_RV_WIDEN_MIN_MIDS` | `5` | Min mids in window else neutral |
| `DERIBIT_MM_RV_WIDEN_MIN_BASELINE` | `8` | Min history before real IQR |
| `DERIBIT_MM_RV_WIDEN_FALLBACK_MEDIAN_BPS` | `2` | Cold-start median |
| `DERIBIT_MM_RV_WIDEN_FALLBACK_IQR_BPS` | `1` | Cold-start IQR |
| `DERIBIT_MM_RV_WIDEN_SIZE_FLOOR` | `0.25` | Min `size_mult` |
| `DERIBIT_MM_RV_WIDEN_SIZE_Z_SCALE` | `0.20` | `size_mult = max(floor, 1 − scale·z)` |
| `DERIBIT_MM_RV_WIDEN_SIGMA_Z_SCALE` | `0.10` | `sigma_mult = 1 + scale·z` |

## Engine hook (optional — not LIVE-wired)

Composition site is `_fill_quotes_as` after `optimal_half_spread` / before
`build_ladder` (same place as toxicity widen). Keep behind the env flag; do
**not** enable on systemd units from this note. Sibling modules (`toxicity.py`,
OB ladder sims) are untouched.

## Tests

```bash
cd /home/dev/dev/lab/deribit
PYTHONPATH=/home/dev/dev/lab/quant/python/strategies pytest tests/test_vol_widen.py tests/test_inventory.py -q
```
