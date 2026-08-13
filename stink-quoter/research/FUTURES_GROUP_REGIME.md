# Futures group regime

**Scope:** partition live10 + expand6 by vol/liquidity; group-tuned depth (shared trail +8/−4, max_pos=1). Offline only — no live deploy.

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Params:** equity $100, max_pos=1, trail +8/−4, **exit_horizon_m=30**, LVN depth baseline [0.01, 0.03]
- **Fill profiles:** `calibrated` + `live_like` (always)
- **Primary grouping:** `adv_tertiles` — train ADV proxy tertiles (high→majors, low→thin)

## Groups

Metrics on **train** window: 1m log-return σ, ADV proxy (Σ close×volume / days), median |ret|.

| symbol | group | σ_1m | ADV proxy $/day | med\|ret\| | live? |
|--------|-------|-----:|----------------:|----------:|:-----:|
| PF_XBTUSD | majors | 0.000805 | 376,737,887 | 0.000271 | Y |
| PF_ETHUSD | majors | 0.001128 | 165,663,625 | 0.000369 | Y |
| PF_SOLUSD | majors | 0.001231 | 68,473,374 | 0.000437 | Y |
| PF_XRPUSD | majors | 0.001241 | 40,427,171 | 0.000452 | Y |
| PF_ADAUSD | mid | 0.001283 | 7,657,421 | 0.000482 | Y |
| PF_LINKUSD | thin | 0.001203 | 3,018,920 | 0.000234 | Y |
| PF_ZECUSD | majors | 0.001866 | 23,017,289 | 0.000776 | Y |
| PF_TAOUSD | thin | 0.001570 | 1,736,560 | 0.000290 | Y |
| PF_SUIUSD | mid | 0.001468 | 11,661,670 | 0.000533 | Y |
| PF_HYPEUSD | mid | 0.001890 | 3,389,599 | 0.000000 | Y |
| PF_DOGEUSD | mid | 0.001286 | 10,457,647 | 0.000374 |  |
| PF_AVAXUSD | mid | 0.001172 | 4,781,652 | 0.000394 |  |
| PF_UNIUSD | thin | 0.001541 | 1,905,287 | 0.000182 |  |
| PF_BCHUSD | thin | 0.001111 | 1,621,807 | 0.000000 |  |
| PF_XMRUSD | mid | 0.001972 | 3,577,428 | 0.000498 |  |
| PF_XLMUSD | thin | 0.001218 | 1,252,789 | 0.000000 |  |

### Membership summary

- **majors:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ZECUSD
- **mid:** PF_SUIUSD, PF_DOGEUSD, PF_ADAUSD, PF_AVAXUSD, PF_XMRUSD, PF_HYPEUSD
- **thin:** PF_LINKUSD, PF_UNIUSD, PF_TAOUSD, PF_BCHUSD, PF_XLMUSD

## Alternative groupings tried

| scheme | majors | mid | thin |
|--------|--------|-----|------|
| `adv_tertiles` **(primary)** | XBT, ETH, SOL, XRP, ZEC | SUI, DOGE, ADA, AVAX, XMR, HYPE | LINK, UNI, TAO, BCH, XLM |
| `sigma_tertiles` | XBT, BCH, ETH, AVAX, LINK | XLM, SOL, XRP, ADA, DOGE, SUI | UNI, TAO, ZEC, HYPE, XMR |
| `liq_vol_composite` | XBT, ETH, SOL, BCH, XRP | AVAX, LINK, XLM, DOGE, ADA, SUI | UNI, TAO, ZEC, HYPE, XMR |

## Train-selected knobs

- **Depth pack (primary scheme):** {'majors': 0.01, 'mid': 0.01, 'thin': 0.01} (train net $90.78)
- **Vol-scaled k (alt):** k=8.0 (train net $75.35)
- **Flow/exit (on best depth):** flow=`all_off`, exit=`majors_15` (train net $124.87)
- **Thin max_depth:** 0.04

## Book comparison

Cells: `net / maxDD / sharpe / fills / fees`.

| book | n | calibrated train | calibrated holdout | live_like holdout |
|------|--:|------------------|--------------------|-------------------|
| live10_baseline | 10 | 76.22 / -1.28 / 17.05 / 1133 / 33.55 | 39.89 / -1.61 / 13.89 / 853 / 26.54 | -13.98 / -16.27 / -2.70 / 723 / 28.39 |
| live10_group_depth | 10 | 77.23 / -1.29 / 17.22 / 1144 / 33.89 | 39.47 / -2.60 / 11.01 / 901 / 28.09 | -15.56 / -17.95 / -2.77 / 758 / 29.78 |
| expanded16_flat | 16 | 90.78 / -1.99 / 17.65 / 1353 / 40.11 | 41.61 / -1.60 / 14.08 / 914 / 28.36 | -15.53 / -17.87 / -2.90 / 779 / 30.52 |
| expanded16_group_depth | 16 | 91.52 / -1.99 / 17.76 / 1367 / 40.55 | 41.27 / -2.33 / 11.34 / 968 / 30.03 | -18.28 / -20.54 / -3.10 / 815 / 31.94 |
| expanded16_group_tuned | 16 | 124.87 / -1.90 / 21.00 / 2002 / 58.58 | 58.71 / -2.09 / 13.39 / 1403 / 43.41 | -29.47 / -29.85 / -4.34 / 1184 / 46.26 |
| expanded16_vol_scaled | 16 | 75.35 / -1.28 / 16.03 / 1142 / 33.44 | 31.15 / -1.61 / 11.32 / 744 / 23.03 | -7.37 / -11.21 / -1.75 / 618 / 24.07 |
| majors_only | 5 | 66.26 / -1.28 / 17.93 / 926 / 27.21 | 20.61 / -1.73 / 8.74 / 512 / 15.85 | -8.81 / -10.87 / -2.19 / 432 / 16.81 |
| majors_mid | 11 | 84.88 / -2.02 / 17.30 / 1273 / 37.83 | 26.09 / -1.60 / 9.82 / 700 / 21.81 | -14.02 / -15.32 / -3.07 / 586 / 22.87 |
| expanded16_alt_composite_depth | 16 | 90.78 / -1.99 / 17.65 / 1353 / 40.11 | 41.61 / -1.60 / 14.08 / 914 / 28.36 | -15.53 / -17.87 / -2.90 / 779 / 30.52 |
| live10_alt_composite_depth | 10 | 76.22 / -1.28 / 17.05 / 1133 / 33.55 | 39.89 / -1.61 / 13.89 / 853 / 26.54 | -13.98 / -16.27 / -2.70 / 723 / 28.39 |
| expanded16_alt_sigma_depth | 16 | 90.78 / -1.99 / 17.65 / 1353 / 40.11 | 41.61 / -1.60 / 14.08 / 914 / 28.36 | -15.53 / -17.87 / -2.90 / 779 / 30.52 |

## Holdout vs live10 baseline

- **Best pack:** `expanded16_flat`
- **Calibrated baseline:** net $39.89 / maxDD $-1.61 / fees $26.54 / fills 853
- **Calibrated best:** net $41.61 / maxDD $-1.60 / fees $28.36 / fills 914
- **Δ cal net / maxDD:** $+1.73 / $+0.01
- **Calibrated gate:** PASS — holdout net and maxDD beat baseline
- **live_like baseline:** $-13.98 / -16.27
- **live_like best:** $-15.53 / -17.87
- **live_like gate:** FAIL — holdout net and/or maxDD does not beat baseline
- **Live promote:** **NO LIVE PROMOTE (calibrated-only pass; live_like fails)**

## Sensitivity (maker_touch_p ∈ {0.5, 0.7, 0.9}, calibrated)

| pack | p | holdout net | maxDD | fills | fees | vs baseline gate |
|------|--:|------------:|------:|------:|-----:|:----------------:|
| expanded16_flat | 0.5 | 39.42 | -1.60 | 914 | 30.55 | Y |
| expanded16_flat | 0.7 | 41.61 | -1.60 | 914 | 28.36 | Y |
| expanded16_flat | 0.9 | 43.97 | -1.60 | 914 | 26.00 | Y |
| expanded16_group_tuned | 0.5 | 55.45 | -2.20 | 1403 | 46.67 | N |
| expanded16_group_tuned | 0.7 | 58.71 | -2.09 | 1403 | 43.41 | N |
| expanded16_group_tuned | 0.9 | 62.19 | -2.04 | 1403 | 39.93 | N |
| expanded16_alt_composite_depth | 0.5 | 39.42 | -1.60 | 914 | 30.55 | Y |
| expanded16_alt_composite_depth | 0.7 | 41.61 | -1.60 | 914 | 28.36 | Y |
| expanded16_alt_composite_depth | 0.9 | 43.97 | -1.60 | 914 | 26.00 | Y |
| live10_alt_composite_depth | 0.5 | 37.82 | -1.61 | 853 | 28.60 | N |
| live10_alt_composite_depth | 0.7 | 39.89 | -1.61 | 853 | 26.54 | N |
| live10_alt_composite_depth | 0.9 | 42.10 | -1.61 | 853 | 24.32 | N |

## LOO marginal (train, calibrated, on expanded+group pack)

| symbol | marginal_net | net_without |
|--------|-------------:|------------:|
| PF_LINKUSD | 0.12 | 91.40 |
| PF_XLMUSD | 0.37 | 91.15 |
| PF_AVAXUSD | 0.80 | 90.72 |
| PF_HYPEUSD | 0.90 | 90.62 |
| PF_XBTUSD | 1.06 | 90.45 |
| PF_UNIUSD | 1.13 | 90.39 |
| PF_BCHUSD | 1.37 | 90.15 |
| PF_ADAUSD | 1.63 | 89.89 |
| PF_DOGEUSD | 1.95 | 89.57 |
| PF_SUIUSD | 3.44 | 88.07 |
| PF_TAOUSD | 3.57 | 87.95 |
| PF_XMRUSD | 8.34 | 83.17 |
| PF_XRPUSD | 8.60 | 82.91 |
| PF_ETHUSD | 9.63 | 81.88 |
| PF_SOLUSD | 11.87 | 79.65 |
| PF_ZECUSD | 12.59 | 78.93 |

## Verdict

Best pack `expanded16_flat` under grouping `adv_tertiles`: calibrated holdout $41.61/-1.60 (Δnet $+1.73 vs live10 $39.89/-1.61); live_like $-15.53/-17.87 (Δnet $-1.55 vs $-13.98/-16.27). Calibrated gate alone is not enough: live_like fails → **NO LIVE PROMOTE** (research-only). Train-selected group depth collapsed to flat [0.01]×3; non-flat packs lost train net. Vol-scaled depth (k=8) improved live_like DD/net vs baseline but failed calibrated net. Composite/σ retunes also chose flat — same as expanded16_flat. Group flow_off+majors_15 lifts calibrated net but worsens maxDD and live_like → not promotable.

## Reproduce

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=/home/dev/dev/lab/stink-quoter \
  /home/dev/.venvs/dev/bin/python research/futures_group_regime.py
```

- JSON: [`out/futures_group_regime.json`](out/futures_group_regime.json)
- Equity NPZ: [`out/futures_group_regime_equity.npz`](out/futures_group_regime_equity.npz)
- Notebook: [`notebooks/futures_group_regime.ipynb`](notebooks/futures_group_regime.ipynb)

_Generated 2026-08-10T14:29:38.200309+00:00_
