# Futures more instruments

**Scope:** expand beyond live `DEFAULT_LIVE_PF` (10 names). Offline sim only — no live deploy / systemd / pairs changes.

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Params:** `futures_live_params` — equity $100, max_pos=1, trail +8/−4, **exit_horizon_m=30**, LVN depth [0.01, 0.03]
- **Primary fill profile:** `calibrated` (also `live_like` stress)
- **Selection rule (train only):** calibrated train solo net >= 0.25, exclude prior_avoid, prefer prior_paper, cap=6

## Discovery

Liquid PF_ extras (not in live, not hard-skipped): **18** names.

- Prior paper shortlist: PF_BCHUSD, PF_UNIUSD, PF_DOGEUSD, PF_AVAXUSD, PF_NEARUSD
- Prior avoid (solo only, never auto-add): PF_ONDOUSD, PF_PEPEUSD
- Hard skip: PF_FARTCOINUSD
- Loaded candidates: PF_BCHUSD, PF_UNIUSD, PF_DOGEUSD, PF_AVAXUSD, PF_NEARUSD, PF_PUMPUSD, PF_XMRUSD, PF_XLMUSD, PF_WLDUSD, PF_ONDOUSD, PF_ENAUSD, PF_ARBUSD, PF_ALGOUSD, PF_BNBUSD, PF_AAVEUSD, PF_DOTUSD, PF_CRVUSD
- Failed / thin loads: PF_PEPEUSD (no_profile_limits)

## Selected adds

**Added to expanded book:** `PF_DOGEUSD`, `PF_AVAXUSD`, `PF_UNIUSD`, `PF_BCHUSD`, `PF_XMRUSD`, `PF_XLMUSD`

| symbol | train net | train fills | prior paper |
|--------|----------:|------------:|:-----------:|
| PF_DOGEUSD | 6.49 | 100 | Y |
| PF_AVAXUSD | 2.63 | 34 | Y |
| PF_UNIUSD | 2.12 | 17 | Y |
| PF_BCHUSD | 1.25 | 19 | Y |
| PF_XMRUSD | 9.86 | 142 |  |
| PF_XLMUSD | 1.19 | 13 |  |
| PF_PUMPUSD | 0.89 | 11 |  |
| PF_BNBUSD | 0.81 | 19 |  |
| PF_DOTUSD | 0.67 | 12 |  |
| PF_CRVUSD | 0.63 | 6 |  |
| PF_AAVEUSD | 0.38 | 8 |  |
| PF_ALGOUSD | 0.22 | 1 |  |

## Solo (calibrated)

| symbol | train net / maxDD / fills / fees | holdout net / maxDD / fills / fees | live_like holdout net |
|--------|----------------------------------|------------------------------------|----------------------:|
| PF_XBTUSD *(live)* | 5.35 / -0.67 / 90 / 2.57 | 1.39 / -0.57 / 40 / 1.19 | -0.35 |
| PF_ETHUSD *(live)* | 18.59 / -0.60 / 271 / 7.96 | 6.36 / -0.84 / 173 / 5.38 | -3.86 |
| PF_SOLUSD *(live)* | 19.73 / -0.42 / 243 / 7.25 | 6.18 / -1.05 / 167 / 5.19 | -4.03 |
| PF_XRPUSD *(live)* | 16.47 / -1.26 / 215 / 6.26 | 3.10 / -1.61 / 90 / 2.79 | -1.93 |
| PF_ADAUSD *(live)* | 4.67 / -1.11 / 80 / 2.39 | 1.22 / -1.30 / 50 / 1.55 | -4.67 |
| PF_LINKUSD *(live)* | 3.95 / -0.71 / 44 / 1.29 | 0.25 / -0.69 / 22 / 0.68 | -1.05 |
| PF_ZECUSD *(live)* | 16.05 / -0.91 / 236 / 7.35 | 6.78 / -1.10 / 122 / 3.91 | -6.50 |
| PF_TAOUSD *(live)* | 5.69 / -0.26 / 54 / 1.68 | 14.92 / -0.74 / 211 / 6.74 | 0.05 |
| PF_SUIUSD *(live)* | 8.35 / -1.23 / 141 / 4.27 | 3.31 / -0.67 / 83 / 2.57 | -2.10 |
| PF_HYPEUSD *(live)* | 1.35 / -0.95 / 37 / 1.08 | 2.88 / -0.33 / 49 / 1.53 | -3.57 |
| PF_BCHUSD | 1.25 / -0.19 / 19 / 0.57 | 2.45 / -0.13 / 17 / 0.54 | 1.51 |
| PF_UNIUSD | 2.12 / -0.28 / 17 / 0.50 | 0.42 / -0.05 / 6 / 0.18 | -0.20 |
| PF_DOGEUSD | 6.49 / -0.68 / 100 / 3.02 | 3.03 / -0.47 / 86 / 2.61 | -0.36 |
| PF_AVAXUSD | 2.63 / -0.55 / 34 / 1.02 | 0.01 / -0.56 / 10 / 0.33 | -0.40 |
| PF_NEARUSD | 0.00 / 0.00 / 0 / 0.00 | 1.33 / -0.47 / 26 / 0.78 | 0.37 |
| PF_PUMPUSD | 0.89 / -0.06 / 11 / 0.34 | 0.30 / -0.06 / 3 / 0.08 | -0.84 |
| PF_XMRUSD | 9.86 / -1.69 / 142 / 4.36 | 0.46 / -0.25 / 12 / 0.40 | -0.01 |
| PF_XLMUSD | 1.19 / -0.06 / 13 / 0.38 | 0.93 / -0.06 / 14 / 0.45 | -1.14 |
| PF_WLDUSD | 0.00 / 0.00 / 0 / 0.00 | 0.22 / 0.00 / 2 / 0.05 | 0.19 |
| PF_ONDOUSD | 1.53 / -0.13 / 7 / 0.19 | 0.58 / -0.09 / 6 / 0.19 | -1.33 |
| PF_ENAUSD | 0.00 / 0.00 / 0 / 0.00 | 0.31 / -0.04 / 2 / 0.05 | -0.02 |
| PF_ARBUSD | 0.00 / 0.00 / 0 / 0.00 | 0.00 / 0.00 / 0 / 0.00 | 0.00 |
| PF_ALGOUSD | 0.22 / -0.00 / 1 / 0.02 | 0.12 / -0.31 / 2 / 0.06 | -0.23 |
| PF_BNBUSD | 0.81 / -0.15 / 19 / 0.55 | 0.09 / -0.02 / 3 / 0.08 | -0.05 |
| PF_AAVEUSD | 0.38 / -0.34 / 8 / 0.24 | 0.16 / -0.08 / 7 / 0.21 | -1.09 |
| PF_DOTUSD | 0.67 / -0.09 / 12 / 0.38 | 0.64 / -0.80 / 27 / 0.80 | -1.93 |
| PF_CRVUSD | 0.63 / -0.11 / 6 / 0.16 | 0.60 / -0.18 / 10 / 0.32 | -0.31 |

## Book comparison

Cells: `net / maxDD / sharpe / fills / fees` under calibrated.

| book | n | train | holdout | live_like holdout net/DD |
|------|--:|-------|---------|--------------------------|
| live_baseline | 10 | 76.22 / -1.28 / 17.05 / 1133 / 33.55 | 39.89 / -1.61 / 13.89 / 853 / 26.54 | -13.98 / -16.27 |
| expanded | 16 | 90.78 / -1.99 / 17.65 / 1353 / 40.11 | 41.61 / -1.60 / 14.08 / 914 / 28.36 | -15.53 / -17.87 |
| top_8_train_solo | 8 | 82.79 / -2.03 / 17.52 / 1193 / 35.33 | 37.55 / -1.61 / 13.54 / 800 / 24.97 | -8.62 / -11.74 |
| top_12_train_solo | 12 | 86.40 / -1.99 / 17.60 / 1294 / 38.61 | 37.81 / -1.60 / 13.02 / 861 / 26.80 | -11.59 / -14.09 |
| top_14_train_solo | 14 | 88.12 / -1.99 / 17.26 / 1304 / 38.69 | 38.62 / -1.61 / 13.17 / 871 / 27.11 | -12.38 / -14.95 |

## Holdout vs baseline (calibrated)

- **Baseline (live 10) holdout net:** $39.89 (maxDD $-1.61, fees $26.54, fills 853)
- **Expanded holdout net:** $41.61 (maxDD $-1.60, fees $28.36, fills 914)
- **Δ net / maxDD / fees:** $+1.73 / $+0.01 / $+1.82
- **Adds:** PF_DOGEUSD, PF_AVAXUSD, PF_UNIUSD, PF_BCHUSD, PF_XMRUSD, PF_XLMUSD
- **Promotion gate:** PASS — holdout net and maxDD beat baseline

## LOO marginal (expanded book, train, calibrated)

| symbol | marginal_net | net_without |
|--------|-------------:|------------:|
| PF_ZECUSD | 12.91 | 77.86 |
| PF_SOLUSD | 11.94 | 78.83 |
| PF_ETHUSD | 9.80 | 80.98 |
| PF_XRPUSD | 8.81 | 81.96 |
| PF_XMRUSD | 8.48 | 82.30 |
| PF_SUIUSD | 3.35 | 87.43 |
| PF_TAOUSD | 2.70 | 88.08 |
| PF_DOGEUSD | 1.95 | 88.82 |
| PF_ADAUSD | 1.89 | 88.89 |
| PF_UNIUSD | 1.72 | 89.06 |
| PF_XBTUSD | 1.49 | 89.29 |
| PF_BCHUSD | 1.15 | 89.62 |
| PF_HYPEUSD | 1.10 | 89.68 |
| PF_AVAXUSD | 1.08 | 89.69 |
| PF_XLMUSD | 0.38 | 90.39 |
| PF_LINKUSD | 0.24 | 90.53 |

## Interpretation

Expanded book (+PF_DOGEUSD, PF_AVAXUSD, PF_UNIUSD, PF_BCHUSD, PF_XMRUSD, PF_XLMUSD) improves calibrated holdout net by $1.73 vs live-10 and barely improves maxDD — sim gate passes, but do **not** change live pairs without paper soak. Under `live_like` stress, expanded is worse ($-15.53 vs baseline $-13.98); treat calibrated gate as necessary but not sufficient. Top-N-by-train-solo books underperform live-10 on holdout (top8 $37.55) — do not trim live majors for candidate churn.

## Reproduce

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=/home/dev/dev/lab/stink-quoter \
  /home/dev/.venvs/dev/bin/python research/futures_more_instruments.py
```

- JSON: [`out/futures_more_instruments.json`](out/futures_more_instruments.json)
- Equity NPZ: [`out/futures_more_instruments_equity.npz`](out/futures_more_instruments_equity.npz)
- Notebook: [`notebooks/futures_more_instruments.ipynb`](notebooks/futures_more_instruments.ipynb)

_Generated 2026-08-10T14:02:05.466374+00:00_
