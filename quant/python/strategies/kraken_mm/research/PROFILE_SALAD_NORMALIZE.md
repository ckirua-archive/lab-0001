# Profile salad normalize + bid/ask imbalance

**Verdict: FAIL** — winner=`G_imb_outers`

G_imb_outers failed to improve vs prior hygiene (Δflat=-1.971% Δfee=+0.0273); information did not translate

Extends prior ATR/volume-profile/Bayes (`ATR_VOLUME_PROFILE_BAYES.md`, HYGIENE-ONLY / `D_profile_tails`). Fee-adj still expected negative — do not oversell.

## Sizing freeze

- Equity reference: `$297.00`
- Lean clip: `0.0001` hard=`0.0029` soft=`0.00174` pos=`0.0029`

## Data

- `PF_XBTUSD`: kraken_futures:PF_XBTUSD n=2000
- `FF_XBTUSD_260925`: kraken_futures:FF_XBTUSD_260925 n=2000
- `FF_XBTUSD_261225`: kraken_futures:FF_XBTUSD_261225 n=2000
- `trades`: v3_history n=8000 + shadow n=183 merged=7712 (+ OHLC typical-price proxy in-sim)
- `books`: shadow L2 snaps n=116 symbol=PF_XBTUSD

## Raw vs normalized lift (holdout |corr| / AUC)

| Raw | Normalized | raw\|corr\| | norm\|corr\| | Δcorr | raw AUC | norm AUC | ΔAUC |
|-----|------------|------------:|------------:|------:|--------:|---------:|-----:|
| `atr_bps` | `atr_z_roll` | 0.005 | 0.043 | +0.038 | 0.510 | 0.525 | +0.014 |
| `dist_poc_bps` | `dist_poc_atr` | 0.019 | 0.040 | +0.022 | 0.527 | 0.528 | +0.001 |
| `dist_val_bps` | `dist_val_atr` | 0.015 | 0.036 | +0.021 | 0.522 | 0.517 | -0.005 |
| `atr_bps` | `atr_rank` | 0.005 | 0.019 | +0.014 | 0.510 | 0.512 | +0.002 |
| `atr_z` | `atr_z_roll` | 0.034 | 0.043 | +0.009 | 0.524 | 0.525 | +0.001 |
| `dist_vah_bps` | `dist_vah_atr` | 0.018 | 0.027 | +0.009 | 0.522 | 0.524 | +0.002 |
| `vol_pct_mid` | `vol_pct_z` | 0.090 | 0.094 | +0.004 | 0.548 | 0.548 | -0.000 |
| `vol_pct_mid` | `vol_pct_rank` | 0.090 | 0.065 | -0.025 | 0.548 | 0.539 | -0.009 |

## Feature ranking (raw + norm + imbalance)

| Rank | Feature | Family | |corr| | AUC | clears? | note |
|-----:|---------|--------|------:|----:|:-------:|------|
| 1 | `vol_pct_z` | normalized | 0.094 | 0.548 | Y | higher→more toxic |
| 2 | `vol_pct_mid` | raw | 0.090 | 0.548 | Y | higher→more toxic |
| 3 | `in_lvn` | raw | 0.068 | 0.519 | Y | higher→less toxic |
| 4 | `vol_pct_rank` | normalized | 0.065 | 0.539 | Y | higher→more toxic |
| 5 | `trade_imb` | imbalance | 0.051 | 0.509 | Y | higher→more toxic |
| 6 | `log1p_n_trades` | normalized | 0.052 | 0.523 | N | higher→more toxic |
| 7 | `inv_prog` | raw | 0.048 | 0.514 | N | higher→less toxic |
| 8 | `atr_z_roll` | normalized | 0.043 | 0.525 | N | higher→more toxic |
| 9 | `dist_poc_atr` | normalized | 0.040 | 0.528 | N | higher→more toxic |
| 10 | `imb_val` | imbalance | 0.038 | 0.503 | N | higher→less toxic |
| 11 | `dist_val_atr` | normalized | 0.036 | 0.517 | N | higher→more toxic |
| 12 | `imb_cum` | imbalance | 0.035 | 0.509 | N | higher→more toxic |
| 13 | `atr_z` | raw | 0.034 | 0.524 | N | higher→more toxic |
| 14 | `dist_vah_atr` | normalized | 0.027 | 0.524 | N | higher→more toxic |
| 15 | `atr_rank` | normalized | 0.019 | 0.512 | N | higher→more toxic |
| 16 | `dist_poc_bps` | raw | 0.019 | 0.527 | N | higher→more toxic |
| 17 | `dist_vah_bps` | raw | 0.018 | 0.522 | N | higher→more toxic |
| 18 | `dist_val_bps` | raw | 0.015 | 0.522 | N | higher→more toxic |

## Ridge-logit salad stack

- status: `ok`
- holdout AUC: `0.5`
- holdout corr: `None`
- clears signal bar: `False`
- keys: `vol_pct_z, vol_pct_mid, in_lvn, vol_pct_rank, trade_imb`

## Arm table vs prior D_profile_tails

- Prior D_profile_tails: flat=37.18% max|net|=0.000266667 tox=51.2% fee_eq=-0.8369
- Winner vs `D_profile_tails`: Δflat=-1.971% Δmax|net|=+0 Δtox=-0.211% Δfee_eq=+0.0273

| Arm | Time flat | max\|net\| | Toxic fill% | MO 5s | Fee-adj eq | Hard |
|-----|----------:|-----------:|------------:|------:|-----------:|-----:|
| A_hygiene_base | 31.54% | 0.000433333 | 50.7% | -1.05 | -0.8343 | 0 |
| D_profile_tails | 37.29% | 0.000266667 | 51.5% | -1.12 | -0.8560 | 0 |
| G_imb_outers | 35.32% | 0.000266667 | 51.7% | -1.02 | -0.8286 | 0 |
| H_imb_toxic | 31.54% | 0.000433333 | 50.7% | -1.05 | -0.8343 | 0 |
| J_salad_combo | 35.32% | 0.000266667 | 51.7% | -1.02 | -0.8286 | 0 |

## Promote recommendation

- Verdict: **FAIL**
- FAIL: keep prior hygiene documentation; salad normalize / imbalance overlays stay default OFF; no paper soak / LIVE.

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
KRAKEN_MM_ATR_WIDTH=0
KRAKEN_MM_VOLUME_NODE_OUTERS=0
KRAKEN_MM_PROFILE_TAIL_OUTERS=0
KRAKEN_MM_BAYES_TOXIC_GATE=0
KRAKEN_MM_IMBALANCE_OUTERS=0
KRAKEN_MM_IMBALANCE_TOXIC=0
KRAKEN_MM_NORM_ATR_WIDTH=0
KRAKEN_MM_EARLY_SOFT_FRAC=0.5
KRAKEN_MM_WICK_STINK=0
```

- LIVE drop-in changed: **False**
- Paper soak: **OFF**

## Artifacts

- `research/out/profile_salad_normalize_summary.json`
- `research/out/profile_salad_normalize_summary.png`
- `notebooks/kraken_profile_salad_normalize.ipynb`

