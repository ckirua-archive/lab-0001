# ATR / volume-profile / Bayesian toxic overlay

**Verdict: HYGIENE-ONLY** — winner=`D_profile_tails` — label=`HYGIENE-ONLY`

D_profile_tails improves inventory hygiene vs A_hygiene_base but fee-adj still -0.8369 (baseline -0.8301) — NOT edge; do not promote as P&L

## Philosophy

Lots of small quotes that follow mid; no need to be in a trade; inventory must not go toxic. Overlay on hygiene `D_dense_toxic` baseline. Fee-negative arms are **not** edge — label HYGIENE-ONLY honestly.

## Sizing freeze

- Equity reference: `$297.00`
- Lean clip: `0.0001` hard=`0.0029` soft=`0.00174` pos=`0.0029`
- early_soft_frac=`0.5` base_mid_follow_bps=`3.0`

## Data

- `PF_XBTUSD`: kraken_futures:PF_XBTUSD n=2000
- `FF_XBTUSD_260925`: kraken_futures:FF_XBTUSD_260925 n=2000
- `FF_XBTUSD_261225`: kraken_futures:FF_XBTUSD_261225 n=2000
- `trades`: v3_history n=10000 + shadow n=7347 merged=9927 (+ OHLC typical-price proxy in-sim)

## Feature ranking (holdout |corr| vs adverse 5s markout)

| Rank | Feature | |corr| | corr | train Δ | n | note |
|-----:|---------|-------:|-----:|-------:|--:|------|
| 1 | `vol_pct_mid` | 0.071 | +0.071 | +0.007 | 1319 | higher→more toxic |
| 2 | `inv_prog` | 0.061 | -0.061 | +0.001 | 1319 | higher→less toxic |
| 3 | `in_lvn` | 0.046 | -0.046 | -0.044 | 1319 | higher→less toxic |
| 4 | `dist_vah_bps` | 0.020 | +0.020 | -3.812 | 1319 | higher→more toxic |
| 5 | `atr_z` | 0.017 | +0.017 | -0.017 | 1319 | higher→more toxic |
| 6 | `dist_poc_bps` | 0.010 | +0.010 | -6.933 | 1319 | higher→more toxic |
| 7 | `atr_bps` | 0.007 | +0.007 | -0.278 | 1319 | higher→more toxic |
| 8 | `dist_val_bps` | 0.005 | +0.005 | -0.058 | 1319 | higher→more toxic |
| 9 | `in_va` | 0.002 | +0.002 | -0.076 | 1319 | higher→more toxic |
| 10 | `yz_bps` | 0.001 | -0.001 | -0.835 | 1319 | higher→less toxic |
| 11 | `park_bps` | 0.000 | -0.000 | -0.597 | 1319 | higher→less toxic |

## Arm table (mean across windows) — hygiene primary

| Arm | Time flat | max\|net\| | Toxic fill% | MO 5s | Coverage | Fee-adj eq | Hard |
|-----|----------:|-----------:|------------:|------:|---------:|-----------:|-----:|
| A_hygiene_base | 31.48% | 0.000433333 | 50.5% | -1.09 | 2.15 | -0.8301 | 0 |
| B_atr_adaptive | 32.23% | 0.000433333 | 51.6% | -1.21 | 2.13 | -0.8907 | 0 |
| C_volume_nodes | 34.89% | 0.0003 | 51.2% | -0.88 | 2.17 | -0.8524 | 0 |
| D_profile_tails | 37.18% | 0.000266667 | 51.2% | -1.07 | 2.19 | -0.8369 | 0 |
| E_bayes_toxic | 31.48% | 0.000433333 | 50.5% | -1.09 | 2.15 | -0.8301 | 0 |
| F_best_combo | 37.18% | 0.000266667 | 51.2% | -1.07 | 2.19 | -0.8369 | 0 |

## What improves what

- **B_atr_adaptive**: Δflat=+0.746% Δmax|net|=+0 Δtox=-1.101% Δfee_eq=-0.0606 — A + ATR width / mid-follow / caution
- **C_volume_nodes**: Δflat=+3.407% Δmax|net|=+0.000133333 Δtox=-0.710% Δfee_eq=-0.0223 — A + HVN outer anchors; LVN skip
- **D_profile_tails**: Δflat=+5.699% Δmax|net|=+0.000166667 Δtox=-0.723% Δfee_eq=-0.0068 — A + VAH/VAL outer anchors
- **E_bayes_toxic**: Δflat=+0.000% Δmax|net|=+0 Δtox=+0.000% Δfee_eq=+0.0000 — A + Beta-Binomial toxic gate
- **F_best_combo**: Δflat=+5.699% Δmax|net|=+0.000166667 Δtox=-0.723% Δfee_eq=-0.0068 — A + C_volume_nodes,D_profile_tails
- **F_best_combo** parts: C_volume_nodes, D_profile_tails

## Kill / caution flags

- none

## Auto-research MM papers overlap (do not re-fail known losers)

- **MLOFI / Cont–Kolm OF** (`Market_Impact_…_MLOFI`): overlaps Bayesian bucket `ofi_sign` slot + orderflow shadow features — keep as toxicity feature, **not** placement (OB1b FAIL). This battery does not re-run MLOFI placement.
- **Aït-Sahalia inventory withdraw**: same spirit as rule/Bayes toxic gate + ATR caution — already covered by hygiene `TOXIC_INV_WITHDRAW`; Bayes is the soft probabilistic sibling.
- **Volume clock (Easley)**: VBP / HVN lookbacks are chrono-rolling here; equal-volume clock is a future tweak, not required to kill vibes on this tape.
- **Liquidity stink HVN/gap** (`KRAKEN_LIQUIDITY_STINK.md`): CONDITIONAL / sparse fills — volume-node + profile-tail arms reuse that geometry on the lean grid; do not claim new edge from the old sparse wick PASS.
- **RV widen / OB1b / naked POC / Cartea OLS**: known losers or parked — not reopened.
- **Trend fair Bayes (Normal–Normal VWAP)**: different conjugate (fair mid), not inventory toxicity; leave `KRAKEN_MM_TREND_FAIR=0`.

## Promote recommendation

- Verdict: **HYGIENE-ONLY**
- HYGIENE-ONLY: inventory metrics improve but fee-adj still negative — do NOT call this edge. Leave LIVE alone; keep paper soak OFF unless operator wants hygiene-only shadow. Knobs documented default OFF.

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
KRAKEN_MM_EARLY_SOFT_FRAC=0.5
KRAKEN_MM_WICK_STINK=0
```

- LIVE drop-in changed: **False**
- Paper soak: **OFF**

## Artifacts

- `research/out/atr_volume_profile_bayes_summary.json`
- `research/out/atr_volume_profile_bayes_summary.png`
- `notebooks/kraken_atr_volume_profile_bayes.ipynb`

