# Inventory MM signal research — HMA / VWAP / momentum

Generated: `2026-08-19T17:53:13.815544+00:00` · elapsed 31.8s

## MVP symbols

`PF_XBTUSD`, `PF_ETHUSD`, `PF_HYPEUSD`

## Holdout window

- `2026-02-15` → `2026-04-01`

## Feature definitions

| Feature | Formula | Periods |
|---------|---------|---------|
| flow_ema | EMA((buy_vol−sell_vol)/tot, span=20) | 1m bars |
| hma_slope_bps | (HMA[i]−HMA[i−lb])/HMA[i−lb]×1e4/lb | HMA period=20, lb=3 |
| vwap_dev_bps | (close−VWAP)/VWAP×1e4 | rolling VWAP window=60 |
| mtf_hma | avg normalized HMA slope on [15, 60] resampled closes | HTF → 1m ff fill |
| toxicity | composite Binance UM score | gate at 0.75 |

Normalization: HMA slope ÷ 2.0 bps → [-1,1]; VWAP dev inverted ÷ 20.0 bps → [-1,1].

## Signal → target mapping

`generate_inventory_targets` uses `flow_ema` as the momentum channel (`use_flow_quotes=True`, thresh=0.05). Research variants **override** `flow_ema` only; OFIF/MTF/toxicity skip unchanged.

| Strategy | flow_ema override |
|----------|-------------------|
| `flow_ema_baseline` | EMA(buy−sell)/vol, span=20 — production flow channel |
| `hma_slope_confirm` | Option A: flow × |HMA slope| when signs agree, else 0 |
| `vwap_dev_skew` | Option B: −VWAP deviation only (mean-revert skew) |
| `hma_trigger_replace` | HMA slope (1m) replaces flow entirely |
| `combo_flow_hma_5050` | 0.5×flow + 0.5×HMA slope (trend blend) |
| `regime_vwap_switch` | |vwap_dev|<10bps → VWAP skew; else flow trend |
| `mtf_hma` | Avg HMA slope on 15m+60m resampled bars → 1m |
| `toxicity_gated_momentum` | flow × (1 − tox/0.75); zero when tox≥0.75 |

## Results — portfolio (sum MVP trio, ranked by live_like net)

| Rank | Strategy | cal net | ll net | ll max_dd | ll fills | ll turnover | ll avg |inv| | vs baseline | Rec |
|------|----------|---------|--------|-----------|----------|-------------|---------------|-------------|-----|
| 1 | `vwap_dev_skew` | -25.64 | -22.37 | 22.46 | 17053 | 33984 | 1.00 | +0.97 | needs_more_data |
| 2 | `mtf_hma` | -25.29 | -22.41 | 22.52 | 17127 | 33515 | 0.97 | +0.93 | needs_more_data |
| 3 | `toxicity_gated_momentum` | -26.54 | -23.22 | 23.29 | 17260 | 34194 | 0.99 | +0.12 | needs_more_data |
| 4 | `flow_ema_baseline` | -26.60 | -23.34 | 23.41 | 17314 | 34379 | 0.99 | +0.00 | needs_more_data |
| 5 | `regime_vwap_switch` | -26.66 | -23.53 | 23.62 | 17384 | 34685 | 1.00 | -0.20 | needs_more_data |
| 6 | `hma_slope_confirm` | -26.65 | -23.72 | 23.75 | 17289 | 33491 | 0.96 | -0.38 | needs_more_data |
| 7 | `hma_trigger_replace` | -27.52 | -24.48 | 24.53 | 17523 | 35121 | 1.00 | -1.14 | reject |
| 8 | `combo_flow_hma_5050` | -27.58 | -24.58 | 24.60 | 17458 | 34959 | 1.00 | -1.24 | reject |

## Per-pair holdout (live_like)

| Strategy | Pair | net | max_dd | fills | turnover | avg |inv| |
|----------|------|-----|--------|-------|----------|-------------|
| `mtf_hma` | PF_XBTUSD | -3.03 | 3.04 | 5042 | 9218 | 0.90 |
| `hma_slope_confirm` | PF_XBTUSD | -3.13 | 3.14 | 4955 | 8880 | 0.87 |
| `hma_trigger_replace` | PF_XBTUSD | -3.30 | 3.35 | 5090 | 9721 | 0.96 |
| `toxicity_gated_momentum` | PF_XBTUSD | -3.33 | 3.34 | 5079 | 9529 | 0.94 |
| `flow_ema_baseline` | PF_XBTUSD | -3.35 | 3.36 | 5125 | 9652 | 0.94 |
| `vwap_dev_skew` | PF_XBTUSD | -3.41 | 3.43 | 5148 | 9783 | 0.96 |
| `combo_flow_hma_5050` | PF_XBTUSD | -3.43 | 3.45 | 5098 | 9734 | 0.96 |
| `regime_vwap_switch` | PF_XBTUSD | -3.54 | 3.55 | 5162 | 9850 | 0.96 |
| `mtf_hma` | PF_ETHUSD | -4.98 | 5.01 | 6590 | 12707 | 0.95 |
| `hma_slope_confirm` | PF_ETHUSD | -5.35 | 5.38 | 6627 | 12574 | 0.94 |
| `toxicity_gated_momentum` | PF_ETHUSD | -5.51 | 5.52 | 6723 | 13153 | 0.97 |
| `flow_ema_baseline` | PF_ETHUSD | -5.54 | 5.54 | 6721 | 13193 | 0.98 |
| `vwap_dev_skew` | PF_ETHUSD | -5.56 | 5.56 | 6668 | 13156 | 0.98 |
| `hma_trigger_replace` | PF_ETHUSD | -5.63 | 5.63 | 6637 | 13175 | 0.99 |
| `combo_flow_hma_5050` | PF_ETHUSD | -5.66 | 5.67 | 6594 | 13063 | 0.99 |
| `regime_vwap_switch` | PF_ETHUSD | -5.71 | 5.71 | 6752 | 13297 | 0.98 |
| `vwap_dev_skew` | PF_HYPEUSD | -13.39 | 13.46 | 5237 | 11046 | 1.05 |
| `regime_vwap_switch` | PF_HYPEUSD | -14.29 | 14.36 | 5470 | 11537 | 1.05 |
| `toxicity_gated_momentum` | PF_HYPEUSD | -14.37 | 14.44 | 5458 | 11512 | 1.05 |
| `mtf_hma` | PF_HYPEUSD | -14.40 | 14.47 | 5495 | 11590 | 1.05 |
| `flow_ema_baseline` | PF_HYPEUSD | -14.45 | 14.51 | 5468 | 11533 | 1.05 |
| `hma_slope_confirm` | PF_HYPEUSD | -15.23 | 15.23 | 5707 | 12037 | 1.05 |
| `combo_flow_hma_5050` | PF_HYPEUSD | -15.48 | 15.48 | 5766 | 12162 | 1.05 |
| `hma_trigger_replace` | PF_HYPEUSD | -15.55 | 15.55 | 5796 | 12225 | 1.05 |

## Recommendation summary

- **Baseline** (`flow_ema_baseline`) live_like portfolio net: **-23.34** USD
- **Best:** `vwap_dev_skew` net **-22.37** → **needs_more_data**
- **Worst:** `combo_flow_hma_5050` net **-24.58** → **reject**
- **Next step:** shadow-log top variant alongside baseline for ≥30d; do not change live runner until dual-pass holdout + shadow agree.
