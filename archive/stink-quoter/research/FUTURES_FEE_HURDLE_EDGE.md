# Futures fee hurdle: more edge, fewer trades

**Generated:** 2026-08-11T18:03:21.246378+00:00

## Verdict

**EXPLICIT FEE HURDLE ADDS VALUE**

On `entry_pack`, skip unless predicted gross edge is at least 14.2 bps; use 0.5× until 17.5 bps, then 1×. The thresholds include expected entry+5 bps exit fees, adverse reserve, and 1 bp safety.

Research/paper only. No live parameters, services, or deployment were changed.

## Cost model

Kraken tier-0 fees are 2 bps maker and 5 bps taker. Exits remain immediate reduce-only taker. Calibrated uses maker-on-touch p=0.7 then taker on trade-through; live_like delays one bar and fills touched entries, charging taker when crossed.

| profile | empirical maker/taker | expected RT fee | q25 adverse miss |
|---|---:|---:|---:|
| calibrated | 67.8% / 32.2% | 7.97 bps | 3.36 bps |
| live_like | 0.0% / 100.0% | 10.00 bps | 12.94 bps |

Deployable rule uses the harsher profile fee (10.00 bps), a 3.24 bps reserve, and 1.00 bp safety margin.

## Holdout scorecard

| case | profile | net | gross | fees | fee/gross | fills | avg net/trade | win | maxDD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | calibrated | 33.09 | 57.99 | 24.90 | 42.9% | 803 | 0.0412 | 84.6% | -1.90 |
| baseline | live_like | -10.82 | 17.14 | 27.95 | 163.1% | 714 | -0.0152 | 61.2% | -11.80 |
| best fee hurdle | calibrated | 32.54 | 43.26 | 10.72 | 24.8% | 428 | 0.0760 | 93.5% | -0.85 |
| best fee hurdle | live_like | 2.40 | 15.03 | 12.62 | 84.0% | 385 | 0.0062 | 70.6% | -3.34 |

## Comparison with EV cleaner

EV-clean reference `entry_pack_r5__skip_half__skip=-0.048__half=-0.015`: calibrated 26.63 / -1.31; live_like -1.09 / -2.91. Fee/gross was 37.4% calibrated and 106.9% live_like, versus 24.8% and 84.0% for the explicit hurdle.

The fee hurdle is economically distinct because it predicts gross edge and subtracts an explicit cost/reserve floor; however, similar rankings indicate the old net-EV cleaner already encoded much of the same fee information.

## Model and leakage controls

- Causal arm-time features only: depth, RV ratio, flow share/ratio/volume, drawdown, US session, side.
- Targets: gross PnL bps under current exit, MFE bps, and whether gross clears the explicit hurdle.
- Ridge regularization chosen on the final chronological 25% of train; all reported holdout stayed untouched.
- Diagnostics: `{"bin_baseline_mae_bps": 23.76956024262594, "clear_hurdle_brier": 0.2127055637555208, "clear_hurdle_rate": 0.675146771037182, "gross_ridge_mae_bps": 22.338672452923877, "mfe_ridge_mae_bps": 13.16498151586586, "validation_n": 511}`.

## Hurdle leaderboard (train-selected, holdout scored)

| substrate/rule | skip/full thresholds | cal net/DD/fills | ll net/DD/fills |
|---|---:|---:|---:|
| `entry_pack_h1.5_full2.0` | 20.9/27.5 bps | 17.53/-0.22/205 | 2.66/-1.51/208 |
| `entry_pack_h1.0_full1.25` | 14.2/17.5 bps | 32.54/-0.85/428 | 2.40/-3.34/385 |
| `entry_pack_h2.0_full2.5` | 27.5/34.1 bps | 9.12/-0.11/79 | 2.23/-0.38/90 |
| `entry_pack_h1.25_full1.5` | 17.5/20.9 bps | 25.83/-0.45/290 | 2.09/-2.68/288 |
| `baseline_h2.0_full2.5` | 26.3/32.6 bps | 10.00/-0.22/96 | 1.93/-1.08/94 |
| `baseline_h1.5_full2.0` | 20.0/26.3 bps | 16.36/-0.67/221 | 1.70/-2.28/197 |
| `baseline_h1.25_full1.5` | 16.8/20.0 bps | 21.92/-1.32/313 | 0.74/-2.12/268 |
| `baseline_h1.0_full1.25` | 13.7/16.8 bps | 26.22/-1.31/426 | 0.20/-2.55/379 |

## Live 15-trade counterfactual

All 15 actual closes: gross $0.113, fees $0.486, net $-0.373.

**Tiny-sample evidence:** 8/15 had enough arm telemetry; 2 of those passed. Sized counterfactual gross/fees/net = $0.020 / $0.055 / $-0.035. Missing-telemetry trades are unclassified, not assumed skipped.

| # | pair | score bps | action | actual gross/fees/net |
|---:|---|---:|---:|---:|
| 1 | PF_ADAUSD | n/a | unclassified | 0.108/0.040/0.068 |
| 2 | PF_ADAUSD | n/a | unclassified | -0.002/0.040/-0.042 |
| 3 | PF_TAOUSD | n/a | unclassified | -0.215/0.027/-0.242 |
| 4 | PF_TAOUSD | n/a | unclassified | 0.069/0.023/0.045 |
| 5 | PF_ZECUSD | n/a | unclassified | 0.167/0.026/0.142 |
| 6 | PF_SOLUSD | n/a | unclassified | 0.005/0.028/-0.023 |
| 7 | PF_ADAUSD | -19.1 | 0.0x | 0.002/0.040/-0.038 |
| 8 | PF_ADAUSD | -7.5 | 0.0x | -0.013/0.040/-0.053 |
| 9 | PF_ADAUSD | -52.1 | 0.0x | 0.059/0.039/0.019 |
| 10 | PF_LINKUSD | 41.1 | 1.0x | 0.092/0.028/0.064 |
| 11 | PF_LINKUSD | 12.1 | 0.0x | -0.110/0.027/-0.137 |
| 12 | PF_LINKUSD | 9.0 | 0.0x | 0.048/0.024/0.024 |
| 13 | PF_LINKUSD | n/a | unclassified | 0.044/0.049/-0.005 |
| 14 | PF_TAOUSD | 42.3 | 1.0x | -0.072/0.028/-0.100 |
| 15 | PF_TAOUSD | 7.5 | 0.0x | -0.070/0.028/-0.098 |

## Sensitivity and promotion

Maker-touch sensitivity p={0.5,0.7,0.9}: `{"0.5": {"avg_net_per_trade": 0.07387380625250574, "entry_maker_share": 0.4392523364485981, "fee_to_gross": 0.2692400925042036, "fees_usd": 11.648059991480439, "fills": 428, "funding_usd": 0.003324399982888193, "gross_pnl_usd": 43.262724667570005, "max_dd_usd": -0.863407302720133, "net_pnl_usd": 31.61798907607246, "status": "ok", "win_rate": 0.9228971962616822}, "0.7": {"avg_net_per_trade": 0.07603530970689798, "entry_maker_share": 0.677570093457944, "fee_to_gross": 0.24785624565709646, "fees_usd": 10.722936513000558, "fills": 428, "funding_usd": 0.003324399982888193, "gross_pnl_usd": 43.262724667570005, "max_dd_usd": -0.851407302720133, "net_pnl_usd": 32.54311255455234, "status": "ok", "win_rate": 0.9345794392523364}, "0.9": {"avg_net_per_trade": 0.07799643000174235, "entry_maker_share": 0.8808411214953271, "fee_to_gross": 0.22845479804502367, "fees_usd": 9.883577026807169, "fills": 428, "funding_usd": 0.003324399982888193, "gross_pnl_usd": 43.262724667570005, "max_dd_usd": -0.851407302720133, "net_pnl_usd": 33.382472040745725, "status": "ok", "win_rate": 0.9532710280373832}}`.

**Decision: PAPER CANDIDATE; NO LIVE PROMOTE**

Paper research only; no deploy/restart/live-param changes.
