# Futures trail autopsy (live trades)

**Scope:** path reconstruction on closed live PF_ trades — trail vs timeout-only / looser trail / +N minutes. Research only; **no live promote**.

**Generated:** unix 1786462888 (0.1s)
**Ledger:** `logs/futures_trades.jsonl` — **N=15** closed
**Live trail:** +8/−4 bps, timeout 30m

## Exit mix

| reason | n | sum net |
|--------|--:|--------:|
| timeout | 3 | -0.3361 |
| trail | 12 | -0.0369 |
| **all** | **15** | **-0.3730** |

- Maker entry: 9 / 15 (64%)
- Arm telemetry (`arm_ts`): 8 trades
- `time_to_fill_s` samples: 8 (median 10.5s)

## Trail verdict

- Trail exits with full +30m forward: **saved=3**, **killed=2**, neutral=1, partial/pending=4
- Trail-only Σ actual 0.2139 vs Σ@30m 0.0704 → Δ **0.1435** (trail helps vs timeout-only)
- All-trade counterfactual sums: live -0.3730 | sim+8/−4 -0.2608 | +12/−6 -0.6235 | +16/−8 -0.6891 | no-trail@30m -0.4091

**Headline:** Trail **net saving losses** on full-forward sample (saved 3 vs killed 2; ΣΔ vs@30m 0.1435).

## Per-trade table

| # | pair | side | exit | hold_s | net | MFE_bps | MAE_bps | @5m | @15m | @30m | Δ vs30m | verdict |
|--:|------|------|------|-------:|----:|--------:|--------:|-----:|------:|------:|--------:|---------|
| 1 | PF_ADAUSD | long | trail | 494 | 0.0681 | 38.2 | 0.0 | 0.0801 | -0.0019 | -0.0059 | 0.0740 | trail_saved |
| 2 | PF_ADAUSD | long | timeout | 924 | -0.0418 | 9.1 | -30.8 | -0.1178 | -0.0398 | 0.1122 | -0.1540 | timeout_left_money |
| 3 | PF_TAOUSD | short | timeout | 922 | -0.2418 | -8.8 | -115.0 | -0.0784 | -0.2342 | -0.6788 | 0.4370 | timeout_saved |
| 4 | PF_TAOUSD | short | trail | 108 | 0.0454 | 29.6 | -15.3 | 0.1222 | 0.0006 | 0.4054 | -0.3600 | trail_killed |
| 5 | PF_ZECUSD | short | trail | 42 | 0.1415 | 85.1 | 27.1 | 0.1709 | 0.1597 | 0.1989 | -0.0574 | trail_killed |
| 6 | PF_SOLUSD | long | trail | 271 | -0.0226 | 9.0 | -1.3 | -0.0430 | -0.1858 | -0.3184 | 0.2958 | trail_saved |
| 7 | PF_ADAUSD | long | trail | 72 | -0.0377 | 9.0 | -34.8 | -0.0965 | -0.0671 | -0.0293 | -0.0084 | trail_neutral |
| 8 | PF_ADAUSD | long | timeout | 1803 | -0.0526 | 9.0 | -29.0 | -0.1364 | -0.0671 | -0.0524 | -0.0002 | timeout_left_money |
| 9 | PF_ADAUSD | long | trail | 99 | 0.0193 | 19.2 | 1.1 | -0.0794 | -0.0332 | -0.1802 | 0.1995 | trail_saved |
| 10 | PF_LINKUSD | short | trail | 12 | 0.0641 | 10.4 | -54.2 | -0.0969 | — | — | — | trail_saved_partial_fwd |
| 11 | PF_LINKUSD | short | trail | 15 | -0.1367 | 10.4 | -54.2 | — | — | — | — | trail_fwd_pending |
| 12 | PF_LINKUSD | short | trail | 38 | 0.0237 | 23.0 | -6.9 | — | — | — | — | trail_fwd_pending |
| 13 | PF_LINKUSD | short | trail | 30 | -0.0047 | 23.0 | 9.2 | — | — | — | — | trail_fwd_pending |
| 14 | PF_TAOUSD | long | trail | 3 | -0.0996 | — | — | — | — | — | — | None |
| 15 | PF_TAOUSD | long | trail | 15 | -0.0976 | — | — | — | — | — | — | None |

Notes: PnL@+N uses bar close (fees≈actual round-trip). Recent LINK rows may lack full +30m/+60m forward until bars accumulate (`fwd_complete_30=false`).

### Short notes

- **#1 PF_ADAUSD trail** net=0.0681: trail **saved** vs holding to 30m (Δ=0.0740); MAE 0.0bps.
- **#2 PF_ADAUSD timeout** net=-0.0418: timeout; @45/60m 0.1362/0.2182 vs actual -0.0418 → timeout_left_money.
- **#3 PF_TAOUSD timeout** net=-0.2418: timeout; @45/60m -0.5534/-0.9980 vs actual -0.2418 → timeout_saved.
- **#4 PF_TAOUSD trail** net=0.0454: trail **killed** vs 30m hold (Δ=-0.3600); MFE 29.6bps left on table vs captured gross 0.0688.
- **#5 PF_ZECUSD trail** net=0.1415: trail **killed** vs 30m hold (Δ=-0.0574); MFE 85.1bps left on table vs captured gross 0.1673.
- **#6 PF_SOLUSD trail** net=-0.0226: trail **saved** vs holding to 30m (Δ=0.2958); MAE -1.3bps.
- **#7 PF_ADAUSD trail** net=-0.0377: trail ≈ timeout@30m (Δ=-0.0084).
- **#8 PF_ADAUSD timeout** net=-0.0526: timeout; @45/60m -0.0125/0.0043 vs actual -0.0526 → timeout_left_money.
- **#9 PF_ADAUSD trail** net=0.0193: trail **saved** vs holding to 30m (Δ=0.1995); MAE 1.1bps.
- **#10 PF_LINKUSD trail** net=0.0641: trail exit; forward path incomplete (bars_after=4.7m). MFE 10.4bps / MAE -54.2bps.
- **#11 PF_LINKUSD trail** net=-0.1367: trail exit; forward path incomplete (bars_after=4.1m). MFE 10.4bps / MAE -54.2bps.
- **#12 PF_LINKUSD trail** net=0.0237: trail exit; forward path incomplete (bars_after=1.1m). MFE 23.0bps / MAE -6.9bps.
- **#13 PF_LINKUSD trail** net=-0.0047: trail exit; forward path incomplete (bars_after=0.5m). MFE 23.0bps / MAE 9.2bps.
- **#14 PF_TAOUSD trail** net=-0.0996: trail exit; forward path incomplete (bars_after=—m). MFE —bps / MAE —bps.
- **#15 PF_TAOUSD trail** net=-0.0976: trail exit; forward path incomplete (bars_after=—m). MFE —bps / MAE —bps.

## Fill calibration (N vs prior)

- N=15 vs `MIN_FILLS_FOR_FIT=30` → **still prior**
- Empiric maker share: 64.3% (maker=9, taker=5)

| knob | before | after |
|------|-------:|------:|
| maker_touch_p | 0.7 | 0.7 |
| taker_cross_p | 1.0 | 1.0 |
| arm_delay_bars | 0 | 0 |

N=15 < 30: conservative priors (maker_touch_p=0.7, taker_cross_p=1.0); do not claim precision

## Holdout rescore (old vs new calibrated)

Calibrated knobs **unchanged** vs prior (N≪30). Holdout delta = **0** by construction; cite last scorecard:

| profile | holdout net / maxDD |
|---------|--------------------:|
| calibrated (old=new) | 37.80 / -2.14 |
| live_like | -24.15 / -24.57 |

Source: `research/out/futures_fill_calibration.json`.

## Promote gate

**NO LIVE PROMOTE** — trail autopsy is diagnostic; fill priors unchanged (N=15 < 30); no dual-better deploy signal.

## Artifacts

- `research/out/futures_trail_autopsy.json`
- `research/FUTURES_TRAIL_AUTOPSY.md`
- `research/notebooks/futures_trail_autopsy.ipynb`

