# Futures execution autopsy (live fills)

**Scope:** before / during / after reconstruction on closed live PF_ trades + ranked execution fixes. Research only; **no live promote**.

**Generated:** unix 1786465343 (55.2s)
**Ledger:** `logs/futures_trades.jsonl` — **N=15** closed (instrumented arm_ts: 8)
**Live trail:** +8/−4 bps, timeout 30m

## Headline

N=15 closes Σnet=-0.3730 (arm telemetry on 8). Top loss modes: `trail_chop` Σ=-0.3764 (n=5), `rearm_churn` Σ=-0.3411 (n=8), `timeout_bleed` Σ=-0.3361 (n=3). Top fixes (live CF Δ): Re-arm cooldown 120s after trail exit Δ=+0.2916, Don't chase: skip re-arm within 30s of prior exit Δ=+0.2916, Cancel if mid walks into quote ≥25bps (deep-camp AS) Δ=+0.1722.

## Top loss modes

| rank | mode | n | Σ net | trades | note |
|-----:|------|--:|------:|--------|------|
| 1 | `trail_chop` | 5 | -0.3764 | [7, 11, 13, 14, 15] | trail exit hold≤90s and net<0 |
| 2 | `rearm_churn` | 8 | -0.3411 | [7, 8, 10, 11, 12, 13, 14, 15] | wave3 PF_ADAUSD n=2 Σ=-0.0903; wave5 PF_LINKUSD n=4 Σ=-0.0536; wave7 PF_TAOUSD n=2 Σ=-0.1972 |
| 3 | `timeout_bleed` | 3 | -0.3361 | [2, 3, 8] | timeout with net loss |
| 4 | `bad_fill_timing` | 3 | -0.2741 | [7, 11, 14] | adverse mid≥25bps into losing trade |
| 5 | `deep_camp_adverse` | 2 | -0.0355 | [10, 14] | TTF≥45s and adverse mid≥25bps before fill |

## Top execution improvements

| rank | fix | live Δ net | n affected | sim |
|-----:|-----|-----------:|-----------:|-----|
| 1 | Re-arm cooldown 120s after trail exit | 0.2916 | 4 | needs_sim_hook |
| 2 | Don't chase: skip re-arm within 30s of prior exit | 0.2916 | 4 | needs_sim_hook |
| 3 | Cancel if mid walks into quote ≥25bps (deep-camp AS) | 0.1722 | 3 | needs_sim |
| 4 | Fill-quality gate: block deep-camp (TTF≥45s + adverse≥25bps) | 0.0355 | 2 | needs_sim |
| 5 | Cancel resting arm if mid moves away ≥25bps | 0.0000 | 0 | sim_ok |

### Detail (top 3)

#### 1. Re-arm cooldown 120s after trail exit

- **id:** `rearm_cooldown_after_trail`
- **Evidence:** Would skip 4 fills (ids [8, 11, 13, 15]); Σ skipped net=-0.2916
- **Live CF:** baseline -0.3730 → -0.0814 (Δ 0.2916)
- **Sim:** needs_sim_hook

#### 2. Don't chase: skip re-arm within 30s of prior exit

- **id:** `min_rest_dont_chase`
- **Evidence:** Would skip 4 fills (ids [8, 11, 13, 15]); Σ skipped=-0.2916
- **Live CF:** baseline -0.3730 → -0.0814 (Δ 0.2916)
- **Sim:** needs_sim_hook

#### 3. Cancel if mid walks into quote ≥25bps (deep-camp AS)

- **id:** `cancel_adverse_selection`
- **Evidence:** Would cancel 3 fills (ids [10, 11, 14]); Σ avoided=-0.1722
- **Live CF:** baseline -0.3730 → -0.2008 (Δ 0.1722)
- **Sim:** needs_sim

## Quick sim deltas (holdout)

Scored existing sim knobs (`arm_cancel_adverse_bps` = thesis-away, `exit_trail` +12/−6). **These are not the top live-CF fixes** (re-arm cooldown / walk-into-quote cancel need new hooks — marked `needs_sim_hook` / `needs_sim` above).

Symbols: PF_ADAUSD, PF_LINKUSD, PF_TAOUSD, PF_ZECUSD, PF_SOLUSD, PF_XBTUSD

| idea | profile | holdout net | Δ vs baseline | maxDD | Δ maxDD |
|------|---------|------------:|--------------:|------:|--------:|
| baseline | calibrated | 28.52 | — | -1.40 | — |
| baseline | live_like | -9.91 | — | -11.41 | — |
| `arm_cancel_thesis_away` | calibrated | 12.52 | -16.00 | -3.44 | -2.04 |
| `arm_cancel_thesis_away` | live_like | -8.93 | 0.98 | -10.90 | 0.51 |
| `trail_wider_12_6` | calibrated | 24.60 | -3.93 | -1.45 | -0.06 |
| `trail_wider_12_6` | live_like | -12.48 | -2.57 | -13.72 | -2.31 |

## Per-trade table (before / during / after)

| # | pair | side | exit | wave | gap_s | dist_mid_bps | depth | adverse_bps | ttf_s | fill | slip_bps | hold_s | net | MFE | MAE | @5m | @15m | @30m | Δ30m | tags |
|--:|------|------|------|-----:|------:|-------------:|------:|------------:|------:|------|---------:|------:|----:|----:|----:|----:|-----:|-----:|-----:|------|
| 1 | PF_ADAUSD | long | trail | 1 | — | — | — | — | — | taker | — | 494 | 0.0681 | 38.2 | 0.0 | 0.0801 | -0.0019 | -0.0059 | 0.0740 | — |
| 2 | PF_ADAUSD | long | timeout | 2 | 35809.7 | — | — | — | — | taker | — | 924 | -0.0418 | 9.1 | -30.8 | -0.1178 | -0.0398 | 0.1122 | -0.1540 | timeout_bleed,taker_entry_loss |
| 3 | PF_TAOUSD | short | timeout | 8 | — | — | — | — | — | maker | — | 922 | -0.2418 | -8.8 | -115.0 | -0.0784 | -0.2342 | -0.6788 | 0.4370 | timeout_bleed |
| 4 | PF_TAOUSD | short | trail | 9 | 2193.1 | — | — | — | — | maker | — | 108 | 0.0454 | 29.6 | -15.3 | 0.1222 | 0.0006 | 0.4054 | -0.3600 | — |
| 5 | PF_ZECUSD | short | trail | 10 | — | — | — | — | — | maker | — | 42 | 0.1415 | 85.1 | 27.1 | 0.1709 | 0.1597 | 0.1989 | -0.0574 | — |
| 6 | PF_SOLUSD | long | trail | 6 | — | — | — | — | — | maker | — | 271 | -0.0226 | 9.0 | -1.3 | -0.0430 | -0.1858 | -0.3184 | 0.2958 | — |
| 7 | PF_ADAUSD | long | trail | 3 | 176877.5 | 17.6 | 0.010 | 66.4 | 2.1 | taker | -13.7 | 72 | -0.0377 | 9.0 | -34.8 | -0.0965 | -0.0671 | -0.0293 | -0.0084 | trail_chop,taker_entry_loss |
| 8 | PF_ADAUSD | long | timeout | 3 | 1.5 | -12.1 | 0.010 | 20.1 | 1.4 | taker | -7.4 | 1803 | -0.0526 | 9.0 | -29.0 | -0.1364 | -0.0671 | -0.0524 | -0.0002 | timeout_bleed,taker_entry_loss |
| 9 | PF_ADAUSD | long | trail | 4 | 17888.4 | -109.2 | -0.003 | -1.3 | 2.0 | taker | -108.9 | 99 | 0.0193 | 19.2 | 1.1 | -0.0794 | -0.0332 | -0.1802 | 0.1995 | — |
| 10 | PF_LINKUSD | short | trail | 5 | — | 105.5 | 0.020 | 135.9 | 57.9 | maker | 0.0 | 12 | 0.0641 | 10.4 | -54.2 | -0.1337 | 0.2205 | -0.0739 | 0.1380 | — |
| 11 | PF_LINKUSD | short | trail | 5 | 23.6 | 21.4 | 0.020 | 75.7 | 23.6 | maker | 0.0 | 15 | -0.1367 | 10.4 | -54.2 | -0.1279 | 0.2109 | -0.0707 | -0.0660 | trail_chop,trail_clipped_winner |
| 12 | PF_LINKUSD | short | trail | 5 | 166.6 | 4.0 | 0.020 | 10.9 | 2.0 | maker | 0.0 | 37 | 0.0237 | 23.0 | -6.9 | 0.2037 | 0.2397 | 0.1077 | -0.0840 | — |
| 13 | PF_LINKUSD | short | trail | 5 | 1.6 | — | 0.020 | — | — | unknown | — | 30 | -0.0047 | 23.0 | 3.4 | 0.2426 | 0.1946 | 0.0546 | -0.0593 | — |
| 14 | PF_TAOUSD | long | trail | 7 | — | 114.7 | 0.020 | 156.9 | 267.0 | maker | 0.0 | 3 | -0.0996 | 7.1 | -9.6 | -0.0796 | 0.1484 | 0.1784 | -0.2780 | deep_camp_adverse,trail_chop,trail_clipped_winner |
| 15 | PF_TAOUSD | long | trail | 7 | 17.4 | 3.0 | 0.020 | 12.7 | 10.5 | maker | 0.0 | 15 | -0.0976 | 7.1 | -9.6 | -0.0796 | 0.1484 | 0.1784 | -0.2760 | trail_chop,trail_clipped_winner |

### Trade notes

- **#1 PF_ADAUSD long** exit=trail net=0.0681 hold=494s | arm telemetry: missing (backfill or orphan) | fill=taker slip_vs_limit=—bps | path MFE/MAE=38.2/0.0bps; trail_verdict=trail_saved; @5/15/30=0.0801/-0.0019/-0.0059
- **#2 PF_ADAUSD long** exit=timeout net=-0.0418 hold=924s | arm telemetry: missing (backfill or orphan) | fill=taker slip_vs_limit=—bps | path MFE/MAE=9.1/-30.8bps; trail_verdict=timeout; @5/15/30=-0.1178/-0.0398/0.1122 | re-arm gap=35809.7s | tags=timeout_bleed,taker_entry_loss
- **#3 PF_TAOUSD short** exit=timeout net=-0.2418 hold=922s | arm telemetry: missing (backfill or orphan) | fill=maker slip_vs_limit=—bps | path MFE/MAE=-8.8/-115.0bps; trail_verdict=timeout; @5/15/30=-0.0784/-0.2342/-0.6788 | tags=timeout_bleed
- **#4 PF_TAOUSD short** exit=trail net=0.0454 hold=108s | arm telemetry: missing (backfill or orphan) | fill=maker slip_vs_limit=—bps | path MFE/MAE=29.6/-15.3bps; trail_verdict=trail_killed; @5/15/30=0.1222/0.0006/0.4054 | re-arm gap=2193.1s
- **#5 PF_ZECUSD short** exit=trail net=0.1415 hold=42s | arm telemetry: missing (backfill or orphan) | fill=maker slip_vs_limit=—bps | path MFE/MAE=85.1/27.1bps; trail_verdict=trail_killed; @5/15/30=0.1709/0.1597/0.1989
- **#6 PF_SOLUSD long** exit=trail net=-0.0226 hold=271s | arm telemetry: missing (backfill or orphan) | fill=maker slip_vs_limit=—bps | path MFE/MAE=9.0/-1.3bps; trail_verdict=trail_saved; @5/15/30=-0.0430/-0.1858/-0.3184
- **#7 PF_ADAUSD long** exit=trail net=-0.0377 hold=72s | arm: dist_mid=17.6bps depth=0.010 ttf=2.1s adverse=66.4bps | fill=taker slip_vs_limit=-13.7bps | path MFE/MAE=9.0/-34.8bps; trail_verdict=trail_neutral; @5/15/30=-0.0965/-0.0671/-0.0293 | re-arm gap=176877.5s | tags=trail_chop,taker_entry_loss
- **#8 PF_ADAUSD long** exit=timeout net=-0.0526 hold=1803s | arm: dist_mid=-12.1bps depth=0.010 ttf=1.4s adverse=20.1bps | fill=taker slip_vs_limit=-7.4bps | path MFE/MAE=9.0/-29.0bps; trail_verdict=timeout; @5/15/30=-0.1364/-0.0671/-0.0524 | re-arm gap=1.5s | tags=timeout_bleed,taker_entry_loss
- **#9 PF_ADAUSD long** exit=trail net=0.0193 hold=99s | arm: dist_mid=-109.2bps depth=-0.003 ttf=2.0s adverse=-1.3bps | fill=taker slip_vs_limit=-108.9bps | path MFE/MAE=19.2/1.1bps; trail_verdict=trail_saved; @5/15/30=-0.0794/-0.0332/-0.1802 | re-arm gap=17888.4s
- **#10 PF_LINKUSD short** exit=trail net=0.0641 hold=12s | arm: dist_mid=105.5bps depth=0.020 ttf=57.9s adverse=135.9bps | fill=maker slip_vs_limit=0.0bps | path MFE/MAE=10.4/-54.2bps; trail_verdict=trail_saved; @5/15/30=-0.1337/0.2205/-0.0739
- **#11 PF_LINKUSD short** exit=trail net=-0.1367 hold=15s | arm: dist_mid=21.4bps depth=0.020 ttf=23.6s adverse=75.7bps | fill=maker slip_vs_limit=0.0bps | path MFE/MAE=10.4/-54.2bps; trail_verdict=trail_killed; @5/15/30=-0.1279/0.2109/-0.0707 | re-arm gap=23.6s | tags=trail_chop,trail_clipped_winner
- **#12 PF_LINKUSD short** exit=trail net=0.0237 hold=37s | arm: dist_mid=4.0bps depth=0.020 ttf=2.0s adverse=10.9bps | fill=maker slip_vs_limit=0.0bps | path MFE/MAE=23.0/-6.9bps; trail_verdict=trail_killed; @5/15/30=0.2037/0.2397/0.1077 | re-arm gap=166.6s
- **#13 PF_LINKUSD short** exit=trail net=-0.0047 hold=30s | arm telemetry: missing (backfill or orphan) | fill=unknown slip_vs_limit=—bps | path MFE/MAE=23.0/3.4bps; trail_verdict=trail_killed; @5/15/30=0.2426/0.1946/0.0546 | re-arm gap=1.6s
- **#14 PF_TAOUSD long** exit=trail net=-0.0996 hold=3s | arm: dist_mid=114.7bps depth=0.020 ttf=267.0s adverse=156.9bps | fill=maker slip_vs_limit=0.0bps | path MFE/MAE=7.1/-9.6bps; trail_verdict=trail_killed; @5/15/30=-0.0796/0.1484/0.1784 | tags=deep_camp_adverse,trail_chop,trail_clipped_winner
- **#15 PF_TAOUSD long** exit=trail net=-0.0976 hold=15s | arm: dist_mid=3.0bps depth=0.020 ttf=10.5s adverse=12.7bps | fill=maker slip_vs_limit=0.0bps | path MFE/MAE=7.1/-9.6bps; trail_verdict=trail_killed; @5/15/30=-0.0796/0.1484/0.1784 | re-arm gap=17.4s | tags=trail_chop,trail_clipped_winner

## Promote gate

**NO LIVE PROMOTE** — diagnostic + ranked ideas only; do not change live params from this note alone. Prefer paper/tiny soak after a sim gate pass.

## Artifacts

- `research/out/futures_execution_autopsy.json`
- `research/FUTURES_EXECUTION_AUTOPSY.md`
- `research/notebooks/futures_execution_autopsy.ipynb`

