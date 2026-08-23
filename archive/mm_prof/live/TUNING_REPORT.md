# TUNING_REPORT (Phase C)

**spec_version:** `1.1.0`  
**scorecard_version:** `1.0.0`  
**Frozen config_id:** `dc54476fcc`  
**Graduate (held-out):** **no**  
**Kill flags:** K1, K3  
**Review flags:** R1  

## Protocol

- Tune window `[T0, T_hold)` only; held-out last 30 UTC days.
- Walk-forward folds: 3; grid size 13.
- Quote interval for tune/eval: `5000000` µs (5s default — tractability on 120d tape; not a live cadence claim).
- Selection prefers **flat neighborhoods** (penalize peakiness vs 1-knob neighbors).
- SCORECARD thresholds frozen at 1.0.0 — not rewritten after peeking.

## Frozen parameters

| Knob | Value |
|------|------:|
| kappa_h11 | 0.0012 |
| kappa_inv | -0.35 |
| s0 | 0.0008 |
| conf_widen | 0.5 |
| skew_cap | 0.002 |
| soft_inv | 0.5 |

Active signals: `H1B.1` (confidence), `H11` (skew / inventory fade). Dead κ (`H3/H4/H5/H8/H10/DEPTH`) = 0.

## Flatness

- Winner mean fold objective: -107.0180
- Raw best (no flatness): `b998979f63` obj=-105.7047
- Neighbor mean obj: -157.89042718953888

## Regime splits (tune window, frozen)

| Regime | Ann. Sharpe | n_days |
|--------|------------:|-------:|
| high_vol | -6.099 | 46 |
| low_vol | -9.172 | 45 |
| trend | -8.596 | 46 |
| range | -11.029 | 45 |

## Held-out scorecard panel

```text
scorecard_version: 1.0.0
spec_version:      1.1.0
mode:              strategy
held_out:          yes
config_id:         dc54476fcc

| ID | Metric | Value | Threshold | Pass? |
|----|--------|------:|-----------|-------|
| G1 | Ann. Sharpe | -17.1 | ≥ 0.75 | no |
| G2 | Ann. Sortino | -23.3 | ≥ 1.0 | no |
| G3 | Max DD | 260.7 | ≤ 0.08 | no |
| G4 | Time-to-recovery (d) | inf | ≤ 10.0 | no |
| G5 | Adverse 5s (bps eq.) | 0.3864 | ≤ 0.5 | yes |
| G6 | Fill ratio | 0.03063 | ≥ 0.05 | no |
| G7 | Quote uptime | 0.9893 | ≥ 0.85 | yes |
| G8 | Inv. turnover / day | 19.55 | [2.0, 80.0] | yes |
| G9 | Avg hold | 1.146e+04 | [30.0s, 14400.0s] | yes |
| G10 | |Beta| vs BTC | 0.1191 | ≤ 0.35 | yes |
| G11 | vs static-spread Sharpe | -16.74 | ≥ +0.25 | no |

Kill/Review flags: K1,K3,R1
Graduate: no
```

## Held-out key metrics

| Metric | Strategy | Static-spread |
|--------|---------:|--------------:|
| Ann. Sharpe | -17.096 | -0.354 |
| Ann. Sortino | -23.298 | -0.515 |
| Max DD | 260.6576 | 24.0857 |
| Fill ratio | 0.0306 | 0.0065 |
| Adverse 5s bps | 0.3864 | 0.2560 |
| Net PnL | -22638.6277 | -262.9578 |

## Verdict

Held-out **does not** clear SCORECARD Graduate criteria. Do not claim shadow/live readiness. Kill/review flags listed above. No endless retune on the same knobs without a scorecard/spec bump.

Strategy underperforms the static-spread baseline on held-out (G11 fail; K3).
Peak-fraction Max DD is extreme in part because research equity starts at 0
(small peak then large USD loss) — still a hard fail vs G3/K1 under the frozen
SCORECARD definition. Phase E shadow remains **blocked**.

## How to reproduce

```bash
cd /path/to/mm_prof
python3 -m mm_prof.research.tune --data-root data --symbol BTCUSDT \
  --write-report TUNING_REPORT.md --write-json data/research/phase_c_tune.json
```

Elapsed: 1498.2s
