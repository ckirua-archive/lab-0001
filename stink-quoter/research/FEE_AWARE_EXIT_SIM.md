# Fee-aware futures exit simulation

Generated: 2026-08-20T15:21:18.499637+00:00 (60.2s)

A isolates the current fixed 15 gross-bps hurdle. B disables that gross gate and requires `gross - actual/simulated entry fee - expected exit fee >= 8 bps`.
Expected exit fee is 2 bps maker + 3 bps fallback buffer (5 bps total). Timeout can defer at most 30 minutes; SL and the hard timeout bypass.

Deployment verdict: **DO_NOT_DEPLOY** (holdout live_like Δnet -37.15).

| split | profile | config | net | fills | win% | avg hold m | fees | exit mix |
|---|---|---|---:|---:|---:|---:|---:|---|
| train | calibrated | fixed_gross | -10.08 | 21 | 95.2 | 2720.7 | 0.65 | `{'eod': 1, 'timeout': 1, 'trail': 19}` |
| train | calibrated | fee_aware | -0.97 | 87 | 88.5 | 500.2 | 2.68 | `{'eod': 1, 'timeout': 12, 'trail': 74}` |
| train | live_like | fixed_gross | -10.79 | 20 | 95.0 | 2859.8 | 0.76 | `{'eod': 1, 'timeout': 1, 'trail': 18}` |
| train | live_like | fee_aware | -11.32 | 48 | 83.3 | 1147.4 | 1.82 | `{'eod': 1, 'timeout': 8, 'trail': 39}` |
| holdout | calibrated | fixed_gross | 32.10 | 286 | 99.7 | 88.7 | 9.08 | `{'eod': 1, 'timeout': 28, 'trail': 257}` |
| holdout | calibrated | fee_aware | -15.58 | 110 | 89.1 | 404.6 | 3.54 | `{'eod': 1, 'timeout': 13, 'trail': 96}` |
| holdout | live_like | fixed_gross | 17.50 | 214 | 99.5 | 193.8 | 8.40 | `{'eod': 1, 'timeout': 47, 'trail': 166}` |
| holdout | live_like | fee_aware | -19.65 | 124 | 82.3 | 329.3 | 4.90 | `{'eod': 1, 'timeout': 25, 'trail': 98}` |

All other knobs are identical: live10, LVN, vol trail base +12/-6, 30-minute horizon, flow off, min depth 0.012, same cost model and fill profile.

JSON: `research/out/fee_aware_exit_sim.json`
