# Frozen Binance External Replay

## Frozen protocol

One unchanged `buffered_overlay_defensive` configuration is run. April 2026 initializes indicators only; May, June, and July are independent scored folds, each reset to **$100 cash and zero inventory**. There is no parameter selection or sweep.

- **Source:** Binance Vision USD-M futures aggTrades, not Kraken prints.
- **Profile:** exactly 48 prior completed sequential 300-aggTrade groups; each becomes visible only after its final transaction timestamp.
- **Fold ownership:** `start <= five-minute close timestamp < end_exclusive`.
- **Mechanics:** causal signal, dollar-holdings ledger, buffers, costs, rails, queued reductions, and simulator are imported unchanged.

## Assessment and checksum provenance

- Assessment file referenced by this run: `/home/dev/dev/lab/momentum_portfolio/untouched_window_assessment.json`
- Assessment file SHA-256 referenced by this run: `64679c378e3a7a372df89d20790dcdc939d68f39051df4d256455d476c77149a`
- Canonical manifest fingerprint: `a48580ae89300086a429dbaf8fdaad25fa9f71f111202edfa3e485c382f52021`
- Published checksums verified before parsing: 488 / 488
- Complete per-object checksum provenance is in `frozen_external_replay.json`.
- Regenerated replay completed at (UTC, recorded after all folds and before output publication): `2026-08-10T00:33:34Z`

The pre-run assessment/process chronology exists in the research session but lacked an immutable external timestamp or committed hash before outcome generation. The external replay is outcome-sealed by documented process but is not cryptographically timestamp-proven. The exact original replay completion time was not recorded in-result; no retroactive trusted timestamp is asserted.

## Unchanged configuration

| Ann. vol | Schedule | Profile | Edge gate / tilt | Step | Soft / hard DD | Cost |
|---:|---:|---:|---:|---:|---:|---:|
| 24% | 576 closes | 48 × 300 aggTrades | -0.25 / 0.35 | 12% | -6% / -12% | 10 bps |

| Limit | Rail | Target buffer |
|---|---:|---:|
| Single asset | 30.0% | 28.5% |
| Gross | 70.0% | 66.5% |
| Absolute net | 30.0% | 28.5% |

## Three independent folds after all costs

| Fold | Owned close interval UTC | Return | MDD | Turnover | Cost | Trades | Peak gross | Peak abs net | Peak asset | Violations |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2026-05-01T00:00:00Z to 2026-06-01T00:00:00Z (exclusive) | 0.89% | -6.10% | 7.2204 | $0.7073 | 41 | 0.5956 | 0.2974 | 0.3056 | 53 |
| 2 | 2026-06-01T00:00:00Z to 2026-07-01T00:00:00Z (exclusive) | -8.15% | -10.68% | 5.5085 | $0.5281 | 34 | 0.5177 | 0.3025 | 0.3025 | 50 |
| 3 | 2026-07-01T00:00:00Z to 2026-08-01T00:00:00Z (exclusive) | -1.89% | -4.07% | 5.7074 | $0.5587 | 32 | 0.5823 | 0.3023 | 0.3023 | 45 |

## Exact all-fold gate

**All three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations.** Every condition must pass.

- All three net returns > 0: **FAIL**
- Worst MDD ≥ -20% (-10.68%): **PASS**
- Zero exposure violations (148): **FAIL**
- **Overall: FAIL**

FROZEN EXTERNAL RESULT — REJECT: the unchanged buffered defensive configuration failed the exact all-fold gate; no alternative was evaluated.
