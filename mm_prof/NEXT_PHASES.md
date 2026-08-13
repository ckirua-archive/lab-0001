# NEXT_PHASES — gate status

Roadmap gates for `mm_prof` strategy / sim / tuning (plan Phases A–E).
Thresholds live in [`SCORECARD.md`](SCORECARD.md) `1.0.0` (frozen — do not soften
after peeking). Strategy pin: [`STRATEGY_SPEC.md`](STRATEGY_SPEC.md) `1.1.0`
(RESULTS v2 survivors: `H1B.1`, `H11`).

| Phase | Deliverable | Status | Notes |
|-------|-------------|--------|-------|
| A | `STRATEGY_SPEC.md` + `mm_prof/strategy/` | **pass** | v1.1.0 = RESULTS v2 remap; dead κ = 0 |
| Data harden | 120d + holdout + ablation → RESULTS v2 | **pass** | Survive: `H1B.1`, `H11`; see `RESULTS.md` |
| B | Event `mm_sim` + static-spread sanity | **pass** | Spec 1.0.0→1.1.0 pin; `STATIC_SPREAD_SANITY.md` |
| D | `SCORECARD.md` thresholds pre-registered | **pass** | Written before Phase C results; pin updated to strategy 1.1.0 only |
| C | Walk-forward tune + regimes + held-out | **done (gate fail)** | See [`TUNING_REPORT.md`](TUNING_REPORT.md); held-out **does not** graduate |
| E | Shadow vs sim divergence | **pending** | Blocked until Graduate clears held-out (or explicit scorecard/spec bump) |

## Phase C outcome (honest)

- Tune only on `[T0, T_hold)`; one frozen held-out eval after selection.
- Flat-neighborhood selection over sharp peaks.
- Regime splits (high/low vol; trend vs range) reported on tune window — all
  negative Sharpe on tune window for frozen config.
- **Frozen knobs** (`config_id` `dc54476fcc`): `κ_h11=0.0012`, `κ_inv=-0.35`,
  `s0=8e-4`, `conf_widen=0.5`, `skew_cap=0.002`, `soft_inv=0.5`.
- **Held-out (30d):** Ann. Sharpe ≈ **-17.1** (static ≈ -0.35); Max DD fail;
  fill ratio 0.031; adverse 5s 0.39 bps (pass G5, review R1); |β|≈0.12 (pass G10).
- **Graduation:** **no** — kills **K1**, **K3**; review **R1**.
  See `TUNING_REPORT.md` / `data/research/phase_c_tune.json`.
- Do **not** claim shadow/live readiness. No endless retune on the same knobs
  without a written scorecard or spec version bump.

## Phase E hooks (not implemented this wave)

Leave clear for the next wave — do not build full tooling yet:

1. `PaperShadowPublisher.from_results(RESULTS.md)` already binds v2 survivors
   (`H1B.1`, `H11`).
2. Shadow replay should pin `STRATEGY_SPEC` `1.1.0` + frozen Phase C knobs from
   `data/research/phase_c_tune.json`.
3. Compare shadow fill ratio / adverse 5s / uptime to `mm_sim` under matched
   latency/queue; SCORECARD R3 = >25% relative divergence → document, no live.
4. Stop at shadow — no live capital in this plan.

## Reproduce

```bash
cd /path/to/mm_prof
python3 -m mm_prof.research.tune --data-root data --symbol BTCUSDT \
  --write-report TUNING_REPORT.md --write-json data/research/phase_c_tune.json
```
