# Futures promotion decision

**Date:** 2026-08-10  
**Fill profile:** `calibrated` (maker_touch_p=0.7 prior; live N=6 ≪ 30)  
**Baseline (live twin):** full10, min_depth=0.01 / max=0.03, max_pos=1, trail +8/−4 / 15m  
**Baseline holdout:** net **$37.80** / maxDD **−2.14** (fill calibration; live twin rescores ≈ **$37.88** / −2.14)

## Decision

### Do not change live

No systemd / pairs / depth / trail / flow edits. No service restarts for strategy knobs.

Phase-7 checklist is **not** cleared: even where sim holdout net+maxDD beat baseline, we still lack (a) maker_touch_p ±0.2 sensitivity on the candidate, (b) paper/tiny-size soak, (c) fill calibration with N≥30.

## Scorecard vs baseline (calibrated holdout)

| Experiment | Result | Holdout highlight | Gate |
|------------|--------|-------------------|------|
| **Baseline live** | reference | $37.80 / −2.14 | — |
| **Fill calibration** | priors only (N=6) | same as baseline | — |
| **Book trim / deeper min** ([`FUTURES_BOOK_DEPTH_RESCORE.md`](FUTURES_BOOK_DEPTH_RESCORE.md)) | keep6 & min≥0.015 worse | winner = live twin $37.88 | **FAIL** |
| **Churn / min_rest** ([`FUTURES_CHURN_SWEEP.md`](FUTURES_CHURN_SWEEP.md)) | all resting cells worse | best resting $7.22 | **FAIL** |
| **Depth grid** ([`FUTURES_DEPTH_EXIT_FLOW.md`](FUTURES_DEPTH_EXIT_FLOW.md)) | wider max lifts net, worsens DD | min=0.01/max=0.04 → $42.33 / −2.74 | **FAIL** (DD) |
| **Vol-scaled depth** | train-best k=8 | $28.18 / −2.09 | **FAIL** |
| **Exit path** | some cells clear sim gate | see below | sim interest / not live |
| **Flow arm** | flow_off & looser share clear sim gate | see below | sim interest / not live |

## Holdout winners (sim interest only)

### Executable knobs (could be live flags later)

| Candidate | Holdout net / maxDD | vs baseline | Notes |
|-----------|--------------------:|-------------|-------|
| trail +8/−4, **timeout 30m** | $39.89 / −1.61 | net+ / DD+ | Best clean exit change |
| trail +8/−4 / 15m + **maker_to=30m** | $38.75 / −1.61 | net+ / DD+ | Longer timeout only if maker entry |
| trail +8/−4, timeout 45m | $37.83 / −1.65 | tiny net+ / DD+ | Marginal |
| **flow_off** | $54.39 / −1.56 | net+ / DD+ | Turns off live sell/buy-flow arm |
| share=0.55 / ratio=1.5 | $40.34 / −2.11 | net+ / DD+ | Looser directional flow |
| share=0.55 / ratio=2.0 | $38.68 / −2.13 | net+ / DD+ | Slightly looser |

### Fee-model only (not deployable as-is)

`exit_maker_fee` cells (e.g. +8/−4 / 30m → **$49.89 / −1.58**) assume maker exit fees without modeling post-only exit fill risk. Treat as upper bound on maker-exit economics — **do not promote** until a real exit_maker path exists in sim+live.

### Explicit non-winners

- Book trim, churn/min_rest, shared deeper min_depth, vol-scaled depth, wider trails (+10/−5, +12/−6) without maker-exit fee fantasy.
- Depth max=0.04: higher net but **fails maxDD** gate.

## Why live stays frozen

1. **Depth / book / churn / vol-scale:** no cell beats baseline on **both** holdout net and maxDD (except noise-level twin).
2. **Exit timeout 30m / maker_off / looser share:** clear sim holdout under calibrated priors, but:
   - calibrated fill model is prior-dominated (live N=6);
   - no candidate-level sensitivity (maker_touch_p ∈ {0.5,0.9});
   - no paper soak;
   - flow_off conflicts with intentional live flow arming.
3. Pipeline Phase 7 step 4 (edit deploy) is gated on 1–3 above.

## Collect next

1. **Live fills for calibration — target N≥30** entry fills with `arm_ts`, `limit_px`, `mid_at_arm`, `depth_at_arm`, `time_to_fill_s` (telemetry already added; let futures-live accumulate).
2. Refit `FillProfile.calibrated` from empirics; re-score baseline + the executable interest set:
   - `exit_horizon_m=30` (keep +8/−4)
   - optional `exit_horizon_maker_m=30`
   - optional looser flow (`sell_share_5m_min=0.55`) — not `flow_off` first
3. Sensitivity: maker_touch_p ±0.2 on any survivor.
4. Paper / tiny-size ≥3–5 sessions before touching systemd pairs/depth/exits.

## Artifacts

| Doc / JSON | Role |
|------------|------|
| [`FUTURES_RESEARCH_PROCESS.md`](FUTURES_RESEARCH_PROCESS.md) | gates |
| [`FUTURES_RESEARCH_LEDGER.md`](FUTURES_RESEARCH_LEDGER.md) | append-only scorecard |
| [`FUTURES_FILL_CALIBRATION.md`](FUTURES_FILL_CALIBRATION.md) | baseline calibrated |
| [`FUTURES_BOOK_DEPTH_RESCORE.md`](FUTURES_BOOK_DEPTH_RESCORE.md) | Phase 2 |
| [`FUTURES_CHURN_SWEEP.md`](FUTURES_CHURN_SWEEP.md) | Phase 3 |
| [`FUTURES_DEPTH_EXIT_FLOW.md`](FUTURES_DEPTH_EXIT_FLOW.md) | Phases 4–6 |
| [`out/futures_depth_exit_flow.json`](out/futures_depth_exit_flow.json) | raw cells |

**Promote live: NO.**
