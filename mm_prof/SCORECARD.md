# SCORECARD (Phase D)

Pre-registered success metrics and kill criteria for `mm_prof` maker strategy
evaluation. **Written before Phase C tuning results.** Thresholds may change
only via an explicit version bump of this document — not by peeking at
held-out tune P&amp;L and softening floors.

**`scorecard_version`:** `1.0.0`  
**Pinned strategy:** [`STRATEGY_SPEC.md`](STRATEGY_SPEC.md) `spec_version` `1.1.0`  
**Applies to:** Phase B event sim → Phase C held-out → Phase E shadow (same
template; fill in the Mode column per run).

> Thresholds below are frozen at scorecard 1.0.0. Strategy pin updated to 1.1.0
> (RESULTS v2 signal set) without changing Graduate/Kill/Review numbers.

---

## Protocol

| Rule | Requirement |
|------|-------------|
| Train / tune | Only on `[T0, T_hold)` |
| Held-out | Last **30** UTC calendar days untouched until **one** final eval |
| Graduation | Config clears **all Graduate** rows on held-out (sim) before shadow claims |
| Shadow | Same metrics vs sim under matched latency/queue assumptions; divergence documented |
| No endless retune | Hit a Kill row → stop; bump scorecard/spec only with written rationale |

Costs for scoring: maker fee/rebate + funding on inventory + taker on
cross-unwind (Phase B line items). Do not score on the superseded 5m mid paper
sim alone.

---

## Metric definitions

| Metric | Definition |
|--------|------------|
| Ann. Sharpe | Mean step (or daily) net P&amp;L / std × √(periods/year); net of fees/funding |
| Ann. Sortino | Same using downside deviation (returns &lt; 0) |
| Max DD | Peak-to-trough equity drawdown as fraction of peak equity |
| Time-to-recovery | Calendar days from DD trough back to prior peak; ∞ if unrecovered in window |
| Adverse $/fill | Mean markout against the fill over **5s** mid move, in USD per unit fill (also report 1s / 30s) |
| Fill ratio | Filled quote events / quotes that rested ≥ min rest time |
| Quote uptime | Fraction of session time with at least one bid and ask posted |
| Inventory turnover | Sum of absolute fill qty / mean `max_pos` over window |
| Avg hold | Mean time from inventory leaving 0 to next flat (seconds) |
| Beta vs BTC | OLS β of strategy excess returns on BTC mid returns (same grid); report \|β\| |

---

## Thresholds (pre-registered)

Values are **reasonable crypto-perp MM defaults** for unit-notional research
books. They are intentionally conservative and not fitted to any Wave-1 tune.

### Graduate (must clear on held-out to claim readiness for shadow)

| ID | Metric | Operator | Threshold | Notes |
|----|--------|----------|-----------|-------|
| G1 | Ann. Sharpe | ≥ | **0.75** | Net of all cost line items |
| G2 | Ann. Sortino | ≥ | **1.00** | |
| G3 | Max DD | ≤ | **0.08** | 8% of peak equity |
| G4 | Time-to-recovery | ≤ | **10** calendar days | On held-out window |
| G5 | Adverse $/fill (5s) | ≤ | **0.50 bps** of mid × fill qty (equiv.) | Report USD; ceiling as bps equiv. |
| G6 | Fill ratio | ≥ | **0.05** | 5% of rested quotes |
| G7 | Quote uptime | ≥ | **0.85** | Per session mean |
| G8 | Inventory turnover | ∈ | **[2.0, 80.0]** / held-out day | Too low = idle; too high = churn |
| G9 | Avg hold | ∈ | **[30 s, 4 h]** | |
| G10 | \|Beta\| vs BTC mid | ≤ | **0.35** | Edge must not be pure direction |
| G11 | Static-spread sanity | pass | Beat static-spread baseline Sharpe by ≥ **0.25** abs. on held-out | Baseline from Phase B |

### Review triggers (investigate; do not auto-graduate)

| ID | Condition | Action |
|----|-----------|--------|
| R1 | Adverse 5s &gt; **0.35 bps** equiv. even if total P&amp;L &gt; 0 | Adverse-selection review; freeze tune |
| R2 | Max DD ∈ (0.06, 0.08] | Risk review before shadow |
| R3 | Shadow↔sim adverse or fill ratio diverge by &gt; **25%** relative | Document; no live path |
| R4 | Regime split (high vol **or** trend) fails G1 while other passes | Regime-conditional review |

### Kill (halt config; no further retune on same knobs without spec/scorecard bump)

| ID | Condition | Action |
|----|-----------|--------|
| K1 | Max DD ≥ **0.12** intraday or held-out | DD halt; flatten; kill latch |
| K2 | Adverse 5s ≥ **1.0 bps** equiv. sustained over ≥ 3 sessions | Abandon config family |
| K3 | Held-out Ann. Sharpe &lt; **0.0** after final frozen eval | Abandon; no endless retune |
| K4 | Underperformance vs static-spread baseline for **20** consecutive held-out days | Abandon |
| K5 | Quote uptime &lt; **0.50** for 2 consecutive sessions | Halt quoting (ops kill) |
| K6 | `|inventory| ≥ max_pos` hard cap breached with increasing trend &gt; **1 h** | Force cross flatten + kill latch |

---

## Mode template (copy per run)

```text
scorecard_version: 1.0.0
spec_version:      1.1.0
mode:              sim | shadow
symbol:            BTCUSDT
window:            [UTC start, UTC end]
held_out:          yes | no
config_id:         <hash or name>
static_spread_ref: <run id>

| ID | Metric | Value | Threshold | Pass? |
|----|--------|------:|-----------|-------|
| G1 | Ann. Sharpe |  | ≥ 0.75 |  |
| G2 | Ann. Sortino |  | ≥ 1.00 |  |
| G3 | Max DD |  | ≤ 0.08 |  |
| G4 | Time-to-recovery (d) |  | ≤ 10 |  |
| G5 | Adverse 5s (bps eq.) |  | ≤ 0.50 |  |
| G6 | Fill ratio |  | ≥ 0.05 |  |
| G7 | Quote uptime |  | ≥ 0.85 |  |
| G8 | Inv. turnover / day |  | [2, 80] |  |
| G9 | Avg hold |  | [30s, 4h] |  |
| G10 | |Beta| vs BTC |  | ≤ 0.35 |  |
| G11 | vs static-spread Sharpe |  | ≥ +0.25 |  |

Kill/Review flags: (none | R# | K#)
Graduate: yes | no
```

---

## Capacity

Unit-notional research only in Phases B–E of this plan. Size/capacity sweep is
**out of scope** until Graduate clears; note notional and participation caps in
run metadata when introduced. Do not scale size to “fix” a failed scorecard.

---

## Versioning

Bump `scorecard_version` when any Graduate/Kill/Review threshold changes.
Never edit thresholds retroactively to pass a completed held-out eval; cut a
new version and re-run the frozen eval protocol.
