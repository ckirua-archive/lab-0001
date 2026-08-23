# Profile–Momentum Research Program

## Program decision

**REJECT FOR DEPLOYMENT.** None of the audited fixed experiments satisfies the complete program gate: all three chronological fold returns must be strictly positive after all turnover costs and terminal liquidation, worst-fold maximum drawdown (MDD) must be no deeper than -20%, and every applicable exposure constraint must hold with zero violations.

A preliminary **ACCEPT** for `overlay_defensive` is explicitly invalidated. Independent execution-accounting audit identified incorrect ownership of returns around executions and insufficient treatment of drifting inventory, costs, and exposure observations; the corrected replay in [PROFILE_RISK_OVERLAY_STUDY.md](PROFILE_RISK_OVERLAY_STUDY.md) and [profile_risk_overlay_study.json](profile_risk_overlay_study.json) records `FAIL` in every fold and states: “The former overlay_defensive ACCEPT does not survive the corrected execution accounting.” Its corrected net folds are **+4.35%, +5.12%, +0.57%** with worst MDD **-3.93%**, but it has **840, 821, and 1,444 exposure-limit violations**. Positive returns and shallow drawdown do not override failed rails.

The current evidence supports several **descriptive leads**, not an accepted strategy: LVN location improved a matched ensemble in every fold; HVN acceptance reduced losses and turnover versus every matched trend control; US-session HVN observations were strongest descriptively; shrinkage sizing materially reduced loss dispersion, drawdown, turnover, and violations; and the corrected defensive overlay retained three positive folds before enforcing the zero-violation requirement. Each remains non-deployable until it independently passes the full gate.

## Evidence set and comparison discipline

This synthesis uses only the current Markdown reports and their matching JSON audit artifacts:

- [LVN_TREND_STUDY.md](LVN_TREND_STUDY.md) / [lvn_trend_study.json](lvn_trend_study.json)
- [HVN_ACCEPTANCE_STUDY.md](HVN_ACCEPTANCE_STUDY.md) / [hvn_acceptance_study.json](hvn_acceptance_study.json)
- [PROFILE_TREND_ENSEMBLE.md](PROFILE_TREND_ENSEMBLE.md) / [profile_trend_ensemble.json](profile_trend_ensemble.json)
- [EV_INVENTORY_STUDY.md](EV_INVENTORY_STUDY.md) / [ev_inventory_study.json](ev_inventory_study.json)
- [PROFILE_RISK_OVERLAY_STUDY.md](PROFILE_RISK_OVERLAY_STUDY.md) / [profile_risk_overlay_study.json](profile_risk_overlay_study.json)
- [SESSION_PROFILE_STUDY.md](SESSION_PROFILE_STUDY.md) / [session_profile_study.json](session_profile_study.json)
- [SESSION_EV_STUDY.md](SESSION_EV_STUDY.md) / [session_ev_study.json](session_ev_study.json)

All studies use BTC, ETH, SOL, and HYPE local Kraken prints and a common base sample of 17,036 five-minute raw-trade VWAP bars from 2026-01-28 through 2026-03-31. They do **not** all use identical warmups, fold cut points, decision frequencies, portfolio topology, or profile parameters. Their absolute returns therefore must not be ranked as if they were one common backtest. Matched-control deltas inside a study are the cleanest evidence about the incremental profile layer.

## Causal 300-tick profile construction

### Common invariant

Consecutive raw prints are grouped into non-overlapping **300-trade information bars**, and the incomplete trailing group is dropped. At a five-minute decision, a profile may use only fully completed information bars available by that decision. Typical price and base volume form the histogram; bin widths are derived from the same completed history rather than future volatility. The completed 300-tick counts are BTC **19,188**, ETH **8,005**, SOL **7,075**, and HYPE **1,247**.

Signal formation is completed-bar causal and execution is delayed: a decision from bar $t$ executes at raw-trade VWAP at $t+1$, and the new target earns only subsequent returns. Old holdings own the move into the execution mark. Folds reset to cash and charge terminal liquidation at their ending VWAP. Costs are **10 bps per unit of one-way turnover**.

### Study-specific constructions

| Study | Completed profile window and binning | Profile state used | Boundary discipline |
|---|---|---|---|
| LVN recovery | 48 or 96 completed 300-tick bars; width = 0.50 × same-window mean high-low range | Non-edge local minima/inter-HVN valleys; 12-bar approach-and-recovery path, optionally 3-bar flow ≥ +0.05 | Tick-bar `end_ts` strictly earlier than the decision bar close |
| HVN acceptance | 48 bars; width = max(1 quote unit, 0.25 × same-window mean high-low) | Three strongest local-max HVNs; ±10 bps area, breakout, next-close acceptance, later rejection exit | A tick bar ending at $u$ maps only to decision interval starts strictly later than $u$ |
| Profile ensemble | 96 bars; ATR from latest 48; width = max(0.35 × ATR, decision VWAP × 0.0005) | Five strongest HVNs, LVNs, signed node distances, HVN prominence/acceptance, profile location | Only tick bars ending before $t+300$ seconds for decision bar $t$ |
| Session profile / EV | 48 bars; width = 0.25 × same-window mean high-low | Three HVNs, local-minimum/inter-HVN LVNs; permission within 30 bps of either | Tick bars must finish by the completed decision time |
| EV/inventory | 48 bars | Price within 50 bps of profile POC | Latest fully completed bars only |
| Risk overlay | 48 bars | Profile center and dispersion enter a cross-sectional momentum/location score | Final print time at or before the decision close |

These conventions are individually causal but not interchangeable. A future comparison must freeze one timestamp convention, one profile window, and one bin rule before scoring so that differences are attributable to the tested feature rather than construction drift.

## Profile coverage

Coverage was ample for evaluating the profile hypotheses; sparse profitability is not explained by broad absence of profile data.

- **HVN acceptance:** profile mapping covers every five-minute row for BTC, ETH, and SOL and **96.74%** for HYPE. In the common evaluation period all four have **16,478 valid profile rows**. Near-HVN coverage is BTC **38.63%**, ETH **24.31%**, SOL **6.65%**, HYPE **3.23%**. Raw breakout/accepted-hold counts are BTC **1,710/1,648**, ETH **1,239/1,171**, SOL **435/418**, HYPE **275/250**.
- **LVN recovery:** 48-bar profiles are complete at **2,794/2,808 (99.5%)** scheduled asset slots; 96-bar profiles at **2,780/2,808 (99.0%)**. Slots with at least one non-edge LVN are **2,779 (99.0%)**. Depending on window and recovery width there are **545–626** price-path recoveries; positive-flow filtering leaves **313–368** triggers.
- **Profile ensemble:** after warmup, BTC/ETH/SOL each have **16,650 finite rows (100%)**; HYPE has **16,136 (96.91%)**. Median nearest-node distances are close to zero in bin units, while median HVN prominence is **2.01, 1.91, 1.96, 1.67** for BTC, ETH, SOL, HYPE.
- **Hourly session grid:** profile permission near either an HVN or LVN covers **83.5% Asia**, **80.1% Europe**, **83.2% US**, and **82.5% overnight** asset observations. The profile gate retains **62.2%, 47.2%, 57.7%, 52.4%** of core trend observations in those sessions.

Coverage is descriptive availability, not evidence of edge.

## HMA/EWMA trend interaction

The main profile studies generally use HMA and recursive EWMA as **independent slope or level votes**, not as a moving-average crossover:

- LVN recovery requires price above HMA(48) and EWMA(192), with each average’s own 24-bar slope positive for three scheduled observations. The profile times recovery entries; it does not define trend.
- HVN acceptance requires positive HMA and EWMA slopes, positive one-hour momentum, and price above each average. Matched controls isolate the incremental acceptance/rejection layer.
- The ensemble assigns four fast/slow HMA/EWMA lagged-slope votes **60%** of its score, VWAP displacement 12%, flow 8%, and profile state 20%; entry still requires at least 3/4 positive trend votes.
- The session-profile experiment is structurally different: it requires ordered HMA(24) > HMA(96) and EWMA(12) > EWMA(48) > EWMA(144), positive lagged changes, price above the HMA ladder, and nonnegative prior flow. Its results should not be read as a pure independent-slope replication.

The consistent interaction finding is restraint rather than absolute profitability. HVN acceptance reduced turnover and losses against every matched high-frequency trend control; `lvn_fill_support` beat its matched no-profile ensemble in every fold. Neither result produced three positive net folds.

## Audited fold comparison

All returns below are net of the study’s stated turnover costs. `R/MDD` means fold return / fold maximum drawdown. Every listed final decision is **REJECT** or **FAIL**.

### LVN recovery timing

| Fixed configuration | Fold 1 R/MDD | Fold 2 R/MDD | Fold 3 R/MDD | Total turnover | Status |
|---|---:|---:|---:|---:|---|
| 48 tight, no flow | +0.53% / -3.48% | +0.14% / -0.63% | 0.00% / 0.00% | 7.00× | REJECT (2/3 positive) |
| 48 tight, flow | +0.50% / -3.50% | +0.38% / -0.69% | 0.00% / 0.00% | 6.00× | REJECT (2/3 positive) |
| 48 wide/strong, no flow | +3.40% / -2.59% | +5.19% / -0.82% | -3.13% / -4.46% | 12.67× | REJECT (2/3) |
| 48 wide/strong, flow | +3.38% / -2.47% | +3.00% / -0.63% | -3.13% / -4.46% | 10.67× | REJECT (2/3) |
| 96 tight, no flow | +0.05% / -2.38% | +5.64% / -0.82% | -0.20% / -0.77% | 9.00× | REJECT (2/3) |
| 96 tight, flow | +1.14% / -0.56% | +0.26% / -1.00% | -0.20% / -0.77% | 6.00× | REJECT (2/3) |
| 96 wide/strong, no flow | -1.63% / -2.38% | +5.19% / -0.82% | -3.32% / -4.65% | 15.67× | REJECT (1/3) |
| 96 wide/strong, flow | -0.55% / -2.17% | +3.00% / -0.63% | -3.32% / -4.65% | 12.67× | REJECT (1/3) |

The 48-bar wide/strong rules are a low-drawdown descriptive lead, but the identical **-3.13%** third fold with and without flow shows that the flow gate did not repair the adverse regime. Zero-return folds do not count as positive.

### HVN acceptance/rejection versus matched trend

| Configuration | Fold returns | Worst MDD | Total turnover | Status |
|---|---:|---:|---:|---|
| 2h/8h trend control | -76.80% / -69.94% / -69.19% | -77.02% | 3,604.00× | REJECT |
| 2h/8h HVN acceptance | -43.04% / -30.84% / -33.86% | -43.44% | 1,241.33× | REJECT |
| 2h/8h flow+VWAP control | -72.87% / -66.25% / -65.55% | -73.38% | 3,149.50× | REJECT |
| 2h/8h flow+VWAP HVN | -37.78% / -25.34% / -29.31% | -37.93% | 1,007.33× | REJECT |
| 4h/16h trend control | -55.12% / -53.06% / -59.13% | -59.13% | 2,338.00× | REJECT |
| 4h/16h HVN acceptance | -23.03% / -19.04% / -25.30% | -25.37% | 769.00× | REJECT |
| 4h/16h flow+VWAP control | -51.57% / -47.68% / -53.49% | -54.70% | 1,971.33× | REJECT |
| 4h/16h flow+VWAP HVN | -19.58% / -18.09% / -22.26% | -22.69% | 629.33× | REJECT |

HVN acceptance beats each matched control in all folds by **+30.94% to +37.41% mean return delta** and lowers turnover, but every absolute fold remains negative and every HVN variant’s worst MDD is below -20%. This is a strong descriptive execution-restraint effect, not an edge.

### Continuous profile–trend ensemble

| Configuration | Fold returns | Worst MDD | Profile delta vs matched control | Status |
|---|---:|---:|---:|---|
| balanced no-profile control | -5.98% / -12.51% / -22.67% | -26.04% | — | REJECT |
| balanced profile vote | -10.34% / -14.01% / -19.81% | -25.80% | -4.36% / -1.50% / +2.85% | REJECT |
| HVN-tilt no-profile control | -5.19% / -12.74% / -22.67% | -26.04% | — | REJECT |
| HVN acceptance tilt | -8.26% / -5.80% / -10.71% | -13.83% | -3.07% / +6.94% / +11.95% | REJECT |
| LVN no-profile control | -6.49% / -12.27% / -26.21% | -27.92% | — | REJECT |
| LVN fill support | +1.89% / -3.91% / -18.83% | -21.14% | **+8.39% / +8.36% / +7.38%** | REJECT |
| strict no-profile control | +5.17% / -4.04% / -13.88% | -14.64% | — | REJECT |
| strict profile consensus | -4.92% / -1.83% / -3.53% | -8.27% | -10.09% / +2.20% / +10.34% | REJECT |

`lvn_fill_support` is the cleanest profile-specific lead because its matched delta is positive in all three folds (mean **+8.04%**). Its absolute record is only **1/3 positive** and worst MDD is **-21.14%**, so the gate still rejects it.

### EV and inventory sizing

The fixed signal selects at most one long and one short near the 48-bar POC every eight hours. Capital rails are gross ≤80%, absolute net ≤60%, single asset ≤35%. Holdings compound asset by asset between trades; weights drift without free rebalancing. Same-direction increases taper only inside the last 10% of the asset cap, while reductions and flips remain allowed.

| Sizing | Fold returns | Worst MDD | Turnover | Peak gross | Violations | Fold-return SD | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Equal weight | -5.27% / -7.69% / -3.99% | -8.68% | 56.86× | 72.87% | 4,154 | 1.53% | REJECT |
| Inverse volatility | -4.73% / -7.69% / -3.76% | -8.68% | 56.57× | 70.56% | 4,110 | 1.67% | REJECT |
| Volatility targeted | -4.17% / -7.69% / -3.76% | -8.68% | 55.67× | 70.56% | 3,800 | 1.76% | REJECT |
| Shrinkage EV/risk | **-0.81% / -0.79% / -2.04%** | **-4.02%** | **22.46×** | **36.16%** | **635** | **0.59%** | REJECT |

The forecast has only **94 observations**, mean forecast **-0.0315%**, mean realized signal outcome **-0.4184%**, and mean fold correlation **+0.105**. Shrinkage EV/risk is a useful risk-sizing lead because it suppresses a negative signal without reversing it, but it has no positive fold and still breaches rails. Its calibration is diagnostic, not predictive proof.

### Corrected risk overlays

The overlay receives upstream long/short signs and can only shrink or zero magnitude. It applies causal edge scaling, no-leverage-up volatility targeting, correlation/concentration controls, exposure caps, inventory steps, and soft/hard drawdown logic. Every market mark and immediate post-cost point enters MDD; drift breaches are recorded rather than repaired for free.

| Configuration | Fold returns | Fold MDDs | Turnover by fold | Peak gross / abs net / asset | Violations by fold | Status |
|---|---:|---:|---:|---:|---:|---|
| Unscaled baseline | +11.24% / +8.78% / -3.46% | -15.48% / -4.09% / -6.41% | 10.55 / 10.22 / 10.25× | 1.18 / 0.62 / 0.74 | 1,615 / 1,569 / 1,987 | FAIL |
| Defensive | **+4.35% / +5.12% / +0.57%** | **-3.93% / -1.91% / -2.41%** | 4.94 / 2.69 / 4.52× | 0.61 / 0.31 / 0.32 | **840 / 821 / 1,444** | FAIL |
| Balanced | +7.30% / +6.75% / -0.51% | -5.31% / -2.52% / -3.12% | 5.40 / 3.46 / 4.92× | 0.72 / 0.39 / 0.41 | 218 / 821 / 1,310 | FAIL |
| Tight concentration | -2.94% / +3.00% / +2.06% | -3.73% / -2.14% / -1.66% | 1.27 / 1.51 / 2.48× | 0.28 / 0.28 / 0.28 | 346 / 822 / 1,254 | FAIL |

No hard kill occurred. Volatility and correlation controls activated, but recorded asset/net drift beyond caps prevents acceptance. The defensive row is the only corrected candidate with three positive folds and compliant MDD; it is **not accepted** because zero violations is an equally mandatory gate.

## Session results

### Fixed profile-conditioned UTC permission

Sessions are Asia 00:00–08:00, Europe 08:00–13:00, US 13:00–21:00, and overnight 21:00–24:00, left-inclusive/right-exclusive. Hourly decisions execute one bar later.

| Permission variant | Fold returns | Compound | Worst MDD | Turnover | Net interval EV ± SE (n) | Status |
|---|---:|---:|---:|---:|---:|---|
| All sessions | -2.84% / +1.37% / -1.00% | -2.49% | -4.89% | 123.67× | +3.99 ± 10.14 bps (68) | REJECT |
| Asia only | -1.32% / -1.44% / -1.57% | -4.27% | -3.29% | 39.33× | -12.31 ± 18.95 bps (21) | REJECT |
| Europe only | -1.07% / -0.48% / -0.66% | -2.19% | -2.17% | 25.00× | -7.22 ± 18.09 bps (15) | REJECT |
| US only | **+0.75% / +4.79% / -0.51%** | **+5.04%** | -2.52% | 44.00× | **+29.65 ± 19.52 bps (23)** | REJECT |
| Overnight only | -1.28% / -1.38% / +1.67% | -1.02% | -1.93% | 17.00× | -3.40 ± 21.11 bps (9) | REJECT |

The strongest location interaction is US HVN-only: folds **-0.40%, +2.40%, +1.96%**, compound **+3.99%**, worst DD **-2.21%**, and descriptive EV **+40.67 ± 29.39 bps (n=13)**. US LVN-only is **+0.90%, +1.67%, -0.54%**, compound **+2.03%**, EV **+17.48 ± 15.76 bps (n=21)**. Both fail the three-positive-fold gate, and the small, serially dependent samples do not establish a session edge.

### Frozen causal session-EV scaling

Session EV samples are next-12-bar returns less a standardized 20 bps round trip, must mature before fold start, and are frozen during the scored fold. Estimates shrink toward the prior global EV with 40 samples; scaling is nonnegative and capped at one.

| Variant | Fold returns | Worst MDD | Turnover | Status |
|---|---:|---:|---:|---|
| No session scaling | -2.83% / -12.88% / -18.80% | -19.18% | 403.50× | REJECT |
| Shrinkage session scaling | -0.73% / -5.44% / -5.53% | -7.05% | 122.49× | REJECT |
| Session risk-off | 0.00% / 0.00% / 0.00% | 0.00% | 0.00× | REJECT |

All frozen 80% lower bounds are negative, so the risk-off variant holds cash; zero is not a positive return. Calibration MAE is **0.19%, 0.13%, 0.18%**, RMSE **0.27%, 0.15%, 0.22%**, and combined nominal 80% interval coverage **75%, 75%, 50%** across folds. The US prior estimate changes from **-0.26%** before fold 1 to **-0.03%** before fold 2 and **-0.09%** before fold 3, while realized US EV is **+0.26%, -0.24%, -0.35%**. This instability rejects post-hoc US allocation despite the separate session-profile lead.

## Accepted, rejected, and descriptive-only findings

| Claim | Current status | Reason |
|---|---|---|
| Any deployable profile–momentum portfolio | **REJECTED** | No current fixed experiment passes all three net folds, MDD, and applicable rails |
| LVN recovery timing | **REJECTED** | At most 2/3 strictly positive folds |
| HVN acceptance/rejection | **REJECTED** | 0/3 positive for every variant; worst MDD below -20% |
| Profile–trend ensemble | **REJECTED** | No profile variant has three positive folds; some also breach MDD gate |
| EV/inventory sizing | **REJECTED** | Every fold negative and exposure violations remain |
| Risk overlays | **REJECTED after audit** | Defensive has 3/3 positive and shallow MDD, but nonzero exposure violations; former ACCEPT invalidated |
| Session profile permission | **REJECTED** | No session variant has three positive folds |
| Session EV scaling/risk-off | **REJECTED** | Scaled variants are negative; cash returns are zero, not positive |
| LVN matched-control improvement | **Promising descriptive lead** | `lvn_fill_support` delta is +8.39%, +8.36%, +7.38%, but absolute folds fail |
| HVN restraint | **Promising descriptive lead** | All four HVN rules beat matched controls in every fold and reduce turnover, but remain deeply negative |
| US HVN interaction | **Promising descriptive lead** | +40.67 ± 29.39 bps with n=13 and only 2/3 positive folds; high uncertainty |
| Shrinkage sizing | **Promising risk lead** | Losses, MDD, turnover, and violations fall materially, but no fold is positive and violations are nonzero |
| Corrected defensive overlay | **Strongest operational lead, not accepted** | +4.35%, +5.12%, +0.57% and -3.93% worst MDD, but 840/821/1,444 violations |

## Strongest remaining leads and required evidence

1. **Make defensive overlay rails real rather than aspirational.** Required evidence: a separately predeclared replay with the corrected holdings ledger, old-holdings/new-target return ownership, next-bar fills, every cost point in equity/MDD, charged terminal liquidation, no free rebalancing, and **zero** pre- and post-execution exposure violations in each fold. It must retain strictly positive net returns in all three folds and worst MDD ≥ -20%.
2. **Retest LVN incremental value without changing the upstream trend contract.** Required evidence: one frozen profile construction and one matched no-profile control on identical folds. The profile variant must preserve the observed three-fold positive delta and, more importantly, produce three positive absolute net folds with worst MDD ≥ -20%.
3. **Treat US HVN behavior as a hypothesis only.** Required evidence: a later, untouched chronological sample with predeclared UTC boundaries and HVN rule, adequate event count materially above the current n=13, and three positive net folds. Session selection may not be fitted on the present scored folds.
4. **Retain shrinkage only as magnitude control.** Required evidence: causal forecasts built solely from matured observations, calibration on untouched data, zero sign reversals, zero rail violations, and positive net folds. Lower loss dispersion alone is insufficient.

## Disciplined next experiment: buffered defensive-rail replay

Run exactly one new fixed configuration, not a parameter sweep:

- Freeze the corrected `overlay_defensive` upstream score, 48 completed 300-tick profile, 576-bar decision schedule, edge gate/tilt, 24% annual volatility target, correlation strength 1.00, 12% inventory step, -6%/-12% soft/hard drawdown thresholds, next-bar execution, and 10 bps one-way cost.
- Keep the **acceptance rails** unchanged at 30% single asset, 70% gross, and 30% absolute net. Use predeclared **target buffers** of 28.5% single asset, 66.5% gross, and 28.5% absolute net (95% of each rail) at scheduled trades. A marked breach is still a violation; do not erase it with a same-bar rebalance.
- If a market mark breaches an acceptance rail, queue a risk-reducing order for the next bar VWAP, charge its turnover, and never increase another position to compensate. Preserve sign: the overlay may shrink or zero an upstream position, never reverse it.
- Evaluate the same three chronological folds independently from $100 cash and force-liquidate each at the final VWAP. Report every market-mark and post-cost equity point, peak gross/net/asset exposure, violation timestamps and magnitudes, queued reductions, turnover, costs, return, and MDD.
- **Single pass/fail gate:** all three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations. Any violation rejects the configuration even if immediately corrected. Do not select a different buffer from these folds.

This experiment directly tests the sole failed gate of the strongest corrected lead without mixing in session selection, LVN tuning, or a new alpha model. If it fails, the defensive overlay remains rejected; the next evidence must come from an untouched period rather than another in-sample rail adjustment.

## Reproduction commands

From the repository root, the following scripts regenerate each source Markdown/JSON pair. They are listed for reproducibility and were not rerun for this synthesis:

```bash
python3 momentum_portfolio/lvn_trend_study.py
python3 momentum_portfolio/hvn_acceptance_study.py
python3 momentum_portfolio/profile_trend_ensemble.py
python3 momentum_portfolio/ev_inventory_study.py
python3 momentum_portfolio/profile_risk_overlay_study.py
python3 momentum_portfolio/session_profile_study.py
python3 momentum_portfolio/session_ev_study.py
```

Reproduction is not acceptance: only outputs produced with the corrected execution-accounting semantics and passing the complete three-fold/MDD/exposure gate may supersede this program decision.


## 2026-08-10 evidence update: buffered replay and frozen untouched window

### Corrected, twice-audited buffered defensive replay

The one predeclared 95%-buffer replay has now been completed with the corrected holdings ledger, old-holdings/new-target return ownership, next-close fills, charged turnover and terminal liquidation, and exposure checks at every market mark and post-cost state. No alternative buffer was selected after observing the folds.

| Fold | Fixed period UTC | Net return | MDD | Exposure violations |
|---:|---|---:|---:|---:|
| 1 | 2026-01-30 18:40 to 2026-02-19 21:30 | +4.50% | -3.88% | 0 |
| 2 | 2026-02-19 21:30 to 2026-03-12 13:35 | +5.04% | -1.91% | 0 |
| 3 | 2026-03-12 13:35 to 2026-04-01 00:00 | +0.42% | -2.37% | **16** |

This result is **REJECT**, despite three strictly positive net folds and worst MDD of **-3.88%**. Fold 3 records **16 single-asset rail violations** against the unchanged 30% limit: 10 at market marks and six immediately post-cost, with a peak single-asset exposure of **0.30175537** and 10 next-VWAP reduction queues. A queued correction does not erase the observed breach, and the program requires zero violations. The buffers therefore reduced the former violation count but did not make the defensive rails fully effective; the in-sample configuration remains rejected and must not be retuned on these folds.

### Outcome-sealed external replay manifest

The next evidence window is frozen before outcome construction. **April 2026 is acquisition and warmup only**: `2026-04-01T00:00:00Z` through `2026-05-01T00:00:00Z`. Scoring is fixed at `2026-05-01T00:00:00Z` through `2026-08-01T00:00:00Z` (end exclusive), with immutable monthly folds:

1. May: `2026-05-01T00:00:00Z` to `2026-06-01T00:00:00Z` (end exclusive).
2. June: `2026-06-01T00:00:00Z` to `2026-07-01T00:00:00Z` (end exclusive).
3. July: `2026-07-01T00:00:00Z` to `2026-08-01T00:00:00Z` (end exclusive).

The selected source is the complete four-symbol **Binance Vision USD-M perpetual-futures daily `aggTrades`** set for BTCUSDT, ETHUSDT, SOLUSDT, and HYPEUSDT. Kraken was not selected because no all-four-symbol Q2/Q3 2026 raw-trade objects are available there. The manifest pins every daily object key, compressed byte count, ETag, timestamp/side semantics, and schema. Warmup plus scoring comprises **488 ZIPs** (122 per symbol), **5,520,453,662 compressed bytes / 5.141 GiB**; the scored May–July subset comprises **368 ZIPs** (92 per symbol), **4,237,774,696 compressed bytes / 3.947 GiB**. All required objects are present.

The probed seven-column schema is `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker`. It is mechanically compatible with Unix-aligned five-minute VWAP, base-volume, and signed-flow construction: VWAP is `sum(price*quantity)/sum(quantity)`, and aggressor flow treats `is_buyer_maker=false` as positive quantity and `true` as negative quantity. It is also mechanically compatible with causal 300-count profiles after a stable `(transact_time, agg_trade_id)` sort, complete sequential groups of 300, removal of the trailing partial group, and admission only after the final timestamp. It is **not semantically source-identical** to the prior Kraken work: one Binance aggTrade may aggregate several fills from one taker order at one price, and venue, futures contract, basis, and flow population differ. The replay must therefore call these **300-aggTrade profiles**, not 300-Kraken-print profiles.

As of this update the scored window remains **UNSEEN**: no scored bars, returns, strategy states, positions, trade counts, or P&L have been produced or inspected. The exact next step is to acquire only the 488 pinned archives and their adjacent Binance `.CHECKSUM` files, verify every checksum before parsing, use April solely to initialize the frozen causal construction, and then run one unchanged external replay across the fixed May, June, and July folds. All three fold artifacts must be produced before any outcome is inspected; object substitutions, boundary movement, buffer changes, and intermediate outcome-driven tuning are prohibited.

## 2026-08-10 evidence update: completed frozen Binance external replay

The previously frozen `buffered_overlay_defensive` configuration was replayed once and unchanged. April 2026 initialized causal indicators only; May, June, and July were scored as independent simulations, each reset to **$100 cash and zero inventory** and each charged terminal liquidation. The causal signal, dollar-holdings ledger, target buffers, costs, rails, queued reductions, and simulator were imported unchanged, and no alternative configuration or parameter sweep was evaluated.

| Fold | Owned close interval UTC | Net return | MDD | Turnover | Cost | Trades | Exposure violations |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `2026-05-01T00:00:00Z` to `2026-06-01T00:00:00Z` (exclusive) | **+0.89%** | **-6.10%** | 7.2204× | $0.7073 | 41 | **53** |
| 2 | `2026-06-01T00:00:00Z` to `2026-07-01T00:00:00Z` (exclusive) | **-8.15%** | **-10.68%** | 5.5085× | $0.5281 | 34 | **50** |
| 3 | `2026-07-01T00:00:00Z` to `2026-08-01T00:00:00Z` (exclusive) | **-1.89%** | **-4.07%** | 5.7074× | $0.5587 | 32 | **45** |

The exact all-fold gate remained: **all three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations**, with every condition required. Only one fold was positive, so the return condition **FAILS**; worst MDD was **-10.68%**, so the drawdown condition **PASSES**; and the **148** total exposure violations make the zero-violation condition **FAIL**. The overall frozen external result is therefore **FAIL — REJECT**.

This is a cross-source external stability test, not a source-identical continuation of the Kraken studies. The source is Binance Vision USD-M perpetual-futures `aggTrades`, not Kraken prints. Each profile uses exactly 48 prior completed sequential **300-aggTrade** groups, admitted only after each group’s final transaction timestamp. One Binance aggTrade can aggregate multiple fills from one taker order at one price, and the venue, futures contract, basis, and flow population differ from Kraken. The unchanged mechanics make the test informative about external stability, but the Binance folds must not be treated as 300-Kraken-print profiles or ranked as another identical-sample Kraken backtest.

The published provenance records verification of **488/488** archive checksums before parsing, assessment-file SHA-256 `64679c378e3a7a372df89d20790dcdc939d68f39051df4d256455d476c77149a`, canonical manifest fingerprint `a48580ae89300086a429dbaf8fdaad25fa9f71f111202edfa3e485c382f52021`, and complete per-object checksums in `frozen_external_replay.json`. The regenerated replay completion was recorded after all folds and before publication as `2026-08-10T00:33:34Z`. This supports archive identity and reproducibility, but it does not cure the process-seal limitation: the pre-run chronology had neither an immutable external timestamp nor a committed assessment hash before outcome generation. The run is outcome-sealed by documented process, **not cryptographically timestamp-proven**; the exact original replay completion time was not recorded in-result, and no retroactive trusted timestamp is asserted.

### Program decision after external evidence

The promising in-sample defensive lead did **not** survive external stability testing. Its earlier three positive buffered folds and shallow drawdown did not generalize: the frozen Binance replay delivered **+0.89%, -8.15%, and -1.89%**, only one positive fold, while also recording 148 rail violations. The profile–momentum program remains **REJECTED FOR DEPLOYMENT**. May–July 2026 are now consumed scored evidence and the defensive configuration **must not be retuned on these folds**; changing buffers, rails, profile settings, source handling, or boundaries in response to this outcome would be in-sample fitting rather than new external validation.