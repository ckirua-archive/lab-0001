# Untested-zone experiments

This document specifies research experiments, not a claim that any zone is predictive.
Every result is estimated separately for USDⓈ-M (`um`) and COIN-M (`cm`), then reported
separately by symbol.  They are never pooled merely because their prices share a ticker;
any later pooled result must use an explicitly documented, dimensionless normalization.

## Common causal dataset

### Sources and clock

The canonical zone record is `UntestedZone` / `untested_zones`, keyed by venue,
`market_type`, `symbol`, and `zone_id`.  The fields used are `zone_type`,
`created_time_ms`, `origin_session_id`, `low_price`, `high_price`, `fill_fraction`,
`filled_time_ms`, `time_to_fill_ms`, `filled_low_price`, and `filled_high_price`.
The corresponding closed `profiles` record supplies `profile_id`,
`window_start_time_ms`, `window_end_time_ms`, and `poc_price`; its native histogram
(`price_base_qty` for UM and `price_contracts_qty` for CM, represented by
`profile_cells` in the table contract) audits the profile range and tail construction.

Prices and returns come from ordered `raw_trades.event_time_ms`, `price`, and
`trade_id`, using `trades` unless the explicitly labelled `aggTrades` fallback is the
sole dataset for that market/symbol/date.  Never mix `trades` and `aggTrades` within a
calculation.  One-minute research bars are formed causally from those executions:
`close` is the last trade price at or before the bar end, and `low`/`high` are the
minimum/maximum execution prices in that completed bar.  A missing-close bar is not
forward-filled; it creates no decision row or target endpoint.

For each completed bar ending at time $t$, let $m_t$ be its close.  A feature snapshot
is made only after that bar is complete.  Its outcomes start with the next completed
bar, strictly after $t$.  At zone creation, the first admissible decision is likewise
the first completed one-minute bar whose end is strictly after `created_time_ms`.
Thus the profile that created a zone, its closing range, and its final POC can define a
zone but cannot fill or predict it retrospectively.

The tracker must be replayed in chronological order.  It first applies a completed
profile's range to zones already live and only then creates zones from that profile.
No row may use a zone whose `created_time_ms >= t`, final `filled_time_ms`, final
`fill_fraction`, or any later profile/VWAP value as a feature at $t$.  A raw
availability gap is a censoring/coverage fact, not a zero-volume or no-fill interval.

### Mechanism-specific construction (never pool the mechanisms)

* **Naked POC (`naked_poc`)** — create one point zone
  $[L,U]=[\mathrm{poc},\mathrm{poc}]$ only when its originating profile closes.  A
  later completed bar with $L\leq\mathrm{low}\leq U$ or
  $L\leq\mathrm{high}\leq U$ (equivalently, a range intersection) fills it.  Its
  partial and full events are therefore identical.
* **Gap (`gap`)** — after a current profile closes, compare its executed profile range
  with the immediately preceding *completed* profile range for the same market type
  and symbol.  If the ranges are disjoint by at least the configured
  `minimum_gap`, create the inclusive interval between their adjacent endpoints.  A
  gap is not entered at the earlier session close or during the current session that
  reveals it.  It is partially filled when a later completed bar intersects a
  previously uncovered part of the interval; it is fully filled when the union of
  post-creation intersections covers $[L,U]$.
* **Tail (`tail`)** — after profile close, create the low and/or high interval made of
  the configured `tail_thickness` adjacent native price levels at a profile edge,
  only when that entire interval is strictly beyond the profile POC.  It is a separate
  zone even if it lies near an nPOC.  Partial and full fills use the same union-of-bar-
  ranges rule as a gap.

The primary detector configuration is `tail_thickness=1` and
`minimum_gap=1 * native_tick_size`.  A `minimum_gap` of zero is not a valid primary
research setting because merely adjacent session ranges would be labelled a gap.  The
sensitivity grid is tail thickness $\{1,2\}$ native price levels and minimum gap
$\{1,2,5\}$ native ticks.  A configuration is rerun from its own causal profile
stream; it is not inferred from a zone's eventual fill.

At a decision time $t$, zone $z$ is **live** iff all of the following are true using
only records through $t$:

1. `created_time_ms < t`, it has the same venue/market/symbol as the decision, and it
   was not created by the session whose range is being evaluated;
2. its replayed covered union is not all of $[L_z,U_z]$ (`fill_fraction < 1`);
3. $m_t<L_z$ or $m_t>U_z$; and
4. a complete one-minute bar ending at $t$ and all required prior source coverage are
   available.

The primary analysis additionally requires `fill_fraction = 0`, so “untested” means
unrevisited rather than merely not fully filled.  A clearly labelled secondary analysis
allows $0 < \text{fill_fraction} < 1$ and asks only about *remaining* full fill; it
never relabels a partially filled range as naked.  A zone contributes one risk-set row
at creation for the cohort analysis and one row per eligible landmark for conditional
hazards; standard errors cluster by `zone_id` and by symbol-day so repeated landmarks
are not treated as independent zones.

For an outside price define the nearest boundary

$$
n_{zt}=\begin{cases}
L_z,&m_t<L_z\\
U_z,&m_t>U_z,
\end{cases}\qquad
s_{zt}=\operatorname{sign}(n_{zt}-m_t),\qquad
d_{zt}=10^4\frac{|n_{zt}-m_t|}{m_t}.
$$

`reference_price` is the POC for a point zone and a documented canonical level for a
range, but **distance to a range uses $n_{zt}$, not its midpoint**.  Primary distance
bins are $[0,5)$, $[5,15)$, $[15,50)$, $[50,150)$, and $[150,\infty)$ basis points;
age bins $[0,1)$, $[1,4)$, $[4,24)$, $[24,120)$, and $[120,720]$ hours, where
$\mathrm{age}_{zt}=(t-\mathrm{created\_time\_ms})/3{,}600{,}000$.  Zones older than
30 days leave the primary risk set and are right-censored, not assigned a no-fill.

All reports show (i) the full 24-hour market, (ii) the originating profile session,
and (iii) decision-time membership in each named `asia`, `london`, `cme`, and
`new_york` `SessionWindow`.  The named windows may overlap, so they are separate,
non-exclusive strata—not rows to sum.  Market type, symbol, origin-session, and
decision-session are never silently averaged.

`raw_depth_samples` may be used only as a *liquidity-condition* stratum: completed
sample age (at most five minutes) and the within-market/symbol/day quartile of
`bid_quote_qty + ask_quote_qty` at one fixed reported `book_depth`.  It is never
interpreted as L2, BBO, spread, queue, price-level depth, cancellation flow, or limit
fill evidence.  Missing/stale depth produces an `unknown` stratum; it does not become
zero depth.  It is not required for the primary experiment.

## Experiment A — fill rates and time to fill

Run this experiment three times, once each for `naked_poc`, `gap`, and `tail`; do not
fit a shared type coefficient or report a pooled fill rate.

### Targets

For every zone cohort and each eligible landmark, replay the later one-minute bar
ranges exactly as the tracker does.  For horizons
$H\in\{1\mathrm{h},4\mathrm{h},24\mathrm{h},7\mathrm{d},30\mathrm{d}\}$, estimate:

* $Y^{\mathrm{partial}}_{z,t,H}=1$ when a later bar before or at $t+H$ first adds any
  positive previously uncovered intersection to $[L_z,U_z]$;
* $Y^{\mathrm{full}}_{z,t,H}=1$ when the covered union first equals $[L_z,U_z]$ by
  $t+H$; and
* the time from $t$ to each event.

For a naked POC, partial equals full by definition.  For gaps and tails, a partial
fill is an intermediate multistate transition, not a censoring event: it remains at
risk for full fill until full coverage, censoring, or the horizon.  Report the
conditional cumulative incidence of first partial and of full fill, the median time
where estimable, and the fraction of partial events that subsequently become full
within the same horizon.  Do not call a bar that merely approaches a zone a fill.

The creation-cohort estimate starts at `created_time_ms`; its first observable event
can occur only on a later bar.  The landmark estimate starts at $t$ and conditions on
its exact age/distance bin.  The latter answers “given this still-live zone now,” while
the former answers the unconditional fate of newly created zones; neither substitutes
for the other.

### Estimands, baselines, and expectation

The descriptive baseline is the type-, market-, symbol-, and origin-session-specific
Kaplan–Meier/Aalen–Johansen curve from creation.  For partial fill, full fill before a
first partial transition is a competing transition (and is reported separately); for
full fill, partial is an intermediate state, not a competing risk.  Analysis-ending
coverage loss, the 30-day administrative boundary, and a zone still live at the
horizon are right-censoring.  Censoring dates and reasons are tabulated.  No terminal
observation is converted to a negative label.

The conditional baseline is a discrete-time cause-specific hazard model with only
market/symbol fixed effects, origin and decision-session strata, calendar-month fixed
effects, realized trailing 60-minute volatility, and the causal POC/VWAP controls
defined below.  Fit separate models for partial and full targets.  Compare it with the
same model plus categorical age and distance bins (and remaining unfilled fraction in
the partial-state sensitivity).  The POC/VWAP comparison is a genuine incremental
question: it asks whether a live zone's own age/distance predicts its future fill after
ordinary POC/VWAP proximity, not whether the same historical data can rediscover its
origin profile.

At $t$, `poc_t` is the POC of the most recently **closed** profile, and `vwap_t` is the
running VWAP of executions from the current profile/session start through $t$; both
are computed only from trades at or before $t$.  The baseline controls are their signed
basis-point distances from $m_t` and missingness indicators.  If no current-session
trade has occurred, VWAP is missing and the row is excluded from the primary
incremental comparison rather than forward-filled.  This does not use a completed
future session VWAP.

The nPOC primary alternative is one-sided: among young, nearby, untested nPOCs, the
added zone terms increase the 24-hour full-fill hazard/cumulative incidence.  It is a
testable magnet hypothesis, not an assumed fact.  For gaps and tails the primary
alternative is two-sided: age/distance may change partial or full fill in either
direction relative to the POC/VWAP baseline.  All mechanisms still report the full
horizon curve, rather than selecting only the best horizon.

### Parameter selection, validation, and rejection

The preregistered primary cell is a one-minute landmark, age under 24 hours, distance
under 15 bp, primary detector settings, and $H=24$ hours.  The above horizon,
distance, age, detector, and one-versus-five-minute-landmark grids are sensitivity
analyses.  Tune only on the validation block using Brier score for cumulative
incidence and integrated Brier score for time-to-event estimates.  Apply Benjamini–
Hochberg at 5% separately to the non-primary horizon/bin/grid tests within each
mechanism and market type.

Use expanding walk-forward folds.  In each fold, use the first 180 calendar days for
training, the next 30 for validation, and the next 30 for testing, then advance the
validation/test boundary by 30 days.  Because the maximum target horizon is 30 days,
only decision/creation rows whose entire target or censoring follow-up ends inside
that block are used to fit or tune that block.  The chronological tracker may carry
older live zones into a later block, but its state at each test time is replayed only
from earlier records.  There is no random split, post-fill filtering, or imputation of
unobserved outcomes.  Aggregate out-of-sample predictions only after all folds.

For the nPOC primary alternative, reject the directional fill hypothesis when the
clustered, fold-respecting 95% one-sided upper confidence bound for the incremental
24-hour incidence is $\leq0$; do not call it supported unless the lower bound is
$>0$ and out-of-sample Brier score improves over the POC/VWAP baseline.  For gap and
tail two-sided alternatives, reject a directional claim unless the adjusted 95%
confidence interval excludes zero, its sign is consistent in at least two test folds,
and Brier score improves.  A result that only improves in a depth stratum, one
market type, or an optimized detector setting is descriptive and not a general zone
finding.

There is no executable trade or transaction-cost claim in a fill-rate experiment.
For adverse-selection context, report, before each partial/full event or censoring,

$$
A_{z,t,H}=\max_{u\in(t,\min(T_{event},t+H)]}
\left[-s_{zt}\log\left(\frac{m_u}{m_t}\right)\right],
$$

using completed-bar closes only.  This is the maximum move away from the zone before
its event, not an inferred limit-order loss.  It prevents a high fill rate reached only
after a large adverse excursion from being mistaken for a safe quoting outcome.

## Experiment B — conditional drift toward a live zone

Again run independent nPOC, gap, and tail experiments.  The unit is an eligible
one-minute landmark $(z,t)$ defined above; the primary sample has `fill_fraction=0`
and price outside the interval.  If several zones of the same mechanism qualify at a
time, retain one deterministic candidate—the smallest $d_{zt}$, then oldest
`created_time_ms`, then lexical `zone_id`—so one market observation is not copied into
several same-type labels.  A secondary *nearest-live-zone* analysis can compare
mechanisms, but must retain a separate coefficient and separate report for each type.

### Target and causal feature set

For $H\in\{5\mathrm{m},15\mathrm{m},60\mathrm{m},240\mathrm{m}\}$, the primary
continuous target is the signed future return

$$
R_{z,t,H}=s_{zt}\log\left(\frac{m_{t+H}}{m_t}\right).
$$

Positive values move toward the nearest zone boundary.  The companion hit target is
$\mathbb{1}\{\text{a post-}t\text{ bar intersects }[L_z,U_z]\text{ by }t+H\}$.
The adverse-selection target is

$$
A^{\mathrm{drift}}_{z,t,H}=\max_{u\in(t,t+H]}
\left[-s_{zt}\log\left(\frac{m_u}{m_t}\right)\right].
$$

A fixed horizon is retained even when a fill happens earlier; the later return is not
replaced with the fill price.  This distinguishes an initial attraction from a target
that is touched and immediately traversed.  Rows with a missing $m_{t+H}$ or incomplete
execution coverage in $(t,t+H]$ are censored/excluded before model fitting, never
labelled zero.  The hit target follows the same partial/full definitions from Experiment
A and is reported for both first partial and full range fill.

The zone feature vector is its categorical age and distance bins, side
$s_{zt}$, `low_price`, `high_price` range width in bp, origin-session, and (only in the
explicit secondary analysis) current `fill_fraction`.  Inputs are captured at $t$;
no future zone update is joined back.  The realized-volatility control is the standard
deviation of one-minute log returns in $(t-60\mathrm{m},t]$.

The baseline regression/classifier uses market/symbol, calendar-month, origin and
decision-session strata, trailing volatility, signed distance to the most recently
closed POC, and signed distance to the running session VWAP.  For the comparison,
orient the last two by $s_{zt}$, e.g.
$s_{zt}10^4(\mathrm{poc}_t-m_t)/m_t$, so positive means that the ordinary anchor agrees
with the candidate-zone direction.  The augmented model adds the zone feature vector.
Use the same rows and folds for both models.  Incremental value requires an
out-of-sample improvement in mean squared error for $R$, log loss/Brier score for hit,
and a positive net directional return after the cost treatment below; a coefficient or
in-sample $R^2$ alone is insufficient.

The nPOC primary alternative is one-sided: nearby, young, untested nPOCs have
$E[R_{z,t,60m}]>0$ after the POC/VWAP baseline.  Gap and tail alternatives are
two-sided: their sign is intentionally not asserted in advance, because a gap may
continue rather than fill and a profile edge may reject rather than shave.  Every drift
report includes mean $R$, hit probability, and the 50th/90th/99th percentiles of
$A^{\mathrm{drift}}$, split by the prescribed distance/age/session/market strata.

### Execution treatment, validation, and rejection

This is a markout test, not evidence that historical passive orders would have filled:
the available data do not contain BBO, queue position, L2 changes, or order-level
fills.  For a deliberately conservative *marketable* directional translation only,
subtract a round-trip all-in cost $c\in\{0,2,5,10\}$ bp from the signed return,
$R^{net}=R-c/10^4$.  Fees/slippage are sensitivity assumptions, not estimates from
`bookDepth`; no passive-fill P&L is reported.  Aggregate depth may be used only in the
liquidity strata defined above and never to reduce $c$ by pretending it is a spread.

Use the same 180-day expanding train, 30-day validation, and 30-day test walk-forward
scheme as Experiment A, except decisions must have their 240-minute endpoint inside
their own block.  Select regularization and any bin-encoding choice by validation
mean squared error/log loss; retain the predeclared primary one-minute, $H=60$ minute,
age-under-24-hour, distance-under-15-bp cell.  Estimate uncertainty with a moving-block
bootstrap resampling whole symbol-UTC-day blocks within each test fold, preserving the
time ordering, and combine fold estimates only after prediction.

Reject the nPOC directional drift hypothesis if its 95% one-sided out-of-sample upper
confidence bound for incremental mean $R_{60m}$ is $\leq0$, or if the lower confidence
bound for mean $R^{net}$ is not positive at the 5-bp round-trip cost while the
POC/VWAP baseline is not improved.  For gap and tail, do not claim either direction
unless the augmented model's adjusted two-sided 95% interval excludes zero, the sign
replicates in at least two test folds, and both the POC/VWAP baseline improvement and
5-bp net-return lower bound are positive.  Apply 5% Benjamini–Hochberg correction to
secondary horizon/bin/detector tests separately by zone mechanism and market type.
Failure of these criteria is a rejected trading-signal claim, not proof that zones do
not exist or that their descriptive fill curve is zero.
