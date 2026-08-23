# Profile and VWAP hypotheses

This document specifies experiments; it does **not** assert that any profile or VWAP
edge exists.  Each experiment is run independently for every
`(venue, market_type, symbol, volume_unit)`.  USDⓈ-M (UM) and COIN-M (CM) results,
parameter choices, and training sets are never pooled.  A later comparison may convert
to a deliberately named common notional, but this specification does not do so.

## Common event-time protocol

### Canonical inputs and decision observations

Use the following Phase 0 fields, always constrained by the full identity prefix
`(venue, market_type, symbol)`:

| Object | Canonical fields used |
| --- | --- |
| Executions | `raw_trades.event_time_ms`, `trade_id`, `price`, the native volume field (`base_qty` for UM; `contracts_qty` for CM), and `aggressor_side` |
| Completed profile | `profiles.profile_kind`, `session_id`, `start_time_ms`, `end_time_ms`, `volume_unit`, `value_area_fraction`, `poc_price`, `vah_price`, `val_price`, `total_volume`; `profile_cells.price`, `volume`, and `volume_unit` |
| Live session VWAP | `vwap_bands.vwap_kind`, `session_id`, `start_time_ms`, `end_time_ms`, `volume_unit`, `vwap_price`, and `weighted_stddev` |
| Optional liquidity condition | `raw_depth_samples.event_time_ms`, `book_depth`, native bid/ask quantities, and `depth_kind` |
| Optional slow-risk strata only | `raw_open_interest_funding.event_time_ms`, `observation_kind`, native OI fields, `funding_rate`, and `funding_time_ms` |

The default flow source is `raw_trades` with `source_dataset = 'trades'`.  An
`aggTrades` experiment is a separately labelled robustness run; it is never combined
with `trades`.  The selected native volume field must be present and strictly positive
on every contributing trade.  A profile/VWAP must use that same volume unit.

For a named session family $g \in \{\text{asia},\text{london},\text{cme},\text{new_york}\}$,
use the versioned Phase 0 calendar and its half-open interval $[S_g,E_g)$.  A prior
profile for a session instance is the immediately preceding **completed** instance of
the same family $g$, with end $E_{g,-1}\leq t$.  It is calculated from exactly its
`profile_cells` in $[S_{g,-1},E_{g,-1})$, and is usable only at and after
$E_{g,-1}$.  Do not substitute an overlapping named session, a current-session final
profile, or a composite whose end is after $t$.

Create candidate decision times on the UTC five-minute grid while $S_g+60$ minutes
$\leq t < E_g-H_{\max}$; $H_{\max}=60$ minutes.  At each $t$, let $P_t$ be the price
of the last accepted execution with `(event_time_ms, trade_id)` strictly before $t$.
Let $P_{t+h}$ be the analogous last execution strictly before $t+h$ and at or after
$t$.  The latter must exist; otherwise the observation is ineligible.  Ties are ordered
by `trade_id`.  This makes the entire feature set available before the decision and
keeps a trade at $t$ out of the decision snapshot.

For horizon $h$, define the log return in basis points and the native-volume aggressive
flow imbalance:

$$
r_{t,h}=10{,}000\log(P_{t+h}/P_t),\qquad
I_{t,h}=\frac{V^+_{[t,t+h)}-V^-_{[t,t+h)}}{V^+_{[t,t+h)}+V^-_{[t,t+h)}}.
$$

Here $V^+$ and $V^-$ are respectively `aggressor_side = buy` and `sell` volumes,
and the target is missing if their denominator is zero.  No bar close, profile,
VWAP, depth record, OI record, funding record, or trade with timestamp at or after $t$
may enter a feature at $t$.

Use horizons $h\in\{5,15,30,60\}$ minutes unless a test narrows them explicitly.
Candidate observations may overlap; report block-bootstrap 95% confidence intervals
by resampling whole session instances (not individual rows), and report the effective
number of session blocks.  Do not treat overlapping rows as independent evidence.

### Costs, adverse selection, and unavailable ancillary sources

Price-only results are not a claim about passive fills: Vision `bookDepth` is sampled
aggregate depth, not L2, a price ladder, BBO, or a reconstructable spread.  Every
hypothetical directional result therefore uses execution-to-execution return and reports
net return under an all-in **per-side** cost $c\in\{1,2.5,5,10\}$ bp:

$$
R^{\mathrm{net}}_{t,h}(s,c)=s r_{t,h}-2c,\quad s\in\{-1,+1\}.
$$

It includes both entry and exit; it does not claim a maker fill, queue position, or
realized quoted spread.  Directional adverse selection is reported as
$A_{t,h}=I_{t,h}r_{t,h}$, in bp: positive values mean the next net aggressive flow and
price move agree, which is adverse to a stale quote on the consumed side.  For
spread-width tests also report $|r_{t,h}|$ and realized path volatility; neither is
mislabelled as a fill simulation.

A depth condition may be used only when the latest sample at the selected `book_depth`
has `event_time_ms` in $[t-a,t)$, `depth_kind = sampled_aggregate`, and both selected
native bid/ask quantities are non-null.  Define
$D_t=(B_t-A_t)/(B_t+A_t)$ and $L_t=\log(B_t+A_t)$, where $B_t,A_t$ are aggregate
quantities in the market's native unit.  It is a liquidity *condition* only; do not
infer best bid/ask, quoted spread, individual levels, queue position, adds, or cancels.

OI, funding, and liquidation data are not needed by the four primary features.  If an
implementer adds them as a reported stratification, attach only the latest source-rate
observation published before $t$ and record its age.  Exclude an observation from that
stratum when the source is unavailable, invalid, absent, or older than the predeclared
age cap; never encode missing/stale data as zero.  Report the unstratified result
separately rather than silently dropping it.

### Parameter selection and walk-forward evaluation

All grids below are finite and precommitted.  Within each training fold, select one
parameter tuple by the experiment's explicitly stated primary selection score; ties go
to the smaller horizon, then the smaller distance/band threshold, then the
lexicographically first remaining tuple.  Freeze it for the following test fold.  The
other horizons and all other metrics are confirmatory only.  Report every grid member,
not only the winner.

Use rolling UTC-day folds: 180 complete UTC days for training, one complete UTC day as
an embargo, then 30 complete UTC days for testing; advance the test start by 30 days
and retain a trailing 180-day training window.  Drop a training decision whose target
window reaches the embargo, and drop a test decision whose target extends past the test
window.  Run only when at least four test folds and at least 30 eligible session blocks
per fold exist.  Pool only the frozen, out-of-sample predictions for the final estimate.
A parameter set is viable only if it clears its stated rejection rule in the pooled OOS
sample **and** has the expected sign in at least three of four OOS folds.

## H1 — Prior value-area location conditions flow and adverse selection

**Question.** Does location near a completed prior session's VAH or VAL condition the
next flow, adverse-selection pressure, and volatility strongly enough to justify a
separate inventory/skew state?

**Feature and eligibility.** Let $W=\mathrm{VAH}-\mathrm{VAL}$ of the prior profile.
Require $W>0$, `value_area_fraction` equal to the grid value, profile total volume
positive, and $P_t$ available.  For boundary fraction $b$, define

$$
X^{\mathrm{VAH}}_t=1\{|P_t-\mathrm{VAH}|\le bW\},\qquad
X^{\mathrm{VAL}}_t=1\{|P_t-\mathrm{VAL}|\le bW\}.
$$

Exclude a row that qualifies for both boundaries.  The interior control is
$|P_t-\mathrm{VAH}|>2bW$ and $|P_t-\mathrm{VAL}|>2bW$; rows in between are not used
as controls.  The primary analysis has no depth requirement.  Its liquidity-conditioned
replication requires the as-of depth rule above and splits $D_t$ into $D_t\le-0.25$,
$-0.25<D_t<0.25$, and $D_t\ge0.25$, while reporting missing-depth coverage.

**Targets and expectation.** At each $h$, estimate conditional means of $I_{t,h}$,
$A_{t,h}$, $|r_{t,h}|$, and the directional return $r_{t,h}$.  The directional prior is
a two-sided boundary test: near VAL, $E[I_{t,h}]>0$ and $E[r_{t,h}]>0$; near VAH, both
are negative.  The liquidity/inventory-skew claim requires elevated
$E[A_{t,h}]$ relative to the interior control, not merely a signed mean return.  The
volatility target is explicitly two-sided; either a lower or higher $E[|r|]$ is useful
only if stable OOS and economically material.

For a direct skew proxy, take $s=+1$ at VAL and $s=-1$ at VAH and report
$E[R^{\mathrm{net}}_{t,h}(s,c)]$ at every cost.  This is a conservative directional
markout proxy, not a passive-quote P&L.

**Baselines.** Compare each boundary to the interior control matched within fold on
session family, calendar weekday, and quintile of trailing 60-minute $|r|$.  Also fit,
on training only, a linear model of each target on signed normalized distance to prior
POC and trailing 60-minute realized volatility; evaluate whether adding the two boundary
indicators improves OOS mean squared error (for $I$ and $r$) or OOS pinball loss at the
90th percentile (for $|r|$).  The depth split is compared to the same boundary sample
without the split, never to invented BBO variables.

**Grid and selection score.** `value_area_fraction` $\in\{0.60,0.70,0.80\}$;
$b\in\{0.02,0.05,0.10\}$; and $h\in\{5,15,30,60\}$ minutes.  The primary horizon is
15 minutes.  Select the non-depth tuple by maximizing the equally weighted training
mean of the VAH and VAL $R^{\mathrm{net}}$ values at $c=2.5$ bp.  The
liquidity-conditioned replication then uses that frozen tuple and separately enumerates
depth maximum age $a\in\{5,30,60\}$ seconds and every `book_depth` value present for at
least 95% of otherwise eligible decision times in that fold; it cannot rescue a failed
non-depth result.

**Reject H1.** Kill the VAH/VAL skew hypothesis unless at least one frozen OOS tuple has
all of: (a) both VAH and VAL flow signs as predicted in at least three OOS folds, (b) a
pooled OOS boundary-minus-control $A$ difference whose 95% block CI has a lower bound
strictly above zero, and (c) positive mean net return at $c=2.5$ bp in **both** boundary
directions.  Do not promote a volatility difference alone as a skew signal.

## H2 — Completed POC attracts low-participation excursions

**Question.** Do moves away from a completed prior POC revert or retouch the POC when
recent participation is low, rather than simply following ordinary short-horizon mean
reversion?

**Feature and eligibility.** Use the same completed prior-session profile and require
$W=\mathrm{VAH}-\mathrm{VAL}>0$.  Let
$d_t=\operatorname{sign}(P_t-\mathrm{POC})|P_t-\mathrm{POC}|/W$.  Exclude $P_t=\mathrm{POC}$.
For lookback $\ell$, let $Q_t$ be total native trade volume in $[t-\ell,t)$ and let
$M_t$ be the median volume across the nonempty, completed five-minute bins wholly within
$[t-360\text{ min},t-\ell)$.  Require at least 36 such bins, $M_t>0$, and define
$q_t=Q_t/M_t$.  An excursion is eligible when $|d_t|\ge d_{\min}$; low participation is
$q_t\le q_L$ and high participation control is $q_t\ge q_H$.  No volume from $[t,\infty)$
is used to label participation.

**Targets and expectation.** The primary target is reversion return
$Y^{\mathrm{rev}}_{t,h}=-\operatorname{sign}(d_t)r_{t,h}$; positive is movement toward
POC.  The secondary target is the indicator that any accepted execution in $[t,t+h]$
has price on or beyond POC relative to $P_t$ (a POC touch/cross); the execution at $t+h$
is included only for this path target.  Expected direction: low-participation excursions
have higher mean $Y^{\mathrm{rev}}$ and higher POC-touch probability than matched
high-participation excursions.  Report directional net return with
$s=-\operatorname{sign}(d_t)$ and every cost $c$.

**Baselines.** (1) Same-distance high-participation control.  (2) A no-POC baseline that
uses the trailing 60-minute volume-weighted mean price in place of POC but retains the
same eligibility, distance, and participation calculations.  (3) A zero-position
baseline, whose expected net return is $-2c$.  Match controls by session family,
$|d_t|$ decile, and trailing-60-minute volatility quintile.

**Grid and selection score.** `value_area_fraction` $\in\{0.60,0.70,0.80\}$;
$d_{\min}\in\{0.10,0.25,0.50\}$; $\ell\in\{5,15,30\}$ minutes;
$q_L\in\{0.50,0.75\}$; $q_H\in\{1.25,1.50\}$; and
$h\in\{5,15,30,60\}$ minutes.  The primary horizon is 30 minutes.  Select the tuple
that maximizes the training difference
$E[Y^{\mathrm{rev}}\mid q\le q_L]-E[Y^{\mathrm{rev}}\mid q\ge q_H]$.

**Reject H2.** Kill it unless at least one frozen OOS tuple has both (i) pooled OOS
$E[Y^{\mathrm{rev}}\mid q\le q_L]-E[Y^{\mathrm{rev}}\mid q\ge q_H]>0$ with a 95% block
CI whose lower bound is above zero and the expected sign in at least three folds, and
(ii) positive mean net return at $c=2.5$ bp.  Also kill the claimed *POC-specific*
mechanism if the chosen POC tuple fails to beat the trailing-volume-mean baseline in OOS
mean net return and POC-touch probability by at least one bootstrap-standard-error;
ordinary mean reversion is not a POC magnet.

## H3 — HVN/LVN location changes the required spread-risk budget

**Question.** Are locations near high-volume nodes safer for short-horizon quoting than
locations near low-volume nodes, as measured by realised volatility and markout risk?

**Feature and eligibility.** Build nodes only from the prior completed session's
`profile_cells` in the selected native unit.  Sort cells by price.  For integer $m$,
form a deterministic triangular smoothing score

$$
z_i=\sum_{j=-m}^{m}(m+1-|j|)v_{i+j},
$$

omitting out-of-range indices.  Compute empirical quantiles over the $z_i$ values of
all cells: an HVN cell has $z_i\ge Q_{q_H}(z)$ and an LVN cell has
$z_i\le Q_{q_L}(z)$.  Ties remain in both labels.  A decision is an HVN (LVN) observation
when its $P_t$ is within $\rho W$ of at least one labelled HVN (LVN) cell; if both labels
match, exclude it.  Require $W>0$, at least 20 profile cells, and a price at $t$.
There is no assumption that cells are book levels.

For the path target, partition $[t,t+h)$ into complete one-minute bins.  Require all
$h$ bins to have endpoint prices.  Let $r_{k}$ be each one-minute return in bp and
$\mathrm{RV}_{t,h}=\sqrt{\sum_k r_k^2}$.  Also measure $|r_{t,h}|$ and its conditional
90th and 95th percentiles.  Lower HVN values than LVN values are the directional
expectation.  The implied conservative gross spread-risk floor at quantile $u$ is
$F_{u,c}=Q_u(|r_{t,h}|)+2c$ bp.  It is a risk budget for comparing locations, not an
executable spread or a claim of fills.

**Baselines.** Compare HVN and LVN to each other and to unlabelled cells at the same
prior-profile distance-to-POC decile.  Compare against a non-profile regime baseline:
trailing 60-minute realised-volatility quintile alone.  The profile label must reduce
OOS pinball loss for $|r|$ at $u\in\{0.90,0.95\}$ beyond that baseline.  Report
$A_{t,h}$ by next-window flow-imbalance quintile as an adverse-selection diagnostic, but
do not convert sampled depth into a passive-fill estimate.

**Grid and selection score.** `value_area_fraction` $\in\{0.60,0.70,0.80\}$;
$m\in\{1,2,4\}$; $q_H\in\{0.80,0.90\}$; $q_L\in\{0.10,0.20\}$;
$\rho\in\{0.01,0.025,0.05\}$; $h\in\{5,15,30,60\}$ minutes;
$u\in\{0.90,0.95\}$; and $c\in\{1,2.5,5,10\}$ bp.  The primary target is
15-minute $Q_{0.95}(|r|)$.  Select the tuple maximizing the training
$Q_{0.95}(|r|\mid\mathrm{LVN})-Q_{0.95}(|r|\mid\mathrm{HVN})$ difference.

**Reject H3.** Kill it unless at least one frozen OOS tuple has a lower pooled OOS
$Q_{0.95}(|r|)$ for HVN than LVN with a session-block bootstrap 95% CI for the
HVN-minus-LVN difference whose upper bound is strictly below zero, the same ordering in
at least three folds, and lower OOS 95th-quantile pinball loss than the volatility-only
baseline.  Do not retain it because node labels describe past volume or because an
in-sample spread floor looks different.

## H4 — Live session VWAP is a fair-value and reversion anchor

**Question.** Does a session-anchored, as-of VWAP predict short-horizon reversion and
forward fair value better than simple rolling anchors?

**Feature and eligibility.** For a decision in named session $g$, recompute/use the
**live** session VWAP from trades in $[S_g,t)$ only; it is not the final row for
$[S_g,E_g)$.  Require session age at least $w_0$, positive cumulative native volume, and
weighted standard deviation $\sigma_t>0$.  Define

$$
z_t=(P_t-\mathrm{VWAP}_t)/\sigma_t,\qquad
Y^{\mathrm{VWAP}}_{t,h}=-\operatorname{sign}(z_t)r_{t,h}.
$$

Use rows only when $|z_t|\ge z_{\min}$; zero deviations are excluded.  `band_multiplier`
is a reporting threshold only: a row is outside the $k$ band exactly when
$|z_t|\ge k$.  This avoids treating a final session VWAP or its final standard deviation
as if it were known intraday.

**Targets and expectation.** The directional target is $Y^{\mathrm{VWAP}}_{t,h}$, with
positive mean expected.  Report $R^{\mathrm{net}}$ using
$s=-\operatorname{sign}(z_t)$ at each cost.  The fair-value target is squared forward
price error in bp, $(10{,}000\log(F_t/P_{t+h}))^2$, where $F_t$ is the live VWAP at $t$.
Lower error than the baselines is expected.  Also report signed error and the fraction
of observations whose terminal return moves toward VWAP; these distinguish a fair-value
anchor from a one-sided trend artifact.

**Baselines.** At the same $t$, calculate (a) a simple arithmetic mean of execution
prices and (b) a volume-weighted mean, each trailing for $w\in\{30,60,120\}$ minutes
and using only $[t-w,t)$.  The latter is explicitly a rolling VWAP, not the
session-anchored VWAP.  Include a last-price baseline $F_t=P_t$ and a zero-direction
return baseline.  For every baseline, apply the identical $|z|$-style eligibility using
its own positive trailing weighted standard deviation, the same target, and the same
costs.  Report OOS MSE for fair value and OOS net directional return; neither baseline
may be tuned on the test fold.

**Grid and selection score.** Session family
$g\in\{\text{asia},\text{london},\text{cme},\text{new_york}\}$;
$w_0\in\{15,30,60\}$ minutes; $z_{\min}\in\{0.5,1.0,1.5\}$;
$k\in\{1,2\}$; $h\in\{5,15,30,60\}$ minutes; baseline window
$w\in\{30,60,120\}$ minutes; and $c\in\{1,2.5,5,10\}$ bp.  The primary horizon is
15 minutes and the primary fair-value comparator is the 60-minute rolling VWAP.  Select
the session-VWAP tuple maximizing training mean net directional return at $c=2.5$ bp.

**Reject H4.** Kill it unless at least one frozen OOS session-VWAP tuple simultaneously
has (i) positive pooled OOS mean $Y^{\mathrm{VWAP}}$ with a 95% session-block CI whose
lower bound is above zero and the expected sign in at least three folds, (ii) positive
pooled OOS mean net return at $c=2.5$ bp, and (iii) lower pooled OOS fair-value MSE than
both the 60-minute rolling VWAP and last-price baselines.  If it beats only last price
but not the rolling VWAP, retain no claim that session anchoring adds value.

## Required report for every run

For every identity, session family, source dataset, parameter tuple, horizon, and cost,
write the number of candidate/eligible/excluded observations (with exclusion reasons),
number of session blocks, all specified target estimates, block confidence intervals,
and each baseline comparison.  Record the calendar version, profile/VWAP derivation
version, profile end time, source manifests, and whether a depth or slow-risk
stratification was applied.  A result that cannot demonstrate those as-of timestamps or
that mixes UM and CM is invalid rather than merely inconclusive.
