# Bayesian fair-value experiments

## Purpose and common controls

This document specifies Phase 1B experiments.  They test whether a volume-profile
**distribution** and a sequential posterior provide a better live fair-value estimate and
uncertainty estimate than session VWAP or POC.  They do not assert that any candidate has
an edge, and they do not assume that a profile is normal.

Run every experiment independently for each `(venue, market_type, symbol)`.  Phase 0
priority is Binance UM, so UM is the required first run; CM is a separately reported
replication.  Do not pool UM and CM results.  A later cross-market study would need an
explicit price/contract normalization and its own protocol; it is not part of this one.

All windows are UTC, half-open `[start_time_ms, end_time_ms)`.  A decision snapshot at
`τ` may use only rows whose `event_time_ms < τ`, profiles whose `end_time_ms <= τ`, and
parameters selected using training sessions completed before the current outer test fold.
A session-close profile, its POC/VAH/VAL, or its eventual total volume is never an input to
an intraday snapshot for that same session.  Recompute the current histogram from eligible
past trades rather than reading a completed-session-derived row.

### Canonical inputs and eligibility

| Object | Canonical Phase 0 fields | Use |
| --- | --- | --- |
| Executions | `raw_trades.event_time_ms`, `price`, `base_qty`, `quote_qty`, `contracts_qty`, `source_dataset`, `aggressor_side` | Price observations, volume weights, snapshot reference price, and forward targets. Use one `source_dataset` per run; the primary run is `trades`, never a mixture with `aggTrades`. |
| Completed or historical histogram | `profiles.profile_id`, `profile_kind`, `session_id`, `start_time_ms`, `end_time_ms`, `volume_unit`, `value_area_fraction`, `poc_price`, `vah_price`, `val_price`, `total_volume`; `profile_cells.profile_id`, `price`, `volume`, `volume_unit` | Fit and calibrate distributions after a profile closes. Only `profile_kind = session` is in the primary study. |
| VWAP baseline | `vwap_bands.vwap_kind`, `session_id`, `start_time_ms`, `end_time_ms`, `volume_unit`, `vwap_price`, `weighted_stddev` | Session VWAP baseline at a snapshot only when `end_time_ms <= τ`; otherwise calculate the same volume-weighted mean from eligible `raw_trades`. |
| Liquidity condition only | `raw_depth_samples.event_time_ms`, `book_depth`, native bid/ask quantities, `depth_kind` | Optional depth-balance and total-depth strata. `depth_kind` MUST equal `sampled_aggregate`; it is never treated as L2, BBO, spread, queue, cancellation, or fill information. |

For a run, choose one reported `volume_unit` that is non-null and native for that market:
UM uses `base` or `quote`; CM uses `contracts` or `base`.  A profile and all raw-trade
weights in a run MUST use that same unit.  Rows with a null, non-positive, non-finite, or
unit-inconsistent selected quantity are excluded.  Report excluded volume and trade counts.
A current session needs a last raw-trade price in `[session_start_time_ms - 300,000,
session_start_time_ms)` to set its anchor and at least 20 eligible current-session trades at
a decision time; otherwise that snapshot is ineligible, not imputed.

OI, funding, and liquidations are not primary inputs to these experiments.  If used for an
exploratory stratum, join only a source observation published no later than `τ` and declare a
pre-registered maximum age by its native cadence.  An unavailable/invalid liquidation date
in `raw_source_availability`, missing OI/funding record, or stale record excludes that
snapshot from that stratum; it is never encoded as zero.  The unstratified primary result
must remain separately reported.

For each session `s`, let `a_s` be the last eligible raw-trade price before its start and
transform each price to

\[
x_i = \log(p_i/a_s).
\]

This removes level changes within an instrument while retaining the profile shape.  It is a
within-market coordinate transform, not UM/CM pooling.  A profile cell uses its native volume
`v_j`; its price-bin interval is the midpoint interval between adjacent observed cell prices
(with the outer half-width copied from its nearest neighbor).  This makes all likelihoods
probabilities of observed tick bins, rather than incomparable continuous densities.

To prevent a single block trade from acting as arbitrarily many independent observations, a
histogram or current trade set uses effective sample size

\[
N_{\rm eff} = \frac{(\sum_i q_i)^2}{\sum_i q_i^2},\qquad
w_i=N_{\rm eff}\frac{q_i}{\sum_iq_i},
\]

where `q_i` is the selected native volume.  Thus `sum(w_i)=N_eff`.  The volume-weighted log
likelihood for candidate density `f` and a bin `B_i` is

\[
\ell(f)=\sum_i w_i\log\left[\int_{B_i}f(x)\,dx\right].
\]

Use log-CDF differences (not a point-density approximation) for the integral.  If a bin has
zero model probability after numerically stable evaluation, that fit is invalid.

## Experiment A — choose the profile shape and calibrate value area

**Question.** Which candidate distribution best predicts later profile volume for a
comparable session, and does its nominal value area actually contain the advertised amount
of empirical volume?

### Candidate fits and parameter grid

Fit every candidate on the transformed price histogram.  Optimisation uses at least 20
random initialisations per mixture configuration and retains the largest finite likelihood;
record seed, convergence flag, and every failed fit.

| Family | Density and constraints | Grid dimensions |
| --- | --- | --- |
| Normal | `Normal(μ, σ)`, `σ > 0` | one component |
| Skew-normal | `2 φ(z) Φ(αz) / σ`, `z=(x-μ)/σ`, `σ>0` | `α ∈ [-10, 10]` fitted continuously |
| Student-t | location `μ`, scale `σ>0`, degrees of freedom `ν` | `ν ∈ [2.1, 100]` fitted continuously; retain the estimated value, not a Gaussian limit by default |
| Gaussian mixture | `Σ(k=1..K) π_k Normal(μ_k,σ_k)` | `K ∈ {2,3,4}`, `π_k >= 0.05`, `σ_k` at least one transformed tick; order components by `μ_k` to remove label ambiguity |

The fixed comparison grid is: training-volume fractions `{0.50, 0.70}`, holdout fractions
`{0.50, 0.30}` respectively, and value-area mass `c ∈ {0.60, 0.65, 0.70, 0.75, 0.80}`.  A
training fraction is the earliest chronological cumulative-volume fraction of a closed
session; the remainder is held out.  The split is chronological, never random, so a fit
cannot see later-session volume while scoring it.

For every candidate, calculate held-out expected log predictive density (ELPD) from the
above bin-mass likelihood and report median, volume-weighted mean, and block-bootstrap 95%
confidence interval across sessions.  Within each cohort and outer fold, select the candidate
configuration with maximum validation ELPD.  Resolve an ELPD difference whose paired 95% CI
contains zero by choosing the lower-parameter family in this order: normal, skew-normal,
Student-t, then lower `K` mixture.  This is a falsifiable selection rule, not a presumption
that normal wins.  Retain both the winner and all score differences; no unselected candidate
is silently discarded.

### Empirical value-area calibration

For a fitted density `f` and mass `c`, calculate its highest-density set
`A_f(c)={x: f(x) >= k_c}`, where `k_c` is chosen so that its model probability is exactly
`c` (within numerical tolerance `1e-4`).  A mixture may therefore have a disjoint value set;
do not force it into a single Gaussian-style band.  Separately calculate the model mass in
the Phase 0 contiguous value-area interval,

\[
C_f([VAL,VAH]) = F(\log((VAH+\delta/2)/a_s))-
F(\log((VAL-\delta/2)/a_s)),
\]

where `δ` is the local price-bin half-width at the boundary.  Measure empirical volume
coverage of any set `A` as

\[
C_{emp}(A)=\frac{\sum_j v_j\,1\{x_j\in A\}}{\sum_jv_j}.
\]

For each `c`, report (1) `C_emp(A_f(c))-c`, (2) `C_f([VAL,VAH])-value_area_fraction`, and
(3) the empirical Phase 0 VA coverage.  Calibrate on held-out later-session volume, not the
volume used to fit.  Report mean error, median absolute error, and a session-block-bootstrap
95% CI by selected family, session class, pre-session volatility quartile, and volume
tercile.

The classical conversion “70% value area is 1.04 standard deviations” is never used as an
input.  It is reported only as a diagnostic for sessions whose selected fit is normal:
compare `(VAH-VAL)/(2*1.04)` with fitted `σ` in price coordinates.  A candidate fails
value-area calibration for a cohort if its held-out mean error at `c=0.70` has a 95% CI
outside `[-0.03, 0.03]`, or if its median absolute coverage error exceeds `0.05`.  This
failure bars that candidate from being advertised as a calibrated uncertainty distribution
for that cohort, even if its in-sample likelihood is high.

## Experiment B — sequential Bayesian fair value

**Question.** Does a live posterior based on comparable completed sessions and volume that
has printed so far estimate the next-horizon volume centroid more accurately and with
calibrated uncertainty than session VWAP or POC?

### Prior cohort and posterior

A separate posterior is maintained at 1-minute decision times `τ` from 15 minutes after the
session start until 15 minutes before its end.  The target session is not eligible until its
current-session raw trades meet the common eligibility rule.

Before the target session starts, compute its pre-session realized-volatility regime from
one-minute, volume-weighted raw-trade prices over `[session_start - 3,600,000,
session_start)`.  The realised volatility is the square root of the sum of squared
one-minute log returns with at least 30 finite returns.  Assign its quartile using only
eligible completed training sessions of the same market and symbol.  The cohort-grid is:

1. same named calendar session, same weekday, same pre-session volatility quartile;
2. same named calendar session and same pre-session volatility quartile;
3. same named calendar session only.

Each grid point is a distinct model, not a fallback.  A cohort must contain at least 20
completed, eligible sessions before the target session and use the same calendar-definition
version and selected volume unit.  Otherwise that model/snapshot is ineligible.  The
cohort's historic parameters are obtained by fitting only its completed profiles under the
Experiment A training procedure.

For candidate family `m`, form an empirical-Bayes prior in an unconstrained parameterization
(log scale; logit mixture weights; `log(ν-2.1)`; and unbounded locations/skew).  Its centre
and covariance come from cohort fitted parameters, and covariance is divided by effective
prior count `N0`.  Use `N0 ∈ {5, 20, 50, 100}`.  For mixtures, first order components by
location.  Draw 4,000 deterministic-seed particles from this prior (or use a conjugate
Normal-Inverse-Gamma update only for the normal candidate); all non-normal candidates use
the same particle likelihood and resampling calculation.  This avoids smuggling a normal
assumption into the posterior.

At snapshot `τ`, update each particle with only the current-session trades before `τ`:

\[
\log W_{m,r}(\tau) = \log \pi_m + \log\pi_m(\theta_{m,r}\mid\text{cohort},N0)
 +\sum_{i:\,session\ start\le t_i<\tau}w_i\log P_{m,\theta_{m,r}}(X_i\in B_i).
\]

Normalise with log-sum-exp and resample if particle ESS is below 40% of particles.  Candidate
prior weights `π_m` are proportional to `exp(ELPD_m - max ELPD)` from training validation;
the selected single-family posterior and this model-averaged posterior are both evaluated.
All candidate weights, posterior ESS, and resampling events are persisted.  A posterior with
fewer than 400 effective particles after resampling is invalid rather than made confident by
an approximation.

For particle `(m,r)`, fair value in price units is

\[
FV_{m,r}=a_s\int e^x f_m(x\mid\theta_{m,r})\,dx.
\]

The live fair value `FV_τ` is the posterior mean of these particle values.  The 50%, 80%, and
95% equal-tail credible intervals are their weighted quantiles.  Thus uncertainty is about
the session's latent volume-centroid fair value, rather than an unjustified assumption that
future individual trades are normally distributed.  Low current volume automatically leaves
more posterior weight on the cohort prior; report uncertainty width by current-volume decile
and require it to be non-increasing in median as cumulative eligible volume grows.  An
optional explicit shrinkage diagnostic compares `FV_τ` with the cohort-prior fair value and
current-session VWAP; it must not replace the posterior calculation.

### Targets, horizons, and scoring

For each eligible snapshot and horizon `h ∈ {1, 5, 15, 30, 60}` minutes, define the fair-value
realisation as the next-window volume centroid from raw trades:

\[
Y_{\tau,h}=\frac{\sum_{\tau\le t_i<\tau+h}q_ip_i}{\sum_{\tau\le t_i<\tau+h}q_i}.
\]

The target is eligible only if that window has at least 20 eligible trades and positive
selected-unit volume.  The direction target is `sign(Y_{τ,h}-P_τ)`, where `P_τ` is the most
recent raw-trade price before `τ`; zero is retained as a third outcome for classification
reporting.  The uncertainty target is the realised error of `Y_{τ,h}` relative to a posterior
credible interval, not a future price tick.

Primary accuracy metrics, computed per horizon and then pooled only with volume weights
within the same market/symbol, are absolute error, squared error, signed bias, and the
fraction for which the predicted direction is correct.  Score the full posterior against
`Y` with weighted-sample CRPS and record 50/80/95% interval coverage, interval width,
coverage-error confidence intervals, and PIT histograms.  A calibrated posterior must have
95% bootstrap CIs covering nominal coverage at both 80% and 95%, and its 95% interval must
not be wider than the calibrated VWAP residual interval without a strictly lower CRPS.

The point baselines at the exact same snapshot are:

- **Session VWAP:** selected-unit VWAP of current-session eligible raw trades before `τ`;
- **POC:** maximum-volume price cell of that same current snapshot histogram, with deterministic
  lowest-price tie break;
- **Prior centroid:** volume centroid of the cohort's closed full-session profiles.

For uncertainty baselines, use each point baseline's empirical residual quantiles fit only on
training snapshots within the same cohort/grid and horizon.  VWAP, POC, and prior-centroid
baselines must use precisely the same eligible decisions and target windows as the posterior.

### Transaction-cost and adverse-selection treatment

Phase 0 does not provide BBOs or executable quotes.  Therefore no result may be labelled as
realised fill PnL, spread capture, or true adverse selection.  As a transparent markout
proxy, let `d_τ=sign(FV_τ-P_τ)` and compute

\[
R_{\tau,h}(c)=d_\tau\left(\frac{Y_{\tau,h}-P_\tau}{P_\tau}\right)-c,
\]

for total one-way cost `c ∈ {0, 1, 2.5, 5, 10}` basis points.  Report mean, 5th percentile,
and fraction negative for posterior and all point baselines.  Also report side-specific
opposite-direction markouts: for a hypothetical buy reference `(P_τ-Y)/P_τ` and sell
reference `(Y-P_τ)/P_τ`.  They are selection/adverse-move proxies at a last-trade reference,
not fill measurements.

If a liquidity condition is requested, stratify these proxy results by pre-`τ` sampled
aggregate depth only (latest sample no later than `τ`, with its declared age and `book_depth`
reported).  Never reconstruct a quote, midpoint, or BBO from it.  Absence or staleness makes
the liquidity-stratified observation ineligible, not zero depth.

### Walk-forward test and rejection rules

Sort eligible session closes chronologically.  For each market/symbol, require 120 completed
sessions before the first test block.  Use expanding outer folds of 20 consecutive sessions:
all earlier completed sessions train; the next 20 sessions test.  Within each outer training
set, use its earliest 80% to fit candidate/cohort parameters and its later 20% to select the
candidate family, value-area mass, `N0`, and cohort-grid by mean validation CRPS (ELPD breaks
ties).  Freeze those choices, then re-estimate allowed prior parameters from the full outer
training set and run the test block sequentially.  No test block, target horizon, or later
snapshot may influence an earlier fold's fit, regime thresholds, residual intervals, or
hyperparameter choice.  Report every outer fold, not only the aggregate.

The Bayesian fair-value candidate is rejected for a cohort/horizon if any of the following
holds out of sample:

1. it has no strictly lower mean CRPS than both VWAP and POC, with a paired session-block
   bootstrap 95% CI for each CRPS difference excluding zero in the favourable direction;
2. its 80% or 95% interval coverage 95% CI excludes the nominal level;
3. its mean net markout proxy at **every** positive cost in the stated grid is not greater than
   both point baselines, or its 5th-percentile proxy is worse than both;
4. posterior 95% interval width fails to contract monotonically in median across cumulative
   volume deciles, after conditioning on the selected cohort; or
5. the result is supported by fewer than three outer test folds, fewer than 100 eligible
   snapshots, a material fit/particle-invalid rate above 5%, or only one volatility/session
   stratum.

A passing result is still a research result, not a production pricing rule.  It may proceed to
Phase 2 only with its selected family/cohort/horizon, all exclusions, calibration tables,
fold-level metrics, and the explicit limitation that sampled aggregate depth is not L2/BBO.
