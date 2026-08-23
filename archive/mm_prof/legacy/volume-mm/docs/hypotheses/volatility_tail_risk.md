# Volatility and tail-risk hypotheses

These are Phase 1 experiment specifications for spread and inventory-risk controls. They
are **not** directional trading hypotheses: a result is useful only if it forecasts the
size or tail of a subsequent move, improves a fixed-budget quote-width allocation, or
identifies higher inventory exposure. A positive average return in any bucket is neither
a target nor evidence for retaining one of these experiments.

## Common research protocol

### Universe, decision time, and information set

Run every experiment separately for each `(venue, market_type, symbol)`. In particular,
UM and CM observations MUST NOT be pooled, compared in native size units, or used to fill
one another's coverage gaps. A later, explicitly normalized cross-market study is out of
scope.

Use a one-minute `footprint_bars` time-bar series with `bar_parameter = 60_000` and its
native `volume_unit`. A decision time `t0` is the `end_time_ms` of a complete bar and the
reference price is its `close_price`, `P0`. The one-minute forward close prices are
`Pj`, the close at `t0 + j` minutes. Retain a decision only when the reference and all
forward closes required by the target are present. Sample at most one decision every five
minutes per symbol (the first eligible bar ending on a five-minute boundary) so heavily
overlapping labels do not dominate. This cadence is held fixed; it is not a tuned
parameter.

At `t0`, a feature may use only:

- `raw_trades`, `footprint_bars`, and source observations with `event_time_ms < t0`;
- a profile whose `end_time_ms <= t0`; and
- an OI, funding, depth, or liquidation record whose own publication/event time is
  strictly before `t0`.

The target uses only prices in `[t0, t0 + h]`. A profile, percentile, median, threshold,
or normalizer is calculated from data available before the decision time. No current
session profile may be read before that session has closed, and no feature may be
backfilled from a later revision of its source table.

The canonical identity/lineage fields (`venue`, `market_type`, `symbol`,
`event_time_ms`, `source_file`, `source_sha256`, and `ingest_version`) accompany every
extract. All windows are half-open except that the forward close at the stated endpoint
is included in a target. Price and return calculations never cross a missing minute.

### Targets and naive volatility baseline

For horizon `h` minutes, define one-minute log returns

`rj = ln(Pj / P(j-1))`, for `j = 1, ..., h`.

Evaluate both a continuous volatility target and an inventory-relevant tail target:

- **Realized volatility:** `RVh = sqrt(sum(rj^2))`.
- **Maximum adverse move:** `Mh = 10,000 * max(j=1..h) |ln(Pj / P0)|` basis points.
- **Tail event:** `Th,q = 1[Mh > Qq,h]`, where `Qq,h` is the `q`-quantile of `Mh` in
  the *training-only* history for that market type and symbol. Use `q = 0.95` as the
  primary target and `q = 0.99` as a stress target.

The naive baseline is an EWMA forecast from the 60 completed one-minute returns ending
at `t0`: `sigma_EWMA^2 = (1-lambda) * sum(k=0..59) lambda^k r(-k)^2`, with
`lambda = 0.94`, annualization deliberately omitted. Its horizon forecast is
`sigma_EWMA * sqrt(h)`. For each target, compare an EWMA-only model/bucketing to the
same model/bucketing augmented with the candidate feature. The baseline has no profile,
OI, depth, funding, or liquidation input.

Primary horizons are `h in {5, 15, 60}` minutes. The parameter grid below may select a
single primary horizon per training fold; all three must still be reported out of sample.
Use the empirical conditional distribution (median, 90th/95th/99th percentiles of
`RVh` and `Mh`, and `Pr(Th,q)`) rather than only a correlation or conditional mean.

### Spread, costs, and adverse-selection interpretation

Binance Vision `bookDepth` is a sampled aggregate depth observation, not L2, BBO, or a
spread feed. Therefore these experiments MUST NOT claim to measure a realized quoted
spread, queue position, fill probability, maker rebate, or execution P&L. The price
excursion targets are an inventory/adverse-selection proxy after a hypothetical passive
fill, not evidence of a directional edge.

For an explicit sizing check, let `w_t` be a hypothetical **half-width** in basis points
and let `c` be all per-side fees, rebate uncertainty, and expected slippage in basis
points. Its tail-cover breach is

`B(h, t) = 1[Mh(t) + c > w_t]`.

Test `c in {0, 0.5, 1, 2}` bps per side. Calibrate every candidate and the EWMA baseline
only in the training interval to a 95% tail-cover target, then rescale them to the same
training mean half-width. A candidate may allocate width across its regimes, but may not
win merely by using a larger average width. Report OOS breach rate, 95th/99th percentile
of the uncovered amount `max(0, Mh + c - w_t)`, and mean allocated width. This is a
spread-sizing/inventory-risk test, not a fill simulator.

### Walk-forward, controls, and rejection

For each symbol and market type, use chronological rolling folds: 180 UTC days of
training, a purge of `max(60 minutes, h)` after the training end, then 30 UTC days of
test; roll forward by 30 days. A fold requires at least 60 eligible event decisions in
each reported regime and at least 20 eligible UTC days. Choose feature threshold,
normalizer window, horizon, and any width allocation only in that fold's training data;
freeze them for its test data. Do not select parameters on pooled test folds.

Within each test fold, compare the candidate's high-risk regime with a matched control:
same symbol, market type, UTC hour, and EWMA-volatility decile, but outside the candidate
high-risk regime. Report day-block-bootstrap (resample whole UTC days, 2,000 draws) 95%
confidence intervals for differences. Also report folds separately; an aggregate result
must not conceal a single-period concentration.

Reject an experiment unless all of the following hold for the selected configuration:

1. In at least 70% of eligible OOS folds, the high-risk regime has a higher 95th-percentile
   `Mh` *and* `Pr(T_h,0.95)` than its matched control, with the lower 95% bootstrap bound
   for each difference above zero.
2. The pooled OOS augmented tail model has a strictly lower Brier score for `Th,0.95`
   than EWMA alone, with a day-block-bootstrap 95% interval for the improvement excluding
   zero. (For continuous `RVh`, report OOS QLIKE as a secondary score.)
3. At equal mean hypothetical half-width and each primary cost `c`, OOS tail-cover breach
   rate falls by at least 10% relative to the EWMA allocation, with the upper 95%
   bootstrap bound on the relative change below zero.

Reject as infeasible rather than interpreting it as a negative signal if source coverage
or freshness rules leave fewer than 20 eligible days in a test fold. Report that coverage
failure separately. A parameter that only passes in one market type, symbol, or training
window remains local to that population; it does not generalize by assertion.

## H1 — Previous value-area width as a volatility regime

**Question.** Does the width of a completed value area improve short-horizon realized-vol
and tail-risk forecasts beyond EWMA volatility, such that a market maker should allocate
more spread/inventory protection to wide-value-area regimes?

**Canonical inputs.** From `profiles`, use `profile_kind`, `start_time_ms`,
`end_time_ms`, `value_area_fraction`, `vah_price`, `val_price`, `total_volume`, and
`volume_unit`; use the common one-minute `footprint_bars.close_price` series for targets
and EWMA. Select the most recently ended profile for the same identity whose
`end_time_ms <= t0`, `vah_price > val_price > 0`, and `total_volume > 0`. Never use a
profile with `end_time_ms > t0` or update an already selected profile with current-session
trades.

**Feature.** For selected profile `p`, define normalized value-area width

`WVA(t0) = ln(vah_price(p) / val_price(p))`.

Rank `WVA` against eligible, completed profiles ending in the trailing 30 UTC days for
the same identity and profile definition. The high-risk event is the upper `a` quantile;
the low-risk control is the lower `a` quantile. A decision is eligible only if that
trailing set contains 20 profiles and the profile's `value_area_fraction` exactly matches
the run's setting. The expected relationship is **two-sided in price but positive in risk**:
wide value areas are hypothesized to have higher subsequent `RVh`, `Mh`, and tail-event
frequency; no sign of future return is predicted.

**Grid.** Sweep `profile_kind in {session, rolling, composite}`,
`value_area_fraction in {0.68, 0.70, 0.72}`, profile lookback in `{20, 30, 60}` completed
UTC days, high/low quantile `a in {0.80, 0.90}`, and the common horizons. A rolling or
composite profile is eligible only if its end time is strictly before the decision and its
full construction interval is recorded; it remains a historical completed object.

**Baselines and decision.** Compare the high-width regime to the matched low-width
control and to EWMA-only target forecasts. Use the common fixed-width tail-cover test.
Retain only under the common walk-forward criteria. In addition, reject if the apparent
result reverses (high width has lower risk) in a majority of eligible OOS folds; that is
not a directional substitute hypothesis.

## H2 — OI extreme at a previous VA boundary as squeeze/gap risk

**Question.** When price is near a prior completed VAH or VAL and native OI is locally
extreme, is the subsequent move distribution more volatile or tail-heavy than at the same
boundary with ordinary OI? This tests a reason to widen spreads and reduce inventory
holding time, not whether price breaks up or down.

**Canonical inputs.** Use the last eligible completed `profiles` row and its `vah_price`,
`val_price`, `end_time_ms`, and `value_area_fraction`, plus `footprint_bars.close_price`.
From `raw_open_interest_funding`, use only rows with
`observation_kind = 'open_interest'`, `event_time_ms`, and exactly one selected native
OI field from `open_interest_contracts_qty`, `open_interest_base_qty`, or
`open_interest_quote_qty`. Funding is not a replacement for OI and is not forward-filled.
Each OI unit field is a separate run; a NULL is unavailable, never zero.

**Feature and event timing.** Let `o*` be the latest positive selected-unit OI observation
with `event_time_ms < t0`. Let `I` be all positive OI observations in `[t0 - L, t0)` in
the same native field. Its percentile `uOI(t0)` is the empirical percentile rank of `o*`
within `I`, calculated before `t0`. Define distance to the closer boundary as

`dVA(t0) = min(|P0 - vah|, |P0 - val|) / (vah - val)`.

An event occurs when `dVA <= b` and OI is high extreme (`uOI >= e`) or low extreme
(`uOI <= 1-e`). Analyze high and low extremes separately, then as their union only for a
nondirectional risk flag. The matched non-event control has the same boundary condition
and `0.40 <= uOI <= 0.60`. Eligible events require `|I| >= 20`, a positive VA range, and
an OI age no greater than `f` times the median interpublication interval from the previous
30 UTC days (the median needs at least 20 intervals). This prevents a stale native OI
record from being treated as current. A missing, invalid, or stale OI record excludes the
observation; it is never imputed or set to zero.

**Targets, expectation, and grid.** Use the common `RVh`, `Mh`, and tail targets. Report
whether the endpoint-to-endpoint `h`-minute absolute return exceeds its training 95th
percentile as a secondary “gap-like displacement” label; it is not an exchange gap, and
must not be called one. The risk expectation is two-sided: either a high or low OI extreme
may increase tail risk near either boundary; no boundary-specific return direction is
claimed. Sweep `L in {7, 14, 30}` UTC days, `b in {0.05, 0.10, 0.20}`,
`e in {0.90, 0.95}`, `f in {1, 2, 3}`, the three OI unit fields when populated, and the
common horizons. Compare with (i) the boundary-only matched control, (ii) EWMA-only, and
(iii) an OI-extreme-away-from-boundary control (`dVA > 0.20`) to establish that the result
is an interaction rather than generic OI level.

**Rejection.** Apply the common criteria to the union flag and require the high- and
low-extreme results to be reported separately. Also reject the interaction claim if its
OOS risk increment does not exceed both boundary-only and away-from-boundary OI controls.
No result may be carried across OI units or UM/CM without explicit normalization and a new
validation plan.

## H3 — Sampled aggregate depth as a liquidity regime

**Question.** Does low sampled aggregate depth identify intervals where a fixed spread
budget has greater excursion/adverse-selection exposure, beyond EWMA volatility? This is
liquidity conditioning only.

**Canonical inputs.** From `raw_depth_samples`, use `event_time_ms`, `book_depth`,
`depth_kind`, and a selected same-unit pair: either (`bid_contracts_qty`,
`ask_contracts_qty`), (`bid_base_qty`, `ask_base_qty`), or (`bid_quote_qty`,
`ask_quote_qty`). Join only the latest `raw_trades.price` strictly before the sample time
as `P0`; it must be no older than one minute. `depth_kind` MUST equal
`sampled_aggregate`. Do not derive a BBO, quoted spread, depth ladder, side imbalance,
queue state, cancellations, or price-level feature from these fields.

**Feature and eligibility.** At sample time `t0`, with positive, non-NULL same-unit
quantities, define total sampled depth `D = bid_qty + ask_qty` and

`zD(t0) = ln(D) - median(ln(D_s))`,

where the median is over prior samples in `[t0 - L, t0)` for the same identity,
`book_depth`, and selected quantity unit. The low-liquidity event is `zD` below its
trailing empirical `a` quantile; high-liquidity is the symmetric upper quantile; ordinary
liquidity (`0.40` through `0.60`) is the primary control. Require at least 100 prior
same-stratum samples. The forward targets use the first complete minute after `t0` through
`h` minutes after that minute, so no trade used to set `P0` appears in a forward return.

**Expectation, grid, and comparisons.** Low depth is hypothesized to raise `RVh`, `Mh`,
`Pr(Th,q)`, and fixed-width breach probability; high depth may lower them. This is a
risk-regime expectation, not a prediction that either bid or ask will be hit. Sweep
`book_depth` over the distinct documented source thresholds available for that symbol,
quantity-unit pair, `L in {6, 24, 72}` hours, `a in {0.10, 0.20}`, and common horizons.
Compare low depth with ordinary depth matched on UTC hour and EWMA decile, EWMA-only, and
high depth. Do not pool different `book_depth` thresholds or quantity units before
normalization; selection and ranking are within stratum.

**Rejection.** Use the common walk-forward criteria for the low-depth flag. Reject the
high-depth “safer to quote tight” interpretation unless high depth also has a reliably
lower OOS tail outcome and fewer fixed-budget breaches than ordinary depth. If depth
sampling coverage is discontinuous or lacks the required trailing samples, exclude that
observation; absence is not zero depth or an empty book.

## H4 — Liquidation-conditioned tail risk

**Question.** Do recent, observed liquidation bursts condition short-horizon tail and
inventory risk beyond EWMA volatility? This asks whether to allocate protection after a
forced-flow episode; it does not infer the next return's sign from liquidated order side.

**Canonical inputs.** From `raw_liquidations`, use `event_time_ms`, `side`, and one
selected native volume field among `contracts_qty`, `base_qty`, and `quote_qty`; use each
field in a separate run. From `raw_source_availability`, use `source_dataset`, `utc_date`,
and `availability_status`; from the common price series use completed one-minute
`footprint_bars.close_price`. A liquidation volume field must be positive and non-NULL to
contribute. `side` may be reported descriptively as buy/sell composition, but it is not a
directional prediction feature in this specification.

**Coverage and feature.** At each bar-close `t0`, define the backward event window
`[t0 - w, t0)`. It is eligible only when every UTC date touched by that window and the
forward target interval has a `raw_source_availability` row for
`source_dataset = 'liquidationSnapshot'` and `availability_status = 'available'`. If a
row is `unavailable`, `invalid`, `not_checked`, or missing, exclude/stratify the decision;
do not substitute a zero liquidation count or volume. This rule also applies to stale or
late records: only rows whose `event_time_ms < t0` enter the event window.

For eligible windows, define `Liq(t0)` as the sum of the selected native liquidation
quantity over the window. Its burst score is the empirical percentile `uLiq(t0)` of
`Liq` among eligible, same-identity windows ending in `[t0 - L, t0)`. The burst event is
`uLiq >= e`; the ordinary-flow control is `0.40 <= uLiq <= 0.60`. Require at least 100
eligible historical windows and report the no-liquidation windows separately from
unavailable-coverage windows. A zero total is valid only when coverage passed and no
positive records occurred.

**Targets, expectation, grid, and comparisons.** Use the common realized-volatility,
maximum-excursion, tail-event, and fixed-width breach targets after `t0`. The expected
relationship is two-sided in price: a recent forced-flow burst may raise subsequent
volatility and tail exposure regardless of liquidation side. Sweep event-window
`w in {5, 15, 60}` minutes, historical rank window `L in {7, 14, 30}` eligible UTC days,
`e in {0.90, 0.95, 0.99}`, the native volume field, and common horizons. Compare burst
windows with the matched ordinary-flow control and EWMA-only. As a robustness check,
stratify (do not pool) observations by liquidation-side concentration
`abs(buy_qty - sell_qty) / Liq`; this is descriptive conditioning, not a return-sign
claim.

**Rejection.** Apply the common criteria to every coverage-qualified run. Reject any
apparent effect that disappears when unavailable/invalid/stale dates are excluded, any
result supported only by a single availability stratum, or any use of zeros on a
non-available date. A retained result may support wider quotes or faster inventory
reduction after observed liquidation bursts; it MUST NOT be presented as a liquidation
side directional signal.
