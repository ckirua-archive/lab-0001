# Flow hypotheses: delta divergence, stacked imbalance, and OI conditioning

This is a Phase 1 experiment specification, not a claim that any signal has an
edge. Every experiment is run independently for each `(venue, market_type,
symbol, bar_kind, bar_parameter, volume_unit)` series. UM and CM observations
MUST NOT be pooled or compared as if their native quantity units were the same;
a later cross-market result requires an explicit normalization and is outside
this specification.

## Common research clock and data discipline

A decision for footprint bar `b` occurs exactly at `t_b = b.end_time_ms`.
Its entry reference is `P_b = b.close_price`. At that instant the researcher
MAY use only:

- the completed parent `footprint_bars` row (`open_price`, `high_price`,
  `low_price`, `close_price`, `delta_volume`, `cumulative_delta_volume`,
  `start_time_ms`, `end_time_ms`, and its series identifiers);
- its `footprint_cells` rows (`price`, `buy_volume`, `sell_volume`,
  `delta_volume`, `imbalance_ratio`, `imbalance_side`, `stack_length`, and
  `stack_side`); and
- OI observations in `raw_open_interest_funding` with
  `observation_kind = 'open_interest'` and `event_time_ms <= t_b`.

All trailing windows use completed earlier bars only and are half-open in
bar-index notation. All label windows use only bars after the decision:
`b+1, ..., b+h`. A row whose required prices, cumulative delta, cell coverage,
or chosen native OI quantity is NULL is excluded from that experiment cell; it
is never filled with zero. A bar whose prior window crosses a gap in the
selected bar series or a session boundary is excluded. This avoids treating
missing trades as a price or delta observation and makes every signal
available at `t_b` without lookahead.

`raw_depth_samples` MAY be used only as a separately reported sampled-aggregate
liquidity stratum (`depth_kind = 'sampled_aggregate'`, same instrument, latest
sample with `event_time_ms <= t_b`, and reported sample age). It is not L2,
BBO, spread, queue, or price-level data and MUST NOT be used for entry price,
fill, order-book imbalance, or adverse-selection inference.

For a directional event let `d = +1` mean a bearish/short response is being
tested and `d = -1` mean a bullish/long response is being tested. The signed
future terminal response is

```text
R(b, h, d) = -d * log(close_price[b+h] / P_b).
```

Thus positive `R` supports the proposed reversal. Define the directional
continuation excursion before any reversal as

```text
CE(b, h, d) =
  log(max(high_price[b+1:b+h]) / P_b)       when d = +1
  log(P_b / min(low_price[b+1:b+h]))        when d = -1.
```

For each horizon, report the mean and median `R`, its bootstrap confidence
interval blocked by UTC day, and these labels for every threshold pair
`(tau, kappa)`:

- **reversal:** `R >= tau`;
- **adverse continuation:** `R <= -tau`;
- **stall:** `CE < kappa` (price did not advance materially in the aggression
  direction).

Reversal and stall are distinct labels and may overlap. `tau` and `kappa` are
reported in bps of log return. They are outcome thresholds, not quantities
chosen after inspecting test results.

The net, executable-assumption response is

```text
R_net(b, h, d, c) = R(b, h, d) - 2*c,
```

where `c` is a one-way all-in cost in log-return bps, charged once entering and
once exiting. Phase 0 has no contemporaneous BBO, so this is deliberately a
cost scenario rather than a fabricated spread or fill model. Report gross and
net results for every `c`; do not claim a fill-quality result.
The adverse-selection metric for the proposed position is `AS = -R`; under a
cost scenario, `AS_net = -R + 2*c`. This is a response-cost accounting metric,
not an inferred fill-quality measurement.

Events sharing a bar are one decision: retain the direction-specific event
with the greatest stack length; if tied, retain the larger `imbalance_ratio`.
Do not let overlapping event horizons create independent trades: portfolio
results take the first signal chronologically and suppress new entries for `h`
bars, while descriptive event studies retain all events and use UTC-day blocked
intervals.

## Parameter grid and walk-forward protocol

The precommitted joint grid is:

| Dimension | Values |
| --- | --- |
| Bar definition | time: 1, 5, 15 minutes; tick: 500, 1,000, 2,500, 5,000, 15,000, 25,000 trades; volume: those six numeric thresholds in the series' own declared `volume_unit`; dollar: those six thresholds only for a series with `volume_unit = quote` and a quote-notional `bar_parameter` |
| Divergence lookback `W` | 10, 20, 50 completed bars |
| Response horizon `h` | 1, 3, 5, 10, 20 bars |
| Reversal threshold `tau` | 0, 2.5, 5, 10 bps |
| Stall threshold `kappa` | 2.5, 5, 10 bps |
| Imbalance ratio threshold `rho` | 2.0, 3.0, 4.0, 5.0 |
| Minimum stack length `N` | 2, 3, 4, 5 adjacent price cells |
| Maximum directional bar displacement `gamma` | 0, 2.5, 5 bps |
| One-way cost `c` | 0, 1, 2, 5, 10 bps |
| OI freshness `F` | 5, 15, 60, 180 minutes |
| OI direction deadband `epsilon` | 0, 1, 5, 10 bps |

For a stack grid point `(rho, N)`, regenerate/select `footprint_cells` whose
bar derivation manifest records exactly that imbalance threshold and stack
rule; `stack_length` is not silently reused from a different threshold. A
same-side stack is the maximum `stack_length` over the bar's cells having
`stack_side = d` and `imbalance_ratio >= rho`. It qualifies when that maximum
is at least `N`. The corresponding raw cell flags remain auditable.

Use a chronological expanding walk-forward evaluation. Partition each
instrument/bar series into consecutive UTC calendar months. For fold `m`, use
all complete months before `m` as training, select at most one parameter tuple
by training net mean `R_net` subject to the rejection rules below, and evaluate
it once on month `m`; no test-month label, threshold, cost, or OI choice may
influence selection. Start only when at least three complete training months
and one complete test month exist. Aggregate out-of-sample fold results with
equal weight by fold and also report event-weighted results. The full grid is
reported as a multiple-testing diagnostic, never as a substitute for this
walk-forward result.

## H1 — cumulative-delta divergence at a new price extreme

For each eligible completed bar `b`, define trailing extrema using exactly the
previous `W` bars in the same session:

```text
PH_W(b) = max(high_price[b-W:b])
PL_W(b) = min(low_price[b-W:b])
DH_W(b) = max(cumulative_delta_volume[b-W:b])
DL_W(b) = min(cumulative_delta_volume[b-W:b]).
```

There is a **new high divergence** iff

```text
high_price[b] > PH_W(b) and cumulative_delta_volume[b] <= DH_W(b).
```

Assign `d = +1`. There is a **new low divergence** iff

```text
low_price[b] < PL_W(b) and cumulative_delta_volume[b] >= DL_W(b).
```

Assign `d = -1`. Strict price inequalities prevent repeated equal highs/lows
from becoming new events; inclusive delta inequalities make an equal delta
extreme an explicit non-confirmation. A bar satisfying both is discarded as
ambiguous. Delta is compared only within a bar series with the same declared
`volume_unit`; it is not compared across UM and CM or across bar definitions.

**Expectation and target.** The two-sided, falsifiable expectation is that
`R(b,h,d)` and the reversal rate are greater, and adverse continuation is
lower, for divergence events than for matched confirming breakouts. No fixed
sign is presumed for a pooled high-and-low estimate; report high and low events
separately and the sign-aligned pooled result only as a convenience.

**Primary baseline.** A confirming breakout has the same new-high/new-low price
event but respectively `cumulative_delta_volume[b] > DH_W(b)` or
`cumulative_delta_volume[b] < DL_W(b)`. Compare divergence and confirmation
within the same `(UTC month, session_id, direction, bar definition, W)` cell;
report the cell-weighted difference in mean `R`, reversal rate, and adverse
continuation rate. A secondary null baseline samples ordinary eligible bars
with direction set by the corresponding high/low event frequency, matched by
UTC month and session, to expose the unconditional reversal base rate.

## H2 — stacked-imbalance reversal or stall

A qualifying **buy stack** has `d = +1`; a qualifying **sell stack** has
`d = -1`. This sign convention states the direction of the proposed response,
not the predicted cause of the observed aggressive flow. For each candidate
stack require all of the following at the end of bar `b`:

1. its same-side maximum stack length meets `N` under the exact `(rho, N)`
   derivation described above;
2. `d * log(close_price[b] / open_price[b]) <= gamma`, so the bar did not
   close with more than the allowed movement in the aggression direction; and
3. `open_price[b] > 0` and `close_price[b] > 0`.

The hypothesis is that these events have positive `R`, more reversals, and/or
more stalls than the baseline over the response horizons. This is explicitly a
two-sided test: a negative `R` or higher adverse continuation rejects the
reversal reading. **A stack is an observation of one-sided aggressive executed
volume, not evidence of passive absorption.** “Absorption” is only a proposed
interpretation that this experiment can reject.

**Primary baseline.** Within each `(UTC month, session_id, bar definition,
direction, gamma)` cell, use bars with nonzero `delta_volume` whose sign maps
to the same `d`, satisfy the identical displacement screen, and have no
same-side stack of length `N` at ratio `rho`. This tests whether a stack adds
information beyond directional aggressive volume and an already-stalled bar.
Report the signal-minus-baseline differences for all response labels and
`R_net`. A secondary baseline is every eligible bar with the same direction
assignment, reported only as a base-rate check.

## H3 — OI-conditioned versions of H1 and H2

OI is a conditioning layer on the raw H1 and H2 events, never a standalone
signal and never a value interpolated into a footprint bar. At `t_b`, choose
the two latest *distinct* prior-or-current native OI observations for the same
`(venue, market_type, symbol)`:

```text
O0: event_time_ms <= t_b, latest such row
O1: event_time_ms < O0.event_time_ms, latest such row.
```

For each selected OI unit `u` in `{contracts, base, quote}`, require both
`O0.open_interest_<u>_qty` and `O1.open_interest_<u>_qty` to be non-NULL and
strictly positive. The observation is fresh iff
`0 <= t_b - O0.event_time_ms <= F`; additionally require
`0 < O0.event_time_ms - O1.event_time_ms <= F` so an old comparison is not
called a current OI change. Define

```text
q_OI = log(O0.open_interest_<u>_qty / O1.open_interest_<u>_qty).
```

Bucket it as **rising** when `q_OI >= epsilon`, **falling** when
`q_OI <= -epsilon`, and **flat** otherwise. At `epsilon = 0`, exact zero is
flat and the other buckets remain strict. Keep the chosen `u` in every result;
do not substitute a missing native unit or convert UM and CM quantities. The
same event may be evaluated under several precommitted `(F, epsilon, u)` grid
points, but never assigned a bucket from an OI publication after `t_b`.

For each raw H1 and H2 signal, report the full raw population first. Then:

1. report coverage: raw event count, count with two valid OI records, count
   fresh for each `F`, and counts in rising/falling/flat buckets;
2. report each fresh bucket's `R`, response labels, `AS`, and `R_net`;
3. on the *identical fresh-OI event set*, report the unbucketed raw signal
   result and the primary signal baseline; and
4. compare each bucket to that matched raw result and matched baseline, with
   UTC-day blocked confidence intervals and fold-level out-of-sample results.

Thus any apparent improvement must exceed both the unconditioned raw signal on
the same covered observations and its corresponding baseline; it cannot be an
artifact of dropping stale/missing OI periods. Missing, unavailable, invalid,
or stale OI is an exclusion from an OI-conditioned cell and is shown in
coverage/stratification. It is never encoded as zero, “flat,” or “falling.”
Funding and liquidation rows are not inputs to these hypotheses; their absence
also MUST NOT be interpreted as a zero-flow condition.

## Rejection criteria

A parameter tuple does not graduate if any of the following holds in the
precommitted walk-forward test folds for its instrument and bar series:

1. its event count is below 30 in the aggregate out-of-sample folds or below
   10 in more than one evaluated fold;
2. its aggregate net mean `R_net` is not positive **and** its net reversal-rate
   difference versus the primary baseline is not positive;
3. its 95% UTC-day-blocked confidence interval for the primary net mean-
   response difference includes zero, or the effect reverses sign in a
   majority of folds;
4. for H2, adverse continuation is not lower than the primary baseline and
   neither reversal nor stall rate is higher; or
5. for H3, no OI bucket improves on both its matched unbucketed raw population
   and matched primary baseline out of sample, after evaluating all planned
   `(F, epsilon, u)` cells with a Benjamini-Hochberg 10% false-discovery-rate
   correction within that signal family.

A result that survives only gross returns, only pooled market types, only a
single parameter choice, or only periods with silently missing OI is rejected.
