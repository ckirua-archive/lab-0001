# Incremental compute placement for profile state

## Purpose and safety boundary

This document places Phase 0/profile-derived state beside, rather than inside, a
low-latency quote loop. It defines no engine endpoint, execution path, or
result. It is **shadow-only** until each proposed signal has a Phase 2 saved
result with disposition `candidate`, named shadow evidence, and a scoped,
unexpired risk-owner approval gate. No such result or approval is asserted here,
so no signal is permitted to affect a quote.

When future activation is approved, a signal may contribute only to quote skew,
quote spread width, and inventory-unwind pace. It must not choose sides,
submit/cancel orders, set prices directly, change size, override risk limits, or
act as an execution instruction. The quote policy retains all final risk,
inventory, and market-data decisions.

`PROFILE_DATA_SPEC.md` is binding: timestamps are UTC `datetime64[us, UTC]`,
prices/volumes are `Float64`, bars are half-open, and session IDs are
`name:UTC-session-start-ISO8601`. `HYPOTHESES.md` is also binding: every input
must exist strictly before its decision time, and completed-session state is
usable only when `session_end < decision_time`. There is no forward fill.

## Topology and ownership

```mermaid
flowchart LR
  feed[Trade / optional quote fields] --> ingest[Sequencer and deduplicator]
  ingest --> worker[Single-writer event-time state worker]
  worker --> bars[Bar and footprint finalizer]
  worker --> current[Current-session accumulators]
  bars --> completed[Completed-session/profile finalizer]
  completed --> features[Candidate feature evaluator]
  current --> features
  features --> publisher[Immutable snapshot publisher]
  publisher --> shadow[Shadow recorder]
  publisher -. atomic O(1) read only .-> quote[Quote loop]
```

| Domain | Owner | Mutation / recovery responsibility |
| --- | --- | --- |
| Transport offsets, trade-ID deduplication keys, receive sequence, and reconnect watermark | Ingestion/sequencer | Append/checkpoint before acknowledgement; restore checkpoint and backfill with overlap for deduplication. |
| Classification, open bars, rolling values, current-session VWAP/delta/profile accumulators | One state-worker shard per symbol | Only the shard writer mutates; checkpoint plus raw replay source rebuilds it. |
| Finalized bars/footprints, completed session metrics, and profile histograms | Serialized finalizer | Immutable for a source-version boundary; a correction creates a new version, never in-place reinterpretation. |
| Candidate features, eligibility, expiry, and authorization metadata | Snapshot builder | Build from one coherent, versioned cut of finalized/current state. |
| Published signal snapshot | Publisher | Build privately then atomically replace the whole immutable pointer. |
| Quote policy, risk limits, and inventory | Quote/risk owner | Not owned or written by this design. A future approved adapter can only pass the allowed modifiers. |

There is exactly one writer for mutable per-symbol profile state. Different
symbols may have parallel shards; two workers must not update one symbol/session
accumulator. Readers never receive mutable accumulators, table views, or
references whose values can later change.

## Incremental work placement

The sequencer establishes a per-symbol event-time watermark:
`watermark = max_observed_exchange_ts - allowed_lateness`, where
`allowed_lateness` is predeclared and versioned. A trade is processed in
deterministic `(ts, receive_sequence)` order only after it is at or behind the
watermark. `receive_sequence` is operational tie-breaking only; it does not
make analytically tied latest timestamps eligible where the hypothesis excludes
them.

| Trigger | Off-hot-path work | Publication eligibility |
| --- | --- | --- |
| Deduplicated eligible trade | Validate finite positive price/quantity; assign all matching UTC sessions from the pinned calendar; classify aggressor by exchange flag, then quote, then tick fallback; update the open 60-second bar's buy/sell/total volume and price-level bucket; update each current-session volume, weighted price moments, delta, and profile histogram. | Do not publish per trade unless a registered candidate has a pre-registered per-trade decision cadence. Any such value is calculated from private updated state and stamped strictly after its contributing trade. |
| Bar end passes watermark | Finalize only `[bar_start, bar_end)` after `watermark >= bar_end`; calculate footprint and bar summary; update fixed rolling structures; evaluate bar-cadence features. | New snapshot only after every required input is final. A feature requiring preceding bars cannot use its own current/incomplete bar. |
| Session start | Resolve the UTC interval and create empty accumulators keyed by durable `session_id`. | No prior-session field becomes usable merely because a local-clock boundary happened. |
| Session end passes watermark | Finalize `[session_start, session_end)`, compute/persist `session_metrics` and profile histogram with exact window/version, and advance completed history. | Completed state first becomes eligible at a decision time strictly greater than `session_end`, not at equality. |
| Feature cadence | Read only bounded current/finalized state and calculate score, direction/modifier proposal, and diagnostics. | Publish only after source/version/expiry validation. A cross-session gap/overlap candidate runs once at its specified `session_start + 300s` event after its event-time boundary is final. |
| Backfill/replay | Rebuild deterministic state from a preceding checkpoint in event-time order, then reconcile with the live source/version cut. | It cannot overwrite a newer snapshot; only a coherent newer version may publish. |

Bounded serving state is proportional to configured lookback, registered
candidates, and retained profile levels—not every session trade. Full history
may be durable for research/replay, but is never scanned to serve a quote.

### Signal placement constraints

- Current-session VWAP deviation uses session-to-date weighted sums and a
  weighted second moment; no session scan is required. It is unavailable when
  volume or the deviation denominator is non-positive/non-finite.
- Cumulative-delta divergence is computed after a 60-second bar finalizes; its
  20 preceding bars are a fixed-size ring buffer. Classification-source coverage
  is accumulated with each bar.
- POC participation uses a finalized current bar and fixed 20-bar rolling median
  state, not a session scan.
- Prior/composite value-area, width regime, and HVN/LVN read immutable completed
  products. Composite history is at most five prior eligible sessions and width
  history at most 20 prior eligible same-name sessions. Ties/invalid denominators
  produce ineligibility, never substitution.
- Cross-session gap/overlap accumulates the first five-minute high/low and only
  finalizes after that window passes the watermark.

## Immutable snapshot contract

A publication is one immutable `SignalSnapshot` for one symbol and one as-of
state cut. Implementations may use a fixed-capacity symbol-indexed array or
prebuilt immutable symbol map. The quote loop does a constant-time symbol and
fixed-slot lookup from one atomically loaded snapshot reference; it does not
join, filter, aggregate, sort, allocate, or lock.

| Envelope field | Requirement |
| --- | --- |
| `snapshot_version` | Monotonically increasing opaque publication version; never reused. |
| `state_version` | Vector/identity for sequencer checkpoint, bars/sessions/profiles, calendar, builder, and configuration in the cut. |
| `symbol` | Exact source symbol; never shared across symbols. |
| `as_of_ts`, `published_at_ts`, `watermark_ts` | UTC event-time cut, UTC publication time, and UTC authorizing watermark. |
| `source_ts_min`, `source_ts_max` | UTC bounds of contributing live trade input; completed products expose their own window/version. |
| `active_sessions` | Zero or more `(session_id, session_name, session_start, session_end)` records because sessions overlap. |
| `calendar_version` | Pinned calendar and IANA timezone-data identity. |
| `valid_from_ts`, `expires_at_ts` | UTC validity interval. Absent, future, expired, or incoherent fields are unavailable. |
| `snapshot_status` | `shadow_only`, `eligible_pending_approval`, `active`, `stale`, or `invalid`. Initially only `shadow_only` is permitted. |
| `signals` | Fixed, independently versioned signal slots below. |

Each slot includes `signal_id`, `spec_version`, `feature_builder_version`,
`source_timestamp`, immutable `source_versions`, `decision_time`, all used
`session_ids`, `valid_from_ts`, `expires_at_ts`, and `validity` (`valid`,
`ineligible`, `expired`, `stale`, `rebuilding`, or `invalid`) with a reason.
It includes finite precomputed `score`, `direction`, bounded diagnostics, and
only these advisory controls:

| Field | Allowed range | Unavailable default |
| --- | ---: | ---: |
| `proposed_skew` | `[-1, 1]` | `0` |
| `proposed_spread_width` | `[0.5, 3]` | `1` |
| `proposed_unwind_pace` | `[0, 2]` | `1` |

The slot also carries `phase2_result_id`, literal `phase2_disposition`,
`approval_gate_id`, named shadow-evidence identity, and scoped risk-owner
approval identity/expiry. `active` requires `phase2_disposition == candidate`
and all approval evidence to be present, valid, and unexpired; all other states
use the unavailable defaults and are prohibited from influencing a quote.

The builder validates finiteness, bounds, source coherence, expiry, and
candidate/approval conditions before publication. It publishes unavailable slots
explicitly rather than retaining an older level. Publication is release/acquire
atomic pointer replacement (or equivalent immutable read-copy-update). A failed
build leaves the last coherent snapshot only until its expiry; then the slot is
unavailable. Publication is monotonic by `(as_of_ts, snapshot_version)` per
symbol, so replay cannot roll a reader backward.

Therefore quote consumption is O(1) time and O(1) additional space: atomically
load pointer, fixed symbol lookup, fixed slot lookup, and precomputed
status/expiry check. No trade/session scan is possible on that path.

## Reconnect, backfill, and disorder policy

1. On disconnect, mark affected state `rebuilding`/`stale`, retain durable
   offset/watermark/snapshot versions, and do not extend expiry to hide gaps.
2. Reconnect recovers from the durable event-time/sequence boundary through the
   feed point with configured overlap. Deduplicate by stable trade ID. An absent
   or conflicting ID marks dependent state invalid rather than guessed.
3. Reorder by the deterministic event-time key and replay from the last
   checkpoint preceding the earliest affected event. Rebuild affected bars,
   sessions, profiles, and features under the original calendar/config versions.
4. Publish only a newer coherent cut with event time no older than the reader's
   current cut. Affected slots remain unavailable until reconciliation completes.

A trade arriving after its interval finalized (`ts <= watermark`) is quarantined
and deterministically corrected, never silently mutated: record trade/event/
receive timestamps and affected windows; mark dependencies stale/invalid; replay
from the prior checkpoint into new immutable derived versions; then publish only
the corrected forward state under a new snapshot version. If it exceeds replay
horizon or raw replay input is unavailable, leave the state invalid through the
affected session and exclude it from shadow comparisons. Do not backdate a
shadow decision or treat corrected data as known at its original decision time.

Duplicate IDs are idempotently ignored after metrics/audit recording.
Conflicting payloads for one ID are integrity failures, not last-write-wins.
Equal timestamps are retained for aggregation, but features requiring a unique
latest input are ineligible on ties as specified by research.

## Session and DST transitions

The calendar creates local-session boundaries for the local calendar date and
converts them to UTC before assignment. Current definitions are Asia (UTC),
London (`Europe/London`), CME (`America/Chicago`), and NY
(`America/New_York`); treat this as versioned configuration, not fixed offsets.
Intervals are half-open: `session_start` is included and `session_end` excluded.
A trade can belong to concurrent defined sessions, so each accumulator is keyed
by durable `session_id`; display date is never the key.

At DST, construct local start/end using pinned IANA rules, convert each to UTC,
and persist those UTC boundaries. Do not add a fixed hour offset, infer a session
from UTC date, reuse yesterday's offset, or rewrite old IDs after a tzdb update.
A calendar/tzdb change receives a new `calendar_version` and requires
rebuild/replay before comparisons or approval. A session ends only after its
actual converted end passes the watermark; one overlapping session cannot reset
or finalize another. Transition records retain outgoing/incoming IDs.

## Forbidden quote-hot-path work

The quote hot path must not perform:

- raw-trade consumption, sequencing, deduplication, classification, or mutable
  accumulator updates;
- database/query/network I/O, durable writes, logging with synchronous I/O,
  reconnect handling, checkpointing, replay, or backfill;
- session/DST resolution; bar/session/history scans; joins, filters, sorts,
  grouping; profile/value-area/quantile/median/VWAP/stddev/footprint/composite/
  rolling-window computation;
- feature evaluation, numerical validation, authorization/result/config lookup,
  bounds calculation, serialization, allocation/copying, locks, or waiting on a
  state worker; and
- dynamic symbol/signal discovery or any fallback recomputation.

These operations are forbidden because their cost, contention, I/O, and
freshness depend on feed/session/history size and can violate the point-in-time
contract. The only allowed behavior is atomic immutable-load, O(1) fixed lookup,
and precomputed finite/expiry/status check. Unavailable data emits the defaults;
it never invokes a fallback calculation.

## Shadow-mode record and pre-activation comparisons

Shadow mode builds/publishes the same off-path snapshots but records observations
only. It neither controls the quote loop nor changes quotes/orders. Each
append-only record contains:

| Group | Required fields |
| --- | --- |
| Identity | `record_id`, `symbol`, `snapshot_version`, `state_version`, `signal_id`, `spec_version`, `feature_builder_version`, `calendar_version`, `environment_id` |
| Time/session provenance | `decision_time`, `published_at_ts`, `watermark_ts`, `source_timestamp`, `source_ts_min`, `source_ts_max`, validity interval, all `session_ids`, and every derived input version/window |
| Eligibility/approval | Snapshot/slot status, validity reason, `phase2_result_id`, `phase2_disposition`, `approval_gate_id`, named shadow evidence, scoped risk-owner approval identity/expiry, and evaluated gate state |
| Proposed effect | Score, direction, three modifiers, bounds, clip/rejection flags, and diagnostics |
| Market context | Available source trade/quote IDs; decision-time bid/ask/mid and timestamps when required; classification coverage, input freshness, denominators, and session identifiers |
| Outcome | Pre-registered target/horizon, exact source version, eligibility/exclusion reason, and future-observation availability. Append only after horizon under the same point-in-time rules. |
| Integrity | Feed epoch, receive-sequence boundary, duplicate/conflict/late flags, replay/correction lineage, and record-write status |

Before activation, a named gate must fail closed unless these comparisons are
complete:

1. **Promotion provenance:** every proposed active slot maps to a saved Phase 2
   result in `RESULTS_TEMPLATE.md` form with literal `candidate` disposition,
   evidence of the stated falsification, two-of-three fold-sign, permuted-null,
   and applicable naive-control conditions, plus named shadow evidence and
   scoped unexpired risk-owner approval.
2. **Point-in-time parity:** reproduce each eligible shadow feature from its
   immutable inputs and require predeclared-tolerance agreement of eligibility,
   session IDs, score/direction, and modifiers. Compare missingness, tied-latest
   exclusions, source times, and expiry separately; forward-filled values fail.
3. **Recovery parity:** segment by symbol, UTC session ID/name, feed epoch,
   reconnect, late correction, and calendar/DST version. Replays must match the
   original as-of cut or explicitly be unavailable/corrected; no historical
   shadow decision may be rewritten.
4. **Operational freshness:** compare publication delay, source age,
   stale/expired/unavailable rate, duplicate/conflict rate, late correction
   rate, and version regressions to predeclared limits.
5. **Policy envelope:** verify finite bounded modifiers, exactly the three
   allowed fields, and default/no-effect behavior for expired, unauthorized, or
   ineligible slots.
6. **Outcome parity:** after pre-registered horizons, join outcomes under the
   same quote freshness, cost, and exclusion rules as the candidate result and
   report required symbol/session/conditioning buckets. Incomplete horizons do
   not support a performance claim.

## Observability and fail-closed behavior

Emit metrics/traces/audit records off path, per symbol/session/signal: ingest
rate; event-time and watermark lag; reorder depth; duplicate/conflict/late
counts and replay horizon; bar/session finalization latency; accumulator/profile
cardinality; build/publish/expiry/rejection counts; source age; valid/ineligible/
stale/invalid slot count; calendar/DST version; and shadow record/outcome
completion count.

Alert on disconnect, watermark stall, source age past expiry, unresolved
conflict, replay failure, version regression, calendar mismatch, growing late
event queue, or any attempted activation without candidate disposition, named
shadow evidence, and unexpired scoped risk-owner approval. Retain source/version
lineage needed to reconstruct a shadow record. Failure always removes the
modifier at expiry or integrity loss; it never reuses stale state, computes in
the quote loop, auto-activates, or changes an execution path.
