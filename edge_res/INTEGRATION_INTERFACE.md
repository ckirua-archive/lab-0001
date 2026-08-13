# Profile-signal integration interface

## Purpose and boundary

This document defines the **state contract** between an offline profile-signal
publisher and a market-maker adapter. It defines state, validation, and control
composition only; it deliberately defines no transport, endpoint, engine, order,
or execution behavior.

A profile signal is advisory. It may affect only:

1. quote skew,
2. quote spread width, and
3. inventory-unwind pace.

It MUST NOT set a quote price, size, side, position limit, risk limit, trading
state, or execution instruction. Existing inventory and risk controls remain the
sole authority for those decisions.

All timestamps are ISO 8601 UTC instants with microsecond precision and a `Z`
suffix. All state is point-in-time: it describes only information available no
later than `decision_time`; it MUST NOT use a session-derived value until that
session's `session_end` is strictly before `decision_time`. A session ID follows
the profile-data contract: `name:UTC-session-start-ISO8601`.

## Envelope and compatibility

A published object is a `ProfileSignalState` with these envelope fields.
Consumers MUST reject an object that fails a required-field, type, bound,
compatibility, or gate check; they MUST then use the safe defaults in this
document.

| Field | Type / unit | Requirement and bounds |
| --- | --- | --- |
| `schema_name` | string | REQUIRED. Exactly `profile-signal-state`. |
| `schema_version` | integer | REQUIRED. Positive. A consumer MUST accept only versions it explicitly supports; an unsupported version is invalid, not partially interpreted. |
| `state_id` | string | REQUIRED. Opaque, nonempty, unique for the publication revision. |
| `state_version` | integer | REQUIRED. Positive, strictly increasing for a given `(symbol, decision_time)` revision stream. It is a monotonic publication ordering value, not a schema version. |
| `symbol` | string | REQUIRED. Nonempty canonical instrument identifier agreed by the adapter and its risk configuration. |
| `decision_time` | UTC timestamp | REQUIRED. The point in time at which all signal inputs were eligible. |
| `published_at` | UTC timestamp | REQUIRED. Time this immutable state was made available. MUST be greater than or equal to `decision_time`. |
| `valid_from` | UTC timestamp | REQUIRED. First instant at which the state may be considered. MUST equal `decision_time` unless a later activation time is explicitly represented by a new publication. |
| `expires_at` | UTC timestamp | REQUIRED. Exclusive upper bound: state is usable only when `valid_from <= now < expires_at`. MUST be later than `valid_from`. |
| `source` | object | REQUIRED source and session timing metadata defined below. |
| `quality` | object | REQUIRED quality and missingness metadata defined below. |
| `provenance` | object | REQUIRED candidate and result provenance defined below. |
| `activation` | object | REQUIRED validation and approval gates defined below. |
| `controls` | object | REQUIRED bounded advisory controls defined below. |

No consumer may infer a missing optional field, convert a local timestamp to
UTC, extend an expiry, or carry a previous state forward. Unknown fields MAY be
ignored only after the required fields and schema version have been accepted.

### Source and session metadata

`source` contains all of the following fields.

| Field | Type / unit | Requirement and bounds |
| --- | --- | --- |
| `source_timestamp` | UTC timestamp | REQUIRED. Timestamp of the newest raw input used by this state. MUST be no later than `decision_time`. |
| `source_watermark` | UTC timestamp | REQUIRED. Latest raw-input timestamp the publisher had fully considered; MUST be no later than `decision_time` and no earlier than `source_timestamp`. It is informational, not permission to use later data. |
| `input_window_start` | UTC timestamp | REQUIRED. Inclusive start of the raw-input lookback. MUST be no later than `source_timestamp`. |
| `input_window_end` | UTC timestamp | REQUIRED. Exclusive end of the raw-input window. MUST be no later than `decision_time` and later than `input_window_start`. |
| `session_id` | string | REQUIRED. Current decision session ID. |
| `session_name` | string | REQUIRED. Calendar session name contained in `session_id`. |
| `session_start` | UTC timestamp | REQUIRED. MUST match the start encoded by `session_id` and be no later than `decision_time`. |
| `session_end` | UTC timestamp or `null` | REQUIRED. The current session's planned calendar end when known; `null` only when the calendar has no finite end. It MUST be later than `session_start` when present. |
| `completed_session_ids` | array of strings | REQUIRED. Ordered newest to oldest. Every listed session was completed before `decision_time`; no duplicate IDs. Empty is permitted. |
| `calendar_version` | string | REQUIRED. Nonempty identifier for the predeclared UTC session calendar used to derive session fields. |
| `feature_builder_version` | string | REQUIRED. Nonempty immutable version or source revision of the feature builder. |

`source_timestamp` is data freshness, whereas `published_at` is delivery
freshness; both MUST be checked. `decision_time - source_timestamp` MUST NOT
exceed the adapter's configured maximum source age. The adapter MUST reject the
state if that limit is absent, nonpositive, or exceeded.

### Quality and missingness

`quality` has the following fields. It is intentionally explicit so a consumer
never treats unavailable evidence as neutral evidence.

| Field | Type / unit | Requirement and bounds |
| --- | --- | --- |
| `status` | enum | REQUIRED: `valid`, `partial`, `invalid`, or `missing`. Only `valid` is eligible for a non-default control effect. |
| `missing_inputs` | array of strings | REQUIRED. Stable names of unavailable required inputs; empty only for `valid`. |
| `excluded_reasons` | array of strings | REQUIRED. Stable names of ineligibility conditions or pre-registered exclusions; empty is allowed. |
| `classification_quality` | number or `null` | REQUIRED. Fraction of classified volume sourced from `exchange_flag`, in `[0,1]`, when the signal uses trade classification; otherwise `null`. |
| `completeness` | number | REQUIRED. Fraction of required signal inputs present and valid, in `[0,1]`. It MUST be `1` when `status` is `valid`. |
| `stale` | boolean | REQUIRED. `true` if any publisher freshness criterion failed. A stale state is not usable. |
| `diagnostic_code` | string or `null` | REQUIRED. Stable nonempty reason when status is not `valid` or `stale` is true; otherwise `null`. |

A state with `status != valid`, nonempty `missing_inputs`, `completeness != 1`,
`stale = true`, an expired validity interval, or a timestamp inconsistency MUST
produce safe defaults. `partial` is observable telemetry only; it has no live
control effect.

## Candidate and result provenance

`provenance` binds a state to the result that earned permission to enter shadow
mode. It contains every field below.

| Field | Type / unit | Requirement |
| --- | --- | --- |
| `phase` | string | REQUIRED. Exactly `phase_2`. |
| `hypothesis_id` | string | REQUIRED. Nonempty pre-registered hypothesis/experiment identifier. |
| `result_id` | string | REQUIRED. Immutable identifier of the saved Phase 2 result record. |
| `result_disposition` | enum | REQUIRED: `insufficient_data`, `rejected`, or `candidate`. Only `candidate` can pass activation. |
| `result_completed_at` | UTC timestamp | REQUIRED. Completion time of the immutable result record; MUST be no later than `published_at`. |
| `result_artifact_ref` | string | REQUIRED. Nonempty immutable reference to the result record and its analysis artifacts. |
| `data_extract_refs` | array of strings | REQUIRED. Nonempty immutable source/extract identifiers used by the result. |
| `target_definition` | string | REQUIRED. Nonempty target and horizon description from that result. |
| `feature_definition_version` | string | REQUIRED. Nonempty immutable version of the feature definition tested in the result. It MUST equal `source.feature_builder_version`. |
| `result_config_ref` | string | REQUIRED. Nonempty immutable reference to the saved fold, seed, quantile, control, and fee configuration. |

The adapter MUST treat a mismatch between the state feature version and the
candidate result's feature version as invalid. It MUST also reject `candidate`
when the cited record does not identify the required out-of-sample disposition
evidence: the stated falsification rule, at least two matching fold signs,
comparison with its permuted null, and comparison with its applicable naive
control. The publisher provides references, not a claim that performance was
validated.

## Advisory controls

`controls` carries the only values a quote adapter may consume. All values are
dimensionless multipliers. Each has a raw model value and a publisher-clamped
value; the adapter validates both and independently re-clamps the latter.

| Field | Type / unit | Requirement and hard bound |
| --- | --- | --- |
| `skew_multiplier_raw` | multiplier | REQUIRED finite number in `[-1, 1]`. Signed directional tilt: negative is toward selling / reducing long inventory; positive is toward buying / reducing short inventory. `0` is neutral. |
| `skew_multiplier` | multiplier | REQUIRED finite number in `[-1, 1]`. Publisher-clamped form of `skew_multiplier_raw`. |
| `spread_multiplier_raw` | multiplier | REQUIRED finite number in `[0.5, 3]`. `1` is unchanged; values above `1` widen and below `1` tighten a pre-existing spread. |
| `spread_multiplier` | multiplier | REQUIRED finite number in `[0.5, 3]`. Publisher-clamped form of `spread_multiplier_raw`. |
| `inventory_unwind_pace_raw` | multiplier | REQUIRED finite number in `[0, 2]`. Multiplies only the existing inventory-unwind pace; `1` is unchanged, `0` requests no signal-added urgency, and `2` is the maximum request. |
| `inventory_unwind_pace` | multiplier | REQUIRED finite number in `[0, 2]`. Publisher-clamped form of `inventory_unwind_pace_raw`. |
| `signal_components` | array | REQUIRED, possibly empty. Each element has `hypothesis_id`, `score` (finite number), `direction` (`-1`, `0`, or `1`), `weight` (finite number in `[0,1]`), and `eligible` (boolean). It is explanation only; aggregate control fields above are authoritative. |

A publisher MUST set each clamped value to `clamp(raw, hard_min, hard_max)`.
The adapter MUST reject rather than repair a state if any raw value is outside
its hard bound or any clamped value differs from that formula. This makes an
out-of-contract publisher failure fail closed. A signal may not encode a fourth
control, a quote level, or a size adjustment in `signal_components`.

## Atomic publication and selection

The publisher MUST construct and validate a complete immutable state before it
is visible. Publication is atomic at the object level: a reader observes either
one complete state bearing a single `state_id` and `state_version`, or no state;
it MUST never combine fields from different publications or see a partially
written object.

For each symbol, the adapter selects at most one state whose `valid_from <= now
< expires_at`. If several usable complete states are available, it selects the
one with the greatest `state_version`; a tie in `state_version` is invalid and
falls back to defaults. It MUST reject a replacement whose `state_version` is
lower than the last accepted version for that symbol. A new publication replaces
the whole prior object; field-by-field merge, session scanning, score
recalculation, and historical-state lookup are prohibited on the quote path.

The adapter MUST maintain an O(1) latest-state slot per symbol. Publication
updates that slot only after every validation in this document succeeds.
Readers take one immutable slot snapshot for a quote decision. Expiry is checked
at read time. There is no grace interval, cache extension, forward fill, or
fallback to a previous state after expiry or invalidation.

## Activation gates

`activation` is a required, signed-or-otherwise-verifiable policy record; this
document does not prescribe its transport or signature mechanism. It contains:

| Field | Type / unit | Requirement |
| --- | --- | --- |
| `mode` | enum | REQUIRED: `disabled`, `shadow`, or `active`. |
| `phase_2_candidate_gate` | object | REQUIRED: `gate_id`, `approved_by`, and `approved_at` (UTC timestamp), all nonempty. It attests that the named immutable `provenance.result_id` has disposition `candidate`. |
| `shadow_evidence_gate` | object | REQUIRED: `gate_id`, `evidence_ref`, `approved_by`, and `approved_at` (UTC timestamp), all nonempty. `evidence_ref` identifies immutable shadow-mode evidence for this symbol, candidate result, and feature version. |
| `risk_owner_approval` | object | REQUIRED: `approval_id`, `risk_owner_id`, `approved_at` (UTC timestamp), `scope` object, and `expires_at` (UTC timestamp). All identifiers are nonempty; approval is valid only when `approved_at <= now < expires_at`. `scope` MUST name this `symbol`, `hypothesis_id`, `result_id`, and `feature_definition_version`. |
| `activation_reason` | string | REQUIRED. Nonempty human-readable change reason. |

The following transition rules are mandatory:

- `disabled` has no signal effect, regardless of any other fields. It MAY omit no
  required gate fields; all required fields remain present and parseable.
- `shadow` requires `provenance.phase = phase_2`,
  `provenance.result_disposition = candidate`, and a valid
  `phase_2_candidate_gate`. It MUST record signal outputs and hypothetical
  composed controls, but MUST have zero effect on quotes or inventory actions.
- `active` requires all valid `shadow` requirements, a valid
  `shadow_evidence_gate`, and a currently valid `risk_owner_approval` whose
  scope exactly matches the state. No implicit approval, generic approval, stale
  approval, or approval for another symbol, candidate, or feature version may
  substitute.
- Any failed, missing, malformed, expired, unverifiable, or mismatched gate
  forces effective mode to `disabled` for that state. The adapter MUST NOT
  downgrade an invalid `active` state to live-like shadow behavior without an
  explicit valid `shadow` mode state.

Thus no signal may influence live quotes absent all three: a Phase 2 `candidate`
result, named shadow evidence, and a named, in-scope, unexpired risk-owner
approval.

## Composition with existing controls

Let the existing quoting/risk stack, without a profile signal, produce:

- `base_skew`: its signed inventory/risk skew adjustment;
- `base_spread`: its valid, positive spread width;
- `base_unwind_pace`: its nonnegative inventory-unwind pace; and
- its own hard risk constraints, inventory limits, kill switches, quoting
  eligibility, price bands, and final clamps.

The adapter MUST evaluate all existing controls first and preserve their
eligibility decision. If the existing stack suppresses or disables quoting, the
profile signal MUST NOT re-enable it. In particular, signal controls are
advisory inputs below—not replacements for the base controls:

```text
s = clamp(skew_multiplier, -1, 1)
w = clamp(spread_multiplier, 0.5, 3)
u = clamp(inventory_unwind_pace, 0, 2)

profile_skew = s * configured_max_profile_skew
proposed_skew = base_skew + profile_skew
proposed_spread = base_spread * w
proposed_unwind_pace = base_unwind_pace * u

final_skew, final_spread, final_unwind_pace =
    existing_risk_final_clamps(proposed_skew, proposed_spread, proposed_unwind_pace)
```

`configured_max_profile_skew` is a pre-existing adapter/risk configuration in
the same unit and sign convention as `base_skew`; it MUST be finite and
nonnegative. The adapter MUST reject signal effect if this configuration is
missing or invalid. It MUST apply its existing final risk clamps after profile
composition; the profile contract supplies no authority to relax those clamps.
If the existing stack has separate buy/sell or inventory-direction constraints,
it applies them after the proposed values and remains authoritative.

The exact sign of `base_skew` is stack-specific. Before enabling `active`, the
adapter MUST map the contract's stated signal direction to that convention in a
reviewed configuration and demonstrate in shadow evidence that a positive signal
does not increase a long inventory or worsen any configured inventory breach.
The contract does not permit a guessed sign mapping.

### Deterministic safe defaults

The effective controls are exactly:

```text
effective_mode = active only if every envelope, quality, expiry, provenance,
                 and active-gate check passes; otherwise disabled

if effective_mode != active:
    skew_multiplier = 0
    spread_multiplier = 1
    inventory_unwind_pace = 1
```

Those defaults yield `profile_skew = 0`, `proposed_spread = base_spread`, and
`proposed_unwind_pace = base_unwind_pace`. They apply for missing state,
unsupported schema, invalid fields, stale source, expired state, out-of-order or
tied version, missingness, missing candidate, absent shadow evidence, absent or
expired risk approval, quote-path read failure, and every other fail-closed
condition. In `shadow` mode, the adapter MAY compute and record the proposed
values using the same formula, but it MUST submit the defaults to live quoting.

## Minimal example payload

This is illustrative state data, not a transport message and not evidence of a
validated signal. The example is in `shadow` mode, so its advisory values cannot
affect live quotes.

```json
{
  "schema_name": "profile-signal-state",
  "schema_version": 1,
  "state_id": "pss:BTC-USD:2026-08-10T14:30:00.000000Z:42",
  "state_version": 42,
  "symbol": "BTC-USD",
  "decision_time": "2026-08-10T14:30:00.000000Z",
  "published_at": "2026-08-10T14:30:00.120000Z",
  "valid_from": "2026-08-10T14:30:00.000000Z",
  "expires_at": "2026-08-10T14:31:00.000000Z",
  "source": {
    "source_timestamp": "2026-08-10T14:29:59.800000Z",
    "source_watermark": "2026-08-10T14:29:59.900000Z",
    "input_window_start": "2026-08-10T14:10:00.000000Z",
    "input_window_end": "2026-08-10T14:30:00.000000Z",
    "session_id": "regular:2026-08-10T13:30:00Z",
    "session_name": "regular",
    "session_start": "2026-08-10T13:30:00.000000Z",
    "session_end": "2026-08-10T20:00:00.000000Z",
    "completed_session_ids": ["regular:2026-08-09T13:30:00Z"],
    "calendar_version": "calendar-2026-08-01",
    "feature_builder_version": "feature-rev-8f3c2a"
  },
  "quality": {
    "status": "valid",
    "missing_inputs": [],
    "excluded_reasons": [],
    "classification_quality": null,
    "completeness": 1,
    "stale": false,
    "diagnostic_code": null
  },
  "provenance": {
    "phase": "phase_2",
    "hypothesis_id": "session-vwap-deviation",
    "result_id": "phase2-result-2026-08-10-vwap-01",
    "result_disposition": "candidate",
    "result_completed_at": "2026-08-10T12:00:00.000000Z",
    "result_artifact_ref": "immutable-result-ref",
    "data_extract_refs": ["immutable-extract-ref"],
    "target_definition": "pre-registered directional target and horizon",
    "feature_definition_version": "feature-rev-8f3c2a",
    "result_config_ref": "immutable-analysis-config-ref"
  },
  "activation": {
    "mode": "shadow",
    "phase_2_candidate_gate": {
      "gate_id": "candidate-gate-01",
      "approved_by": "research-owner-01",
      "approved_at": "2026-08-10T12:05:00.000000Z"
    },
    "shadow_evidence_gate": {
      "gate_id": "not-applicable-until-active",
      "evidence_ref": "not-applicable-until-active",
      "approved_by": "not-applicable-until-active",
      "approved_at": "2026-08-10T12:05:00.000000Z"
    },
    "risk_owner_approval": {
      "approval_id": "not-applicable-until-active",
      "risk_owner_id": "not-applicable-until-active",
      "approved_at": "2026-08-10T12:05:00.000000Z",
      "expires_at": "2026-08-10T12:05:01.000000Z",
      "scope": {
        "symbol": "BTC-USD",
        "hypothesis_id": "session-vwap-deviation",
        "result_id": "phase2-result-2026-08-10-vwap-01",
        "feature_definition_version": "feature-rev-8f3c2a"
      }
    },
    "activation_reason": "Candidate admitted to shadow measurement only"
  },
  "controls": {
    "skew_multiplier_raw": -0.25,
    "skew_multiplier": -0.25,
    "spread_multiplier_raw": 1.15,
    "spread_multiplier": 1.15,
    "inventory_unwind_pace_raw": 1.10,
    "inventory_unwind_pace": 1.10,
    "signal_components": [
      {
        "hypothesis_id": "session-vwap-deviation",
        "score": 1.4,
        "direction": -1,
        "weight": 1,
        "eligible": true
      }
    ]
  }
}
```
