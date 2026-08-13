# Deribit Walk-Forward Curve Replay Contract

## Purpose and boundary

This contract governs the rank-1 falsification replay for the Deribit BTC_USDC calendar-curve relative-value strategy. Its objective is to determine whether the signal survives execution-aware, point-in-time-valid evaluation; it is **not** a deployment authorization.

- **Venue and instruments:** Deribit BTC_USDC futures only. Both legs of every candidate trade MUST be Deribit instruments.
- **Excluded venue:** Binance data, symbols, prices, fees, specifications, and execution assumptions MUST NOT be loaded or used.
- **Decision state:** The standing decision is **NO PROMOTION**. A replay result can preserve that state through rejection or blockage; it cannot claim promotion unless every requirement in this contract is met and a separate decision process explicitly changes the decision.
- **Machine-readable output:** `basis/out/deribit_walkforward_curve_replay.json`.

## Required decision inputs and audit record

The output MUST retain sufficient raw or referenced point-in-time inputs for an auditor to reproduce each fold and each eligible observation. At minimum it MUST record:

- replay version, data snapshot identity, source paths or immutable source identifiers, run timestamp, and Deribit-only boundary assertion;
- ordered fold boundaries, training/test timestamps, purge interval, embargo interval, and the exact observations excluded by each;
- the candidate threshold grid, fitting objective, selected threshold for each fold, and the training-only statistics used to select it;
- for every eligible signal, the signal timestamp, both Deribit instrument names and maturities, direction, signal inputs, threshold used, and entry/exit timestamps;
- the exact synchronized two-leg BBO observations used at entry and at every diagnostic markout horizon, including timestamps, bid, ask, and freshness;
- point-in-time contract specifications and fee schedule provenance for both legs, including effective timestamps and validation status;
- latency and legging stress parameters, fill assumptions, stressed marks, and per-scenario outcome;
- fold aggregates separated into diagnostic markout, stress sensitivity, net PnL (when defensible), and eligibility/gate failures; and
- an explicit fold-level and run-level decision outcome with its reasons.

Missing provenance is not a neutral value. It MUST be represented as unavailable and MUST prevent any calculation or interpretation that requires it.

## Chronological walk-forward folds

Folds MUST be chronological and deterministic. Each fold consists of one contiguous training interval followed by one contiguous out-of-sample (OOS) evaluation interval. Training observations MUST precede OOS observations; no fold may train on, select from, or otherwise inspect its own OOS interval.

1. Sort observations by their event timestamp using a deterministic tie-breaker.
2. Define and persist all fold boundary timestamps before fitting thresholds.
3. For a given fold, build its candidate training set only from observations before that fold's OOS start, after applying purge and embargo rules below.
4. Fit the threshold exclusively on that remaining training set.
5. Freeze the selected threshold and apply it unchanged to that fold's OOS interval.
6. Aggregate OOS results only after all fold-level results and gates have been recorded.

Any parameter selected with OOS information—including threshold, horizon, contract-selection rule, fee, slippage, latency, or legging assumption—invalidates the affected fold for decision use. Such a fold MAY be retained as a diagnostic only and MUST be labeled `invalid_for_decision`.

## Purge and embargo

The replay MUST prevent overlapping information and realized-outcome leakage across the training/OOS boundary.

- **Purge:** Remove from training every observation whose signal, entry, exit, or any markout horizon overlaps the OOS start or reaches into the OOS interval. The purge width MUST be at least the maximum holding period plus the longest evaluated markout horizon and any required synchronization tolerance.
- **Embargo:** Exclude observations immediately after the OOS interval from subsequent eligible training or selection according to a predeclared embargo width. The embargo width MUST be at least the maximum period over which an OOS observation's realized outcome, contract lifecycle information, or execution state could leak into later fitting.
- The output MUST state the actual purge and embargo widths, their rationale, and counts/timestamps excluded under each rule for every fold.
- If the data cadence or timestamp precision cannot support applying the configured purge and embargo exactly, the fold MUST be `blocked`, not approximated silently.

## Frozen threshold fitting

A threshold is a fold-specific training artifact, not a global replay constant.

- The threshold candidate set, objective, eligibility rules, minimum training sample requirement, and tie-break rule MUST be fixed before replay.
- Each fold MUST choose its threshold using only that fold's purged and embargoed training data.
- The selected value MUST be serialized before evaluating OOS observations and MUST be traceable to the training statistics that selected it.
- If no candidate satisfies the predeclared training eligibility rules, the fold MUST be `blocked` for decision-valid OOS evaluation. It MUST NOT inherit a threshold from a later fold, an OOS fit, or a hand-picked global default.
- A threshold may be reported alongside diagnostic markouts, but diagnostic performance MUST NOT be represented as tradable PnL.

## Exact synchronized two-leg BBO marks

Each execution-aware observation requires exact, synchronized two-leg Deribit BBO inputs.

- Both legs MUST have a bid and ask from the specified Deribit source at the relevant timestamp.
- Entry and exit/markout marks MUST use the same declared synchronization rule for both legs. The output MUST retain each leg's source timestamp and the resulting inter-leg skew.
- A pair is eligible only when its inter-leg skew is within the predeclared maximum synchronization tolerance and each quote is within the predeclared freshness limit. Missing, stale, crossed, non-positive, or malformed BBOs make the observation ineligible.
- Long legs MUST be marked at the executable ask to enter and bid to exit; short legs MUST be marked at the executable bid to enter and ask to exit. Midpoint marks MAY be emitted only as a separately labeled diagnostic and MUST NOT be used for executable PnL.
- Contract selection, maturity ordering, and both leg names MUST be known at the point-in-time signal timestamp. A contract discovered retrospectively is not eligible.

Diagnostic markout is the movement of these executable or explicitly labeled non-executable marks after a qualifying signal. It is useful for signal assessment but is not net PnL unless the point-in-time economics gate and stress requirements also pass.

## Point-in-time contract-specification and fee gate

Net PnL is defensible only when all economics are known as of the decision and execution timestamps.

For each eligible candidate and each leg, the replay MUST have point-in-time-valid evidence for:

- instrument identity, expiry, settlement/currency, contract multiplier or size, tick size, and any quantity/notional conversion required to value the trade;
- fee schedule, fee currency, maker/taker treatment, fee tier or the conservative applicable fee assumption, and the schedule's effective period;
- any delivery, settlement, funding-like, or expiry-specific cashflow relevant to the evaluated holding interval; and
- provenance and effective timestamps showing that these facts were available at the relevant historical time, rather than inferred from a current snapshot.

If any required item is absent, unknown, inconsistent, or only available from a current snapshot, the observation MAY retain signal and markout diagnostics but its net PnL MUST be `unavailable`. It MUST NOT receive an assumed fee, a backfilled specification, zero cost, or a fabricated PnL.

**Current state:** the available artifacts do not provide decision-valid historical point-in-time contracts or fees. Consequently, current replay output cannot claim net PnL, positive or negative. Any current result that depends on those economics MUST be reported as `pnl_unavailable` and cannot support promotion.

## Legging and latency stress

The base markout view is insufficient for a paired calendar execution. Every economically eligible trade MUST also be evaluated under a conservative, predeclared stress set that captures paired-leg execution risk.

- **Latency:** Apply the configured adverse delay from signal observation to each leg's executable quote. The configuration MUST state the delay model, quote-selection rule, and treatment when the delayed quote is absent.
- **Legging:** Model the first leg as filled before the hedge leg, with the hedge filled using the adverse executable BBO after the configured legging delay. Directional exposure during the delay MUST be included.
- **Worst credible scenario:** The decision result MUST use the worst outcome across the predeclared credible latency and legging scenarios, not the most favorable scenario. Each scenario's parameters and outcome MUST be persisted.
- If the required stressed quote is unavailable, stale, or cannot be synchronized under the stated rule, that scenario is unavailable. A missing adverse scenario cannot be omitted to improve the result; it blocks decision-valid net-PnL evaluation for the affected observation or fold.

Stress sensitivity MUST be reported separately from base diagnostic markout and net PnL. A favorable base markout does not offset adverse or unavailable worst-credible execution stress.

## Eligibility criteria

An OOS observation is eligible for decision-valid net PnL only if all of the following are true:

1. It belongs to a chronological OOS interval governed by a training-frozen threshold.
2. The fold's training set passes predeclared minimum data and fitting criteria after purge and embargo.
3. Both Deribit BTC_USDC legs are known point-in-time, correctly ordered for the calendar spread, and satisfy the strategy's maturity and liquidity rules.
4. Exact synchronized, fresh, valid two-leg BBOs exist for entry, exit/markout, and every required stress scenario.
5. Point-in-time contract specifications and fees pass the economics gate for both legs.
6. The trade can be valued in a common, documented unit without retrospective assumptions.
7. The required worst-credible latency and legging stress produces a valid result.

The output MUST include counts for all candidates, signal-qualified observations, BBO-qualified diagnostics, economics-qualified PnL observations, and exclusions by reason. It MUST never treat an excluded observation as a zero-return trade.

## Result classes and fail-closed decisions

Every fold and the aggregate run MUST expose distinct fields for the following result classes:

| Result class | Meaning | Permitted decision use |
| --- | --- | --- |
| `diagnostic_markout` | Signal-conditioned movement based on labeled marks; may exist without decision-valid economics. | Signal diagnosis only; never sufficient for promotion. |
| `stress_sensitivity` | Outcome changes across stated latency/legging scenarios. | Risk diagnosis only unless all net-PnL gates pass. |
| `net_pnl` | Economics-qualified executable PnL using point-in-time specs, fees, and worst-credible stress. | Required, but not alone sufficient, for a promotion review. |
| `pnl_unavailable` | Required historical economic inputs are absent or invalid. | Fail closed; cannot support promotion. |
| `rejected` | Valid decision inputs show the predeclared OOS/economic/stress criteria are not met. | Explicit rejection; no promotion. |
| `blocked` | A decision-valid evaluation cannot be completed because a required gate, data invariant, or provenance requirement fails. | Explicit blockage; no promotion. |

A fold is **rejected** only when its required decision inputs are available and its predeclared criterion is adverse or insufficient—for example, non-positive required OOS net PnL after costs and worst-credible stress, unacceptable drawdown, or failure of a stated minimum sample/economic threshold.

A fold is **blocked** when a required decision input cannot be validated: examples include absent historical fees/specifications, missing exact synchronized BBOs required for a scenario, an unapplied purge/embargo, unavailable frozen-threshold training data, or non-Deribit contamination. `blocked` is not a favorable result, a skipped trade, or a zero-cost assumption.

The aggregate decision MUST fail closed:

- If any required fold is `blocked`, aggregate status is `blocked` unless a predeclared complete-case rule proves that the blocked fold is outside the claimed decision population; otherwise no PnL claim or promotion is permitted.
- If no required fold is blocked but one or more are `rejected`, aggregate status is `rejected`.
- Only a complete, economics-qualified, stress-qualified set of eligible folds with all predeclared acceptance criteria satisfied may be labeled `promotion_eligible`; that label is an input to a separate approval decision, not promotion itself.
- Under the current absence of decision-valid historical economics, the aggregate status MUST be `blocked` with `pnl_unavailable`; the strategy remains **NO PROMOTION**.

## Required JSON decision shape

`basis/out/deribit_walkforward_curve_replay.json` MUST make the above distinctions directly queryable. At a minimum, it MUST contain a run-level `decision` object and per-fold `decision` objects with status, reasons, and the gate results; fold records MUST include `training`, `oos`, `purge`, `embargo`, `frozen_threshold`, `bbo_validation`, `economics_validation`, `stress`, `diagnostic_markout`, and `net_pnl` fields (with explicit `unavailable` state where applicable).

No field may imply realized or net profitability when it represents only a signal markout, a midpoint calculation, an unstressed calculation, or a result missing point-in-time economic inputs. The report MUST make the current `blocked`/`pnl_unavailable` outcome and continuing **NO PROMOTION** decision unambiguous.
