# Deribit BTC basis and futures-curve program decision

**Decision date:** 2026-08-10  
**Venue boundary:** **Deribit only** for every order, fill, hedge, unwind, settlement, fee, collateral balance, and PnL observation. Binance Vision is delayed archive data used only in a completed-feature ablation. It is never a venue, BBO, executable price, order route, hedge, fee source, or PnL leg.

## Executive decision

**NO PROMOTION.** No tested strategy is approved for deployment, paper execution presented as live-equivalent, capital allocation, or a profitability claim. `out/deribit_strategy_scorecard.json` explicitly reports `any_deployable_strategy=false`, zero deployable strategies, and unavailable PnL for all six families.

The selected **research architecture** is:

1. **signal:** same-quote, same-settlement-family Deribit dated-futures calendar-curve relative value; and
2. **execution experiment:** a Deribit-only maker-first first leg with an immediate Deribit hedge after each actual partial fill, compared with an all-taker pair and an observed Deribit combo where available.

This selection means “best next falsification experiment,” **not** “best return,” “profitable,” “tradable,” or “ready.” Calendar relative value is first because its point-in-time signal, strict two-sided executable endpoints, and chronological holdout make the missing work concrete. Its current price evidence is adverse: holdout residual convergence is positive about 65% of the time at 10 minutes and one hour, while the corresponding crossed-pair executable markout is strongly negative and never positive in those samples. Contract-normalized PnL is unavailable. Maker-first is selected as the execution layer because entry crossing cost is the obvious observed failure mode, but its fills and hedges are counterfactual sensitivities, not execution evidence.

The immediate next step is to **extend immutable Deribit capture** until it can support the precommitted purged rank-one replay. The completed replay has only 2,052 signal buckets, so it cannot form even one valid fold; this is a fail-closed sample-sufficiency result, not a PnL result. Only after the extended-capture replay passes may a fully instrumented, minimum-size Deribit-only canary through one dated expiry follow. That canary acquires own-order lifecycle, latency, fee, margin, collateral, and delivery cash-flow evidence; it is not strategy promotion and cannot by itself establish profitability.

## Evidence vocabulary

These terms are not interchangeable anywhere in this decision:

| Term | Meaning | What it does not mean |
|---|---|---|
| Signal convergence | A curve residual or basis feature moves toward its reference value at a later exact endpoint. | No fill, fee, hedge, cash flow, or PnL is implied. |
| Executable markout | Side-signed change from crossed Deribit entry prices to later crossed Deribit unwind prices. | It is not realized PnL when sizing, fills, fees, or account cash flows are missing. |
| Sensitivity | A counterfactual under declared size, queue, latency, metadata-persistence, or funding-unit assumptions. | It is not an observed fill or a defensible historical trade. |
| Realized PnL | Cash-account result from actual or fully reconstructable fills with verified units, fees, funding/delivery, and currency ledgers. | Unavailable values are not zero. |
| Deployability | Point-in-time specifications, execution, costs, risk, operations, and OOS evidence all support controlled use. | Research rank and diagnostic predictiveness do not confer deployability. |

A reported count of zero realized trades is a count. An unavailable PnL is **unavailable**, never zero. Mark, midpoint, oracle, index, and delayed reference prices are never treated as executable fills or exits.

## Six-strategy decision scorecard

The JSON scorecard ranks by scientific actionability, with profitability explicitly excluded. The independent program decision reorders execution architecture ahead of the other blocked families. Both rankings are shown so the distinction is auditable.

| Decision priority | Strategy | JSON actionability rank | Current quantitative evidence | PnL / deployment decision |
|---:|---|---:|---|---|
| 1 | **Calendar curve relative value** | 1 | **Rank-one replay evidence:** 2,052 signal buckets are insufficient for the precommitted 1,440-training / 24h+5s-purge / 720-OOS fold, so the executed replay emits zero folds, zero OOS selections/endpoints, and `decision=blocked`. Existing evidence: 9,987 maturity signals; 1,572 emitted candidate pairs. Holdout: 10m residual convergence 64.78% (`n=230`) versus crossed-pair median markout **-8.8470 bps** (`n=238`, positive rate 0%); 1h convergence 66.50% (`n=206`) versus median markout **-8.4649 bps** (`n=217`, positive rate 0%). | Best research candidate; replay `trade_pnl_status=unavailable`, not zero; **no promotion**. Extend immutable Deribit capture, then rerun the frozen replay before any canary. |
| 2 | **Maker-first paired execution** | 4 | 1,376 eligible opportunities; first 500 replayed; 45 queue × latency × native-size scenarios; 193 modeled first-leg fills and 53 complete hedges summed across sensitivities. | Diagnostic counterfactual only. Historical units/fees and own order events are absent; no promotion. |
| 3 | **Spot-dated cash carry** | 2 | 41 overlap instrument-days; 228 eligible aligned-size observations; 96 full-entry sensitivity fills; 0 defensible realized trades; 0 holdout closed sensitivity trades. | Research only. Delivery, financing, margin, spot units, and historical fees are incomplete; PnL unavailable. |
| 4 | **Perpetual funding basis** | 6 | 5,945 funding observations. Spot/perpetual 5m holdout basis-z mean reversion has Pearson `-0.6002` (`n=1,753`), but raw funding to next basis change is `-0.0080` (`n=1,755`). | Funding is not interpretable as a cash accrual; 0 trade/cash-PnL results; blocked pending semantics. |
| 5 | **Simple passive spot-MM baseline and calibrated profile-MM** | 3 | The `BTC_USDC` baseline's 492 modeled fills across two queue sensitivities retain negative 1s–30s executable markouts (10s: -2.0061/-1.9644 bps). Separately, `out/deribit_profile_mm_calibration.json` covers 273,877 BBO snapshots and 9,252 prints in one chronological 60/40 split with four train scenarios and one frozen OOS scenario. | Both are modeled fill/markout sensitivities, not actual fills or PnL; the calibration gate is `no_promotion`. |
| 6 | **Binance delayed-reference ablation** | 5 | 76,793 holdout decision rows; 8 comparisons; 5 improve, 3 do not. Row-weighted RMSE reduction is only **0.004342 bps** and the required all-comparisons consistency rule fails. | **Remove** from the selected model. Predictiveness diagnostic only; Binance is never an execution or hedge venue. |

Why the two rankings differ: `out/deribit_strategy_scorecard.json` places cash carry and passive MM above maker-first on current data readiness. The final program priority instead puts maker-first second because it is the execution component directly paired with the rank-one curve hypothesis and attacks observed entry crossing cost. This is a research-program sequencing choice, not a claim that maker-first performed better.

## Quantitative synthesis

### Feed, contract, and lifecycle reality

`out/deribit_feed_funding_audit.json` observed 4,743,033 book snapshots, 143,770 trades, 4,099,578 asset contexts, 54,647 perpetual rows, 950,871 price-index rows, 1,588 lifecycle events, and 80,413 estimated-expiration-price rows. It found 136 BTC instrument-days, 41 same-quote spot/dated-future overlap instrument-days, and 10 same-quote futures-curve overlap quote-days.

That is enough for point-in-time price signals and conservative BBO diagnostics. It is not enough for contract-normalized capacity, funding cash accrual, delivery PnL, account margin reconstruction, or order-level queue replay. `out/deribit_instrument_specs.json` is a current snapshot with 22 active instruments, 10 linear and 12 reversed contracts. Its per-instrument historical validity is `not_asserted`; it must not be backfilled into earlier decisions. Current metadata is not historical metadata.

The lifecycle/capacity artifact reports zero deployable dated USDC pairs. Raw displayed futures amount remains venue units until the decision-valid `instrument_type`, `amount` unit, multiplier/contract size, currency family, lot/minimum, and settlement rule are attached. A USD inverse future must never be relabelled a USDC-linear hedge based on its name.

### Calendar curve: convergence exists, execution evidence is negative

`out/deribit_calendar_curve_sim.json` uses completed one-minute buckets, books received by the bucket close, freshness and source-skew limits, active/pre-expiry instruments, and at least three contemporaneous futures. It fits a Theil-Sen term-carry curve and excludes the target maturity from its own prediction. Exact endpoint books are required; unavailable endpoints remain unavailable.

Across all data, 10m residual convergence is positive 63.68% (`n=636`) and 1h convergence is positive 65.52% (`n=580`). This persists in the chronological 30% holdout at 64.78% and 66.50%, respectively. That is signal evidence.

It does not survive crossed execution. The full-sample mean gross executable pair markout is **-27.3884 bps at 10m** (`n=664`, median -8.2987, positive rate 0%) and **-28.2433 bps at 1h** (`n=610`, median -8.1525, positive rate 0%). Holdout means are -27.3490 and -27.6087 bps. These diagnostics buy the cheap contract at its ask, sell the rich contract at its bid, then unwind at the exact later cheap bid/rich ask. No midpoint-fill rescue is permitted.

The correct conclusion is not that the curve signal is profitable. It is that a genuine point-in-time convergence effect is measurable, the all-crossed implementation is currently uneconomic, and maker-first/observed-combo execution is a sharply falsifiable next test. PnL remains unavailable because historical contract units and fees are not verified.

### Rank-one walk-forward replay: executed and blocked by sample sufficiency

`out/deribit_walkforward_curve_replay.json` is the executed rank-one replay artifact. Its precommitted configuration requires **1,440 training buckets**, **720 OOS buckets**, a **24-hour maximum holding horizon**, and **5 seconds of latency**. The available capture contains only **2,052 signal buckets**. A valid chronological fold must place the 24h+5s purge between training and OOS; at one-minute decision cadence that is 1,441 excluded buckets, so one fold requires at least $1{,}440 + 1{,}441 + 720 = 3{,}601$ signal buckets. No purged fold can therefore exist in the current capture.

The artifact consequently reports `decision=blocked`, `trade_pnl_status=unavailable`, zero folds, zero OOS selections, and zero exact OOS endpoints; it reports no net PnL and retains `no_promotion=true`. This is rank-one falsification evidence about insufficient sample length—not a zero-PnL observation and not positive or negative PnL evidence. The immediate next action is longer immutable Deribit capture sufficient for the same frozen, purged replay. A minimum-size Deribit-only canary is gated on that offline replay passing.

### Cash carry: reconciling zero earlier entries with 96 newer sensitivities

The earlier `out/deribit_btc_basis_study.json` and `DERIBIT_BTC_BASIS_RESEARCH.md` used a four-day, one-BTC-equivalent, all-taker configuration: enter only above 12% annualized basis and above a fixed 24 bps round-trip cost, exit at 4% or 24 hours. It produced **0 entries, 0 trades, and 0 bps simulated PnL**. That remains the correct negative result for that exact model and window; costs must not be lowered and midpoints must not be introduced merely to manufacture entries.

The newer `out/deribit_cash_carry_sim.json` answers a different question. It examines post-metadata-capture aligned depth under an explicitly unverified assumption that `BTC_USDC` stored size is BTC and that the captured current contract semantics/commissions persist to the cutoff. It sweeps assumed sizes, all-taker versus maker-entry fee treatment, slippage, and 0/10/25 bps entry thresholds. It finds 228 eligible aligned-size observations and **96 “full-entry fills” across sensitivities**.

Those 96 are not a contradiction and not trades. They are repeated counterfactual grid outcomes on a later/narrower sample with different thresholds, assumed sizes, and unverified forward metadata persistence. The report itself records 0 defensible realized trades, no defensible equity curve, 0 holdout closed sensitivity trades, no usable near-expiry hold-through, and no reverse carry without borrow data. Its `net_pnl_usdc_sum: 0` fields accompany `equity_curve_available: false`; they must not be quoted as observed zero PnL. Cash PnL is unavailable.

### Perpetual basis: feature behavior without funding economics

`out/deribit_perpetual_basis_sim.json` shows that spot/perpetual basis z-scores mean-revert over short horizons, but its raw funding field barely predicts the next 5m basis change. `out/deribit_feed_funding_audit.json` classifies stored funding as `not_interpretable_as_rate_or_cash_accrual`: interval, scaling, accrual convention, notional basis, settlement currency, and actual payment events are absent. Hypothetical 1h/8h and decimal/bps funding scenarios are sensitivities only. Therefore there is no funding-carry PnL, no claim of 0 PnL, and no perpetual substitution for dated convergence.

### Maker-first execution: useful state-machine diagnostic, not fill evidence

`out/deribit_paired_execution_sim.json` rests the less-liquid leg in a perpetual/September-future diagnostic pair, then uses the first Deribit book strictly after modeled fill plus 0/100/500/1,000/2,000 ms latency for the aggressive hedge. Native sizes are 0.0001/0.001/0.005 and queue-ahead fractions are 0/0.5/1.0. A qualifying later print must consume queue plus the whole order; a cancel-race interval is modeled.

All 500 replayed opportunities precede the current metadata snapshot. Queue priority, acknowledgements, actual fills, cancel timing, historical sizing/fees, and unmatched liquidation are unobserved. Counts are summed over overlapping sensitivities, so 193 modeled fills and 53 complete hedges are not unique actual opportunities and not realized PnL. The artifact correctly labels promotion status `diagnostic_only`.

### Passive spot MM and Binance reference

`out/deribit_mm_replay.json` models queue consumption for a symmetric `BTC_USDC` spot baseline. It neither calibrates own queue position nor includes complete fees and inventory liquidation. Negative executable markouts reject that simple baseline for promotion but remain markout sensitivities, not a realized loss estimate.

### 300-print POC/HVN/LVN/gap quote-selection replay

`out/deribit_profile_mm_replay.json` tests a distinct **Deribit-only, single-instrument passive quote selection hypothesis**. It deliberately interprets the chart setting as a completed, non-overlapping **300-trade-print** bar—not an unverified vendor definition of “300 ticks.” Each 0.5 USD-tick profile produces a POC, HVNs at at least 70% of POC print count, strictly interior LVNs at at most 20%, and gaps spanning at least two untraded ticks. A POC is “naked” only after profile completion and until a strictly later Deribit print retouches its tick.

At each fresh one-second BTC_USDC BBO the rule selects exactly one passive side only when the nearest naked POC is at least 2 bps away: bid below the POC or ask above it. It suppresses that side when the displayed price lies in the latest profile's LVN or gap. This is a short-horizon **mean-reversion quote filter**, not statistical arbitrage: it has one instrument, no hedge, and no locked spread.

The four-day replay covers 269,385 BBO snapshots and 8,943 prints, producing 29 completed profiles and 81,312 fresh decision times. The selector was active at 35,559 decision times. The existing later-print queue-consumption sensitivity model yields 42 modeled fills at zero queue-ahead and 28 at 50% displayed-queue-ahead; their mean 30-second executable markouts are **-0.9823** and **-1.7029 bps**, respectively. These values omit fees, acknowledgements, latency, partial fills, priority, and realized inventory liquidation. They reject promotion; they do not estimate realized losses or PnL.

`deribit_inventory_quote_model.py` supplies the policy used by the calibration replay: up to three L2 post-only intents per permitted side; a reservation price from 60-print Deribit VWAP, L1 microprice, and the nearest naked POC; a fixed two-tick inventory skew; and rejection of a ladder whose worst-case same-side fills exceed the 0.003 BTC hard cap. The executed replay below applies that policy only through an L2 queue/timing sensitivity grid—not as an actual-fill result. Its zero cap-breach counter is a modeled-path result; the live captured L2 example and deterministic tests remain policy/cap evidence, not execution evidence.

#### Calibrated inventory-aware sensitivity replay

`out/deribit_profile_mm_calibration.json` records the completed Deribit-only `BTC_USDC` replay: 273,877 BBO snapshots from `1786012348653` to `1786381987700` and 9,252 prints from `1786012348654` to `1786381986595`. It fixes one chronological 60/40 split, four train candidate scenarios, and one frozen OOS scenario. The frozen sensitivity grid uses queue-ahead fractions 0 and 0.5, 0 ms quote latency, and 1,000/2,000 ms cancel latency; these are sensitivity inputs, not calibrated execution parameters.

The policy remains 300 non-overlapping prints at $0.50 ticks, 60-print VWAP plus L1 microprice plus naked POC, a two-tick inventory skew, at most three L2 intents, and a 0.003 BTC hard cap. This is distinct from the negative-markout one-quote baseline above: neither replay establishes actual fills, realized inventory liquidation, or PnL. `actual_fill_pnl_status` is `unavailable`; every simulated fill and markout is sensitivity evidence.

All completeness flags other than chronological inputs are false: calibrated latency, L2 queue/cancel calibration, observed inventory liquidation, complete own-order lifecycle, partial fills, reconciled ledger, and verified fees. Although the hard-cap, unknown-terminal-state, and unresolved-sequence-gap counters are all zero, they count modeled sensitivity paths or numeric gate inputs only. The artifact's gate therefore reports `promotion_status=no_promotion` and `promotion_eligible=false`: own-order lifecycle, queue, timing, partial-fill, fee, and reconciliation evidence remain unavailable. No broader strategy decision changes.

The earlier `out/binance_reference_feature_study.json` already failed its quote-skew evidence rule: Q5 directional hit rate was 23.35% despite a +0.0104 bp Q5-minus-Q1 one-second return spread. The broader `out/binance_conditioned_basis_study.json` tests completed, backward-joined Binance VWAP innovation and signed flow against Deribit-only basis/curve models. Five of eight comparisons improve, but the weighted gain is economically tiny and inconsistent. Decision: remove the Binance features. Missing Binance data is not filled forward, and no future version may turn the archive into a live Binance price or leg without a separate scope decision—which this program does not make.

### Delayed BTCUSDC session-profile ablation

`out/binance_profile_reference_study.json` fixes the research-session convention to UTC Asia 00:00–08:00, London 08:00–13:00, and CME 13:00–21:00. Its delayed BTCUSDC profiles use 10 USD bins, POC, a 70% value area, and VWAP; each is available only after its session closes and is then backward-joined to the exact later completed Deribit `BTC_USDC` mid at +5 minutes. Extreme thresholds are fit on the chronological training split and frozen for holdout. Descriptively, POC-distance low/high extremes have +0.8501/-0.2051 bp mean 5-minute returns (447/543 rows), while VWAP-distance low/high extremes have +0.2283/-0.1293 bp (329/758 rows), consistent with reversion.

Those repeated minute rows arise from only 12 completed profiles, versus the precommitted minimum of 30 independent sessions. The result is therefore **`insufficient_independent_sessions`**, not a signal: it does not override the Binance-feature **remove** decision and is not promoted to a live or executable feature.

## Selected calendar-curve signal

### Eligible universe

At decision time $t$, use only active **dated** Deribit BTC futures in one verified quote/counter/settlement and instrument-type family. Every leg must have a metadata version effective and received before the decision, an expiry $T_i>t$, a fresh uncrossed reconstructed book, valid tick/amount rules, and no already-observed terminal lifecycle state. Do not mix USDC-linear and USD-inverse contracts, do not infer units from symbols, and do not include a perpetual in the selected production hypothesis.

Let $S_t$ be a contemporaneous Deribit spot reference used only to normalize curve shape, and let

$$
\tau_{i,t}=\frac{T_i-t}{365.25\times24\times3600\times1000},\qquad
c_{i,t}^{mid}=\frac{\log(F_{i,t}^{mid}/S_t^{mid})}{\tau_{i,t}}.
$$

Fit a robust Theil-Sen line to $(\tau_{j,t},c_{j,t}^{mid})$ for $j\ne i$. The leave-one-maturity-out residual is

$$
r_{i,t}=c_{i,t}^{mid}-\widehat c_{-i,t}(\tau_{i,t}),
\qquad
z_{i,t}=\frac{r_{i,t}-\operatorname{median}_j(r_{j,t})}
{1.4826\,\operatorname{MAD}_j(r_{j,t})}.
$$

All transforms, maturity/liquidity bands, residual thresholds, holding horizons, freshness limits, and MAD floors are learned in the training fold and frozen before the next OOS block. If fewer than three eligible maturities remain or MAD is degenerate, emit no signal.

For a cheap maturity $c$ and rich maturity $r$, require $r_{r,t}-r_{c,t}$ and its robust score to exceed the frozen threshold. Define the executable opening deviation

$$
d_t^{open}=10^4\left[\log\!\left(\frac{F_{r,t}^{bid}}{F_{c,t}^{ask}}\right)-\widehat g_t(\tau_r,\tau_c)\right],
$$

where $\widehat g_t$ is the training-frozen curve-implied rich/cheap log spread. Signal convergence at horizon $h$ is

$$
C_{t,h}=(r_{r,t}-r_{c,t})-(r_{r,t+h}-r_{c,t+h});
$$

$C_{t,h}>0$ is only convergence. The equal-delta crossed executable pair markout, before verified sizing and cash costs, is

$$
M_{t,h}=10^4\left[
\log\!\left(\frac{F_{c,t+h}^{bid}}{F_{c,t}^{ask}}\right)
+\log\!\left(\frac{F_{r,t}^{bid}}{F_{r,t+h}^{ask}}\right)
\right].
$$

A missing exact endpoint makes $C$ or $M$ unavailable; it is never replaced by the nearest quote or zero.

### Legs and hedge normalization

The intended position is **long cheap dated future / short rich dated future**, both on Deribit. Once point-in-time units are verified, choose the smallest feasible quantity lattice satisfying

$$
|q_c\Delta_c+q_r\Delta_r|\le \epsilon_\Delta,
$$

subject to each instrument's amount step, minimum amount, contract type, current delta definition, displayed depth, margin, and hard account limits. `contract_size` alone is not assumed to convert native amount to BTC. Report native quantities, normalized BTC delta, quote notional, and residual delta separately.

Preferred execution order:

1. If an **observed, active Deribit futures combo book** exactly represents the two legs, evaluate and prefer its simultaneous depth-VWAP after actual combo fees. Combo availability or liquidity is never assumed from current API support.
2. Otherwise compare all-taker separate legs with maker-first in both directions under identical signals and exits.
3. All-taker crosses the thinner/scarcer leg first and takes the hedge from the first observable Deribit book after measured latency; partial depth exposes unmatched inventory.
4. Maker-first follows the state machine below. There is no spot or Binance leg in this selected calendar strategy.

## Maker-first paired execution contract

Evaluate both candidate directions:

- **maker-long-cheap:** rest a post-only buy on the cheap future; after each actual partial fill, immediately sell the delta-matched rich future with a Deribit IOC marketable limit; or
- **maker-short-rich:** rest a post-only sell on the rich future; after each actual partial fill, immediately buy the delta-matched cheap future with a Deribit IOC marketable limit.

For direction $k$, compute before submission

$$
E_{k,t}^{worst}=d_t^{open}
-C_{k,t}^{entry}
-C_t^{exit,worst}
-f_{maker,t}-f_{hedge,t}-f_{exit,t}
-B_t^{latency}-B_t^{unmatched}-B_t^{margin}.
$$

Every term is in comparable normalized bps using the point-in-time specifications. Entry cost uses the proposed passive price and a worst-credible hedge depth-VWAP after measured latency. Exit uses future crossed depth-VWAP, not midpoint. Buffers are fitted only on earlier actual canary observations and frozen OOS. No order is eligible when any cost term is unavailable. Choose the direction with the larger positive frozen worst-case edge; if neither is positive, do nothing.

The event state machine is deterministic:

1. **DECIDE:** persist source event IDs, metadata versions, full feature vector, candidate quantities, both directional edges, risk state, and reason.
2. **SUBMIT:** send one `post_only` order with `reject_post_only=true`; persist client ID, request bytes, local monotonic/send time, exchange timestamp, and network/session ID.
3. **ACK / REJECT:** bind Deribit order ID and acknowledged price/amount. A rejection is not silently repriced. If an explicit new decision permits retry, create a new intent and preserve the old one.
4. **PARTIAL_FILL:** for each fill $\Delta q_m$, persist trade ID, liquidity role, fee/currency, exchange/receive time, and pre-fill book. Compute the hedge amount from that fill only; do not hedge unfilled remainder.
5. **HEDGE_SUBMIT:** immediately send a price-protected IOC on the paired Deribit leg. Persist request/ack/fill and each consumed depth level. A partial or rejected hedge creates explicit unmatched delta.
6. **CANCEL:** cancel the remaining maker amount when the signal expires, the book/spec/state becomes invalid, a risk limit binds, or hedge completion fails. Persist request, acknowledgement, and any fill racing the cancel.
7. **UNMATCHED:** cancel all open entry orders, then flatten unmatched delta on Deribit at a price-protected executable order. Record slippage and fee; never discard this loss from strategy accounting.
8. **EXIT / DELIVERY:** close both legs at depth-VWAP under the frozen rule, or process the front contract's verified delivery cash flow and close the remaining back leg. Maintain separate realized, unrealized, fee, margin, and delivery ledgers.

A post-only order that does not fill contributes exposure time and a no-fill outcome, not a hypothetical maker rebate. A touch is not a fill. Fees follow actual realized liquidity role.

## Explicit rejection and removal decisions

1. **No promotion of crossed calendar RV:** exact crossed pair markouts are strongly negative despite signal convergence.
2. **No profitability reading of maker-first:** all current first-leg fills and hedges are modeled sensitivities and predate the metadata snapshot.
3. **No cash-carry promotion:** the earlier all-taker model has zero entries and the newer 96 entry outcomes are unverified sensitivities with no defensible closes or settlement PnL.
4. **No perpetual carry:** stored funding cannot be accrued as cash; a current official funding definition cannot be retroactively imposed on historical values.
5. **No passive spot-MM candidate:** retain symmetric spot quoting only as an adverse-selection/execution control.
6. **Remove Binance augmentation:** it fails the declared cross-horizon consistency rule. Binance Vision remains delayed data-only provenance for the archived ablation and is absent from the selected feature vector.
7. **No cross-quote or inverse substitution:** USD-inverse, USDT, or USDE legs require their own verified currency, collateral, multiplier, and settlement accounting.
8. **No midpoint or unavailable-as-zero accounting:** no strategy may be made to trade by relaxing executable prices, costs, missing endpoints, units, funding, or delivery data.
9. **No paper-return transfer:** external papers motivate hypotheses and simulator structure only; their coefficients, fills, returns, and parameters do not transfer to Deribit BTC.

## Capture and replay system build plan

### Immutable capture records

Implement append-only raw event storage plus deterministic normalized views. Every record carries `capture_run_id`, connection/session ID, instrument, channel/method, raw payload hash and bytes, exchange timestamp when supplied, wall-clock receive time, monotonic receive time, decoder version, and ingest sequence.

1. **`instrument_spec_versions`:** instrument ID/name; capture/effective/receive times; active/state; kind; `instrument_type`; base, quote, counter, and settlement currencies; `contract_size`; amount unit; amount step/minimum; price tick and tick steps; expiry/period; index; maker/taker/block/delivery/settlement/liquidation commissions; combo membership; and raw response. Never update a row in place.
2. **`book_events`:** channel, snapshot/change type, `change_id`, `prev_change_id`, exchange/receive/monotonic time, complete raw bid/ask actions and amounts. Seed with a full snapshot and apply changes only when `prev_change_id` equals the last applied `change_id`; a gap invalidates that instrument until resnapshot.
3. **`market_trades`:** trade/sequence IDs, price, raw amount/unit, aggressor direction, tick direction, block/combo/liquidation flags, exchange/receive time. Deduplicate by venue identity without discarding duplicate-arrival evidence.
4. **`instrument_lifecycle_events`:** open/locked/settlement/delivered states with exact times and metadata version.
5. **`funding_observations` and `funding_payments`:** instrument, interval, rate fields and units, accrual start/end, notional basis, sign convention, currency, actual account payment ID/amount, and source definition version. Observations and cash payments are different tables.
6. **`delivery_prices` and `delivery_cashflows`:** instrument-to-index linkage, expiry, delivery price, source event, position amount/unit, formula version, commission, currency, and actual account ledger entry.
7. **`order_intents` / `order_events` / `own_fills`:** stable intent/client/order IDs; parent pair and hedge IDs; submit/edit/cancel/reject/ack/open/fill state; side/type/TIF/post-only controls; requested and acknowledged price/amount; exchange/receive/monotonic times; fill trade ID; liquidity role; fee/currency; cancel-race flag; and before/after remaining quantity.
8. **`account_snapshots`:** balances by currency, positions by instrument, open orders, initial/maintenance margin, available funds, portfolio offsets, liquidation levels, realized/unrealized PnL, fees, funding, and timestamped rule/version provenance.
9. **`decision_records`:** decision time, data cutoff $t-L$, exact input event IDs and ages, curve membership, leave-one-out fit, residuals/z-scores, thresholds, both executable directions, quantity lattice, expected/worst cost components, selected action or no-action reason, model/config hash, and risk limits.
10. **`latency_records`:** monotonic submit→ack, fill-receive→hedge-send, hedge-send→ack/fill, cancel-send→ack, clock offset/uncertainty, disconnects, retries, rate-limit responses, and gateway health.
11. **`combo_records`:** combo definition/version, leg ratios, lifecycle state, book events, trades, and fees. Absence is stored as absence, not synthesized liquidity.

Store raw native amount and price first. Conversion functions take `(instrument_spec_version, raw_amount, raw_price)` and return normalized BTC delta, quote notional, settlement exposure, and an explicit status. Any unknown input produces `unavailable`, not zero.

### Point-in-time replay

The replay engine processes the append-only journal in receive-time order, using exchange time only as an observed field. It must:

1. reconstruct each book and invalidate on sequence gaps;
2. apply metadata/lifecycle versions only after they were received;
3. schedule decisions with inputs completed by the configured latency cutoff;
4. fit curve transformations on training data only and serialize the frozen fold configuration;
5. replay combo, all-taker, maker-long-cheap, and maker-short-rich on identical signal rows;
6. model submit/ack/reject, price-time queue, partial fills, cancel races, price-protected hedge depth, and unmatched liquidation using distributions calibrated from own canary events;
7. maintain separate native, BTC-delta, quote-cash, margin, fee, funding, and delivery ledgers;
8. calculate signal convergence separately from gross executable markout, sensitivity PnL, actual-fill PnL, and deployability;
9. keep unavailable endpoints/cash terms unavailable and include no-fill/no-trade rows; and
10. emit per-decision audit rows plus fold, maturity, liquidity, latency, side, and expiry summaries with block-bootstrap uncertainty.

Required replay controls are: no trade; current crossed all-taker pair; observed combo; maker-first in each direction; and the same policy with signal disabled. The simple passive spot-MM artifact remains a separate adverse-selection control. Binance features are not loaded by the selected replay configuration.

The rank-one replay has now been executed with this precommitted structure and is blocked solely because the 2,052 available signal buckets cannot satisfy the 1,440-training, 24h+5s-purge, and 720-OOS minimum for one fold. Extend immutable Deribit capture and rerun the same frozen protocol; do not shorten, approximate, or bypass the purge to create an OOS result.

## Minimum-size Deribit-only canary through expiry — only after sufficient-capture replay passes

This is a **proposed data-acquisition experiment, not an implemented or promoted strategy**. It follows only after a longer immutable Deribit capture supports the precommitted purged rank-one replay and that offline replay passes; the current replay is blocked and does not authorize a canary.

- Select the nearest and next dated BTC futures only after capture proves they share verified linearity, quote/counter/settlement currency, amount units, and delivery index. Persist the selection reason; never parse the symbol as proof.
- Determine the minimum feasible delta-matched quantity lattice from the then-effective amount minima/steps. Maximum exposure is one active pair, one minimum-size first-leg order, and its matched hedge. No averaging, pyramiding, cross-venue hedge, or Binance input.
- Freeze one curve configuration before the canary. When it emits an eligible long-cheap/short-rich signal, choose maker-long-cheap or maker-short-rich by the worst-case edge formula. Use `reject_post_only=true`; hedge every actual partial fill immediately on Deribit with a price-protected IOC.
- Hard stop conditions are book/spec/lifecycle discontinuity, clock uncertainty above the recorded limit, capture write failure, disconnected private stream, unknown order state, reject/rate limit, breached delta/margin/loss/order limits, or an incomplete hedge. On stop: cancel entry remainder, reconcile private state, and flatten unmatched exposure on Deribit.
- Continue market, spec, lifecycle, account, order, funding, and delivery capture through the front expiry even if no signal or fill occurs. If the frozen experiment intentionally holds an actual front position to delivery, record the venue delivery price, fee, account cash flow, and remaining back-leg close. Otherwise flatten under the precommitted rule and still observe the expiry lifecycle while flat.
- Produce a causal timeline for every intent: decision inputs → submit → ack/reject → queue/book/trades → fill → hedge → cancel race → exit/delivery → ledger reconciliation. Reconcile order/fill IDs and currency balances to the Deribit account; unexplained differences make PnL unavailable.

The canary's success criterion is complete, internally reconciled evidence—not positive PnL. A negative or no-fill canary is useful calibration data. One canary expiry is insufficient for promotion.

## Walk-forward promotion criteria

`NO PROMOTION` remains until **all** of the following are satisfied. These criteria apply to the combined curve-plus-execution policy, not to signal convergence alone.

1. **Evidence completeness:** 100% of OOS decisions, orders, fills, and cash flows bind to received-before-use specification, book, lifecycle, fee, and account versions; zero unresolved sequence gaps during eligible intervals; zero unknown order terminal states; all currency ledgers reconcile.
2. **Sample design:** at least six complete, non-overlapping dated-expiry OOS folds spanning multiple volatility/liquidity regimes. Each fold trains only on prior data, freezes every transform/threshold/cost buffer, and purges/embargoes at least the maximum feature, fill, cancellation, holding, and delivery horizon plus measured latency.
3. **Execution realism:** actual canary events calibrate acknowledgements, queue survival, partial fills, cancel races, hedge latency/depth, fee role, and unmatched liquidation. Evaluate no-fill, observed/calibrated, and stressed queue/latency assumptions; the worst credible calibrated scenario governs.
4. **Cost completeness:** entry, hedge, exit/delivery, maker/taker/delivery fees, funding if any interval crosses it, financing opportunity cost, margin/collateral usage, and forced unmatched liquidation are included. No current metadata is backfilled and no midpoint is executable.
5. **Per-fold result:** every OOS fold has at least 30 closed, fully sized eligible pairs or is reported as underpowered and fails promotion. Median net executable return is positive in every adequately powered fold and every major predeclared maturity/liquidity regime.
6. **Aggregate uncertainty:** the one-sided 95% block-bootstrap lower confidence bound of mean net executable return is strictly above zero in the worst credible execution/collateral scenario, with blocks no shorter than the greater of the holding period and one trading day.
7. **Incremental execution value:** maker-first must beat the identical-signal all-taker control after unmatched-tail costs; the one-sided 95% lower confidence bound of the paired difference must be above zero. An observed combo is reported separately and preferred when it dominates.
8. **Risk:** no liquidation, hard-limit breach, unbounded residual delta, missing forced-exit price, or unreconciled cash flow. Report maximum unmatched duration/delta, margin utilization, drawdown, expected shortfall, expiry concentration, fill rate/time, cancellation rate, and capacity at verified depth-VWAP.
9. **Stability:** results remain positive under frozen adverse perturbations to latency, queue ahead, cancellation allocation, fees, depth, and exit timing and do not depend on a single expiry, instrument, side, or a handful of fills.
10. **Venue boundary:** every executable leg and every PnL cash flow is Deribit. The selected model remains independent of Binance; a future reference ablation would have to add stable OOS filled-order markout under identical Deribit execution and still would not create a Binance leg.

Failure of any criterion leaves the decision at **NO PROMOTION**. External-paper results, positive residual convergence, an optimistic sensitivity, or a successful single canary cannot substitute for these observations.

## Artifact register

### Program synthesis and current decision inputs

- [`DERIBIT_BASIS_ARBITRAGE_RESEARCH.md`](DERIBIT_BASIS_ARBITRAGE_RESEARCH.md) — complete Deribit-only basis/curve research agenda, simulator contract, failure modes, and source review.
- [`out/deribit_strategy_scorecard.json`](out/deribit_strategy_scorecard.json) — six-strategy actionability ranking and explicit no-deployable-strategy result.
- [`out/deribit_instrument_specs.json`](out/deribit_instrument_specs.json) — normalized current specification snapshot; historical validity is not asserted.
- [`out/deribit_feed_funding_audit.json`](out/deribit_feed_funding_audit.json) — feed coverage, timing/lifecycle audit, and funding semantic failure.
- [`out/deribit_calendar_curve_sim.json`](out/deribit_calendar_curve_sim.json) — curve residual, exact executable endpoint, holdout, and unavailable-PnL evidence.
- [`out/deribit_walkforward_curve_replay.json`](out/deribit_walkforward_curve_replay.json) — executed rank-one 1,440-training / 720-OOS / 24h+5s-purge replay; blocked because 2,052 signal buckets cannot form a purged fold, with PnL unavailable and no promotion.
- [`out/deribit_cash_carry_sim.json`](out/deribit_cash_carry_sim.json) — size/fee/slippage entry sensitivities, fail-closed delivery and equity accounting.
- [`out/deribit_perpetual_basis_sim.json`](out/deribit_perpetual_basis_sim.json) — basis/funding predictiveness diagnostics and explicit no-cash-PnL result.
- [`out/deribit_paired_execution_sim.json`](out/deribit_paired_execution_sim.json) — 45-scenario maker-first fill/hedge counterfactual.
- [`out/binance_conditioned_basis_study.json`](out/binance_conditioned_basis_study.json) — chronological delayed-reference ablation and `remove` decision.

### Foundation, controls, and earlier evidence

- [`DERIBIT_BTC_BASIS_RESEARCH.md`](DERIBIT_BTC_BASIS_RESEARCH.md) — earlier all-taker cash-carry specification and zero-entry result.
- [`deribit_btc_basis_research.ipynb`](deribit_btc_basis_research.ipynb) — integrated executable research presentation; it does not promote a strategy.
- [`out/deribit_btc_basis_study.json`](out/deribit_btc_basis_study.json) — earlier all-taker basis diagnostics and zero trades.
- [`out/deribit_lifecycle_capacity_study.json`](out/deribit_lifecycle_capacity_study.json) — lifecycle, raw displayed-depth, and zero-deployable-pair audit.
- [`out/deribit_mm_replay.json`](out/deribit_mm_replay.json) — passive spot queue/fill sensitivity and executable markouts.
- [`out/binance_reference_feature_study.json`](out/binance_reference_feature_study.json) — earlier delayed-reference holdout skew test.
- [`out/binance_btcusdc_feature_summary.json`](out/binance_btcusdc_feature_summary.json) — delayed Binance Vision archive feature coverage; never executable evidence.

## Official and primary sources

### Deribit and Binance documentation

- Deribit [`public/get_instruments`](https://docs.deribit.com/api-reference/market-data/public-get_instruments) — current instrument type, currencies, contract size, amount/tick/minimum rules, expiry, and commissions. Current API output must be captured and versioned; it is not historical proof.
- Deribit [book snapshot/change subscription](https://docs.deribit.com/subscriptions/orderbook/bookinstrument_nameinterval.md) — initial snapshot, incremental changes, and `prev_change_id` continuity.
- Deribit [`public/get_last_trades_by_instrument`](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument) — trade identifiers, amount, price, and direction.
- Deribit [`private/buy`](https://docs.deribit.com/api-reference/trading/private-buy) — post-only/reject-post-only, IOC/FOK, and order controls; the corresponding sell/private-order streams must also be captured.
- Deribit [`private/create_combo`](https://docs.deribit.com/api-reference/combo-books/private-create_combo) — combo definitions; API capability is not historical combo liquidity.
- Deribit [`public/get_funding_rate_history`](https://docs.deribit.com/api-reference/market-data/public-get_funding_rate_history) and [Funding Specifications](https://support.deribit.com/hc/en-us/articles/31424939178397-Funding-Specifications) — current rate fields and conventions, to be versioned rather than retroactively assumed.
- Deribit [`public/get_delivery_prices`](https://docs.deribit.com/api-reference/market-data/public-get_delivery_prices), [fees](https://support.deribit.com/hc/en-us/articles/25944746248989-Fees), [linear futures](https://support.deribit.com/hc/en-us/articles/25954404865949-Linear-Futures), and [settlement](https://support.deribit.com/hc/en-us/articles/29734325712413-Settlement).
- Deribit [`private/simulate_portfolio`](https://docs.deribit.com/api-reference/account-management/private-simulate_portfolio) — current margin simulation; it is not a substitute for historical account snapshots and rules.
- Binance [Public Data / Vision README](https://github.com/binance/binance-public-data/blob/master/README.md) — archive schema, availability, and timestamp units only. It provides no executable Binance BBO or leg in this program.

### Primary research used only to motivate tests

- Schmeling, Schrimpf & Todorov, [*Crypto carry*](https://www.bis.org/publ/work1087.htm), BIS Working Paper 1087 — carry and limits-to-arbitrage motivation; no Deribit return transfer.
- Cont, Kukanov & Stoikov, [*The Price Impact of Order Book Events*](https://arxiv.org/abs/1011.6402) — OFI/depth relationship in equities; feature motivation only.
- Huang, Lehalle & Rosenbaum, [*Simulating and analyzing order book data: The queue-reactive model*](https://arxiv.org/abs/1312.0563) — queue-state simulation/TCA motivation; no Deribit fill-rate transfer.
- Kolm, Turiel & Westray, [*Deep order flow imbalance*](https://doi.org/10.1111/mafi.12413) — stationary multi-level order-flow forecasting; no coefficient transfer.
- Guéant, [*Optimal market making*](https://arxiv.org/abs/1605.01862) and Fodra & Labadie, [*High-frequency market-making with inventory constraints and directional bets*](https://arxiv.org/abs/1206.4810) — inventory/covariance and reservation-price structure; no performance transfer.
- Gornall, Rinaldi & Xiao, [*Perpetual Futures and Basis Risk: Evidence from Cryptocurrency*](https://www.aeaweb.org/conference/2026/program/paper/ByyFEfr4) — perpetual-design context; no funding or performance transfer.

## Final decision statement

Calendar-curve relative value plus maker-first paired execution is the **research priority because it is the most informative next falsification path**, not because the current program found profit. The executed rank-one replay is blocked by insufficient capture length: 2,052 signal buckets cannot form its 1,440-training, 24h+5s-purged, 720-OOS fold, so PnL remains unavailable. The immediate next step is extending immutable Deribit capture and rerunning that frozen replay; only a pass can gate a minimum-size canary. Current evidence otherwise shows convergence in a diagnostic residual, negative crossed executable markouts, counterfactual fills, incomplete historical contract economics, and no deployable strategy. The Binance ablation is removed, every execution reference is Deribit-only, and there is **no promotion**.

## Final research closure

**Program decision: NO PROMOTION.** Each audited research line is **not deployable**. This closure does not convert unavailable PnL into zero; actual PnL remains unavailable for every line below.

| Research line | Binary status | Blocking audit result |
|---|---|---|
| Dated `BTC_USDC` cash carry | **NOT DEPLOYABLE** | The eight active dated contracts in the current snapshot do not establish historical economics. Decision-time multiplier, fees, minimum/quantity tick, lifecycle-active interval, and delivery-cashflow linkage are absent; 228 aligned-depth observations and 96 sensitivity fills yield zero defensible realized trades. |
| Calendar curve / maker-first | **NOT DEPLOYABLE** | The purged walk-forward replay has 2,052 signal buckets, fewer than the 3,601 needed for one fold, so it has zero valid OOS folds and endpoints. Its 193 modeled maker fills and 53 modeled complete hedges have no own-order events. |
| Passive profile-MM | **NOT DEPLOYABLE** | The frozen OOS sensitivity has 27 modeled fills, 8 executable markouts, and 19 unavailable endpoints; mean executable markout is -1.2487 bps. It has no own-order or reconciled account evidence, so PnL is unavailable. |
| Perpetual funding basis | **NOT DEPLOYABLE** | Its 5,945 funding observations are not cash-interpretable: rate/accrual/payment semantics and cash linkage are missing. It therefore supplies no funding-carry PnL. |

The narrow re-open condition is **extended immutable capture plus point-in-time historical specifications and own-order/reconciled account evidence, followed by frozen OOS evaluation**. Until that sequence is complete, no line may be deployed, presented as live-equivalent, allocated capital, or described with realized PnL.
