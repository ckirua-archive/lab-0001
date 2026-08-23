# Deribit BTC basis, curve, and relative-value research agenda

**Research date:** 2026-08-10  
**Execution boundary:** every order, fill, hedge, unwind, settlement, and collateral balance in this document is on **Deribit only**. Binance Vision may appear only as delayed, non-executable reference data. Nothing below uses a Binance bid/ask, order, fill, fee, latency, margin account, hedge, or PnL.

## Summary

The best use of the current `deribit_btc` history is **price-signal research**, not deployable arbitrage PnL. Ranked by present feasibility, the leading tests are (1) same-quote dated-futures curve residuals, (2) same-quote spot/dated-future executable basis, and (3) Deribit-only order-flow/inventory quote gating. Calendar signals have 10 same-quote curve overlap quote-days; spot/dated-future signals have 41 overlapping instrument-days; books, trades, contexts, indexes, and lifecycle events support point-in-time features. They do **not** establish contract-normalized sizes, delivery cash flows, account margin, or queue position.

Perpetual funding cash PnL, delivery PnL, contract-normalized capacity, and order-level queue replay are blocked by missing semantics or events. Current metadata is not historical metadata. The correct next result is therefore a chronological, cost-stressed **signal and quote replay**, explicitly separated from a capital return claim.

External papers motivate hypotheses and falsification designs only. Their assets, venues, samples, latency, matching rules, and costs differ; **no reported paper return, Sharpe ratio, fill probability, coefficient, or parameter is assumed to transfer to Deribit BTC**.

## Method

1. Reviewed the local ClickHouse audit and current study artifacts, treating their recorded observations as historical facts and current API pages as current specifications only.
2. Reviewed useful `ckirua/auto-paper` extractions for [queue-reactive simulation](https://github.com/ckirua/auto-paper/blob/main/papers/MM%20Papers/HFT/Simulation/Queue_Reactive_LOB.ipynb), [inventory-constrained market making](https://github.com/ckirua/auto-paper/blob/main/papers/MM%20Papers/Market%20Making%20Papers/ML%20MM%20%26%20ALPHA%20MM/High_Frequency_Market_Making_with_Inventory_Constraints.ipynb), and [multi-horizon order flow](https://github.com/ckirua/auto-paper/blob/main/papers/MM%20Papers/HFT/NN%26ML/Deep_Order_Flow_Imbalance_Multi_Horizon.ipynb). Those notebooks clearly label their Binance trade/depth proxies and smoke experiments; this document traces the important modeling ideas to the primary papers below.
3. Converted each idea into a simulator contract: hypothesis, stored fields, point-in-time feature, Deribit legs, fill/cost model, falsification rule, and failure modes.
4. Ranked by what can be tested without guessing units. `[INFERENCE]` labels a proposed design choice or conclusion not directly stated by a cited source or observed artifact.

## Coverage and schema reality

Observed by `basis/out/deribit_feed_funding_audit.json` while ingestion was live:

| Stored source | Rows | Useful fields / role |
|---|---:|---|
| `book_snapshots` | 4,732,066 | `instrument_key`, receive/exchange time, sequence, JSON bid/ask ladders; executable Deribit prices and raw displayed sizes |
| `trades` | 143,467 | `instrument_key`, receive time, `trade_id`, price, size, side; taker-direction flow and conservative fill evidence |
| `asset_contexts` | 4,090,092 | mark, oracle and numeric `funding`; point-in-time context, but stored funding semantics are incomplete |
| `perpetuals` | 54,090 | numeric interest/index context; not an independently specified cash-accrual ledger |
| `price_indexes` | 949,179 | index observations |
| `instrument_states` | 1,588 | lifecycle transitions |
| `estimated_expiration_prices` | 80,305 | index-keyed estimates; not joinable to an instrument delivery cash flow from the stored schema |
| `feed_events` | 14,755,222 | source-event timing/integrity audit |
| latest `instruments` metadata | 32 BTC spot/future instruments in the lifecycle audit | name/kind/quote, decimal precision, tradeable/delisted; **not** timestamp-complete historical contract economics |

Observed overlap: 136 instrument-days, 41 same-quote spot/dated-future overlap instrument-days, and 10 same-quote curve overlap quote-days. The lifecycle audit found 30 bucketed-quote instruments and reports zero deployable dated USDC pairs after contract-unit/lifecycle gates. The stored numeric funding series covers two perpetuals, but the audit classifies it `not_interpretable_as_rate_or_cash_accrual`: interval, scaling, accrual convention, notional basis, settlement currency, and actual payment events are absent.

The current Deribit `get_instruments` schema distinguishes `instrument_type`, `contract_size`, settlement/counter/base currencies, tick steps, commissions, and amount units: perpetual and inverse-future `amount` is USD, while linear-future `amount` is base coin ([official API](https://docs.deribit.com/api-reference/market-data/public-get_instruments)). These fields must be persisted point-in-time; symbol spelling is never a unit rule. A documentation conflict must also be resolved empirically: the [book stream page](https://docs.deribit.com/subscriptions/orderbook/bookinstrument_nameinterval.md) says futures/perpetual book amount is USD, whereas order/instrument schemas distinguish linear base-coin amount from inverse/perpetual USD amount.

## Feasibility ranking

| Rank | Idea | Testable now? | Main blocker to stronger claim |
|---:|---|---|---|
| 1 | Same-quote dated-futures curve residual / calendar spread | **Yes: price signal and quote replay** | no stored point-in-time multipliers/amount units; historical combo books absent |
| 2 | `BTC_USDC` cash-and-carry against a dated `BTC_USDC-*` future | **Yes: price signal and top-of-book replay** | no normalized hedge capacity or delivery cash-flow linkage |
| 3 | Deribit multi-instrument order-flow market-making gate | **Yes: feature/markout replay** | snapshots/trades do not identify own queue or acknowledgements |
| 4 | Queue-survival and adverse-selection quote gate | **Yes: sensitivity bounds** | no event-level contiguous deltas/own queue position |
| 5 | Maker-first paired entry with immediate Deribit hedge | **Partial: conservative counterfactual** | first-leg fill and hedge latency are not calibrated |
| 6 | Inventory/collateral-aware curve allocation | **Partial: inventory stress only** | historical account equity/margin/collateral and normalized units absent |
| 7 | Delayed Binance price-discovery ablation for Deribit quotes | **Yes: feature ablation; weak current evidence** | delayed trades are not contemporaneous BBO; present holdout rule failed |
| 8 | Perpetual funding basis (`BTC_USDC` spot vs Deribit perpetual) | **Blocked for cash PnL** | stored funding values lack rate/payment semantics |

## 1. Dated-futures curve residual / calendar relative value — rank 1

**Hypothesis.** Within a single verified quote/settlement family, a maturity's executable log-price can temporarily deviate from a smooth, point-in-time BTC futures curve more than complete entry/exit costs; the residual subsequently mean-reverts. `[INFERENCE]` Use a robust cross-sectional curve rather than treating any positive slope as mispricing.

**Required fields.** `book_snapshots` receive/exchange timestamps, sequence, all levels and raw sizes; `instrument_states`; point-in-time instrument name, `instrument_type`, contract size, amount unit, tick/lot/minimum, quote/counter/settlement currency, expiry, fees; optionally Deribit combo definitions/books/trades. Current data suffices only for price residuals within the stored same-quote family.

**Point-in-time feature.** At decision time $t$, take only fresh books received by $t-L$. For maturities $T_i$, compute executable mids or side-specific prices and fit a robust curve to $y_i=\log(F_i/S_t)/(T_i-t)$ or directly to log futures prices. Signal a calendar residual $z_{i,j,t}$ or a curvature butterfly only when every constituent is active and fresh. Fit/standardize using the trailing training window; never use end-of-day maturities or later instrument states. `[INFERENCE]` A leave-one-maturity-out residual prevents the target contract from mechanically fitting itself.

**Executable Deribit legs.** Preferred: one Deribit futures **combo** representing long cheap expiry / short rich expiry, because Deribit documents combo books as simultaneous multi-instrument futures/options strategies ([`private/create_combo`](https://docs.deribit.com/api-reference/combo-books/private-create_combo)). If no historical combo book exists, simulate separate Deribit future legs, taker-first for the thinner leg or maker-first only under idea 5. No spot or Binance leg is required.

**Fill/cost model.** Combo: cross the observed combo ask/bid, apply timestamped combo/leg fees and depth-VWAP. Separate legs: lock the first aggressive leg at its depth-VWAP, then reprice the second at the first observable book after hedge latency; include partial fill, unmatched-leg liquidation, tick rounding, taker fees, and margin stress. Until units are verified, report residual bps and raw displayed-size diagnostics, not BTC capacity or dollars.

**Falsification test.** Chronological walk-forward with training-frozen curve and thresholds. Purge maximum holding period around folds. Reject if net executable residual convergence is non-positive in any major maturity/liquidity regime under the worst credible legging scenario, if a no-trade/nearest-calendar baseline performs as well, or if residuals persist to expiry instead of mean-reverting.

**Why it may fail.** The curve can encode real financing, collateral, convenience yield, maturity-specific demand, or settlement risk rather than error. Sparse maturities make curve shape unstable. Independent legs create jump/legging risk; historical combo liquidity is missing. BIS evidence attributes crypto carry variation partly to segmentation and scarce arbitrage capital, so a large residual is not automatically free arbitrage ([Schmeling, Schrimpf & Todorov, *Crypto carry*](https://www.bis.org/publ/work1087.htm)).

## 2. Same-quote dated cash-and-carry — rank 2

**Hypothesis.** A rich active `BTC_USDC-*` dated future can occasionally be sold against a simultaneous Deribit `BTC_USDC` spot purchase at a locked executable basis that exceeds four-leg fees/slippage, collateral opportunity cost, and delivery/unwind uncertainty.

**Required fields.** Both complete books and timestamps; trades; active-state interval; point-in-time future `instrument_type`, multiplier, amount unit, settlement/index, expiry, delivery rule/price, maker/taker/delivery fees; spot/future lot and tick rules; BTC and USDC ledgers; account margin/collateral. Present schema supports price-basis observations, not normalized hedge size or settlement PnL.

**Point-in-time feature.** Side-specific entry basis $B_t=F^{bid}_t/S^{ask}_t-1$, days to expiry from contemporaneous metadata, and annualized $B_t\,365/d_t$. Require both quotes received before $t-L$, bound source/receive skew, active state at $t$, and $t<T$. Rank on **locked net carry**, not mark/mid. BIS defines crypto carry as long spot/short future and documents capital/margin frictions as economically relevant; it does not establish profitability on Deribit or this sample ([primary paper](https://www.bis.org/publ/work1087.htm)).

**Executable Deribit legs.** Buy `BTC_USDC` spot on Deribit and sell the exactly normalized dated `BTC_USDC-*` future on Deribit. Exit by selling spot/buying future on Deribit, or settle only when the historical delivery linkage and cash-flow equation are verified. Never substitute inverse `BTC-*` based on its symbol.

**Fill/cost model.** Baseline all-taker simultaneous decision with sequential observed execution: thinner leg first, second leg after measured/sensitivity latency, both at depth-VWAP. Charge timestamped maker/taker and delivery fees, unmatched-leg stop, tick/lot rounding, spot opportunity cost, margin usage, liquidation buffer, and executable early unwind. Maker/taker variants follow idea 5. No midpoint fills.

**Falsification test.** Reproduce opportunities over complete expiry cycles with walk-forward entry thresholds. Reject if locked net carry is not positive after worst credible costs, if it depends on stale/post-delivery books, if settlement/unwind erases entry carry, or if a confidence interval over expiry-block net returns includes zero. The existing four-day all-taker diagnostic had zero entries at its conservative hurdle; it is a negative local result, not proof that the family can never work.

**Why it may fail.** Carry can remain wide while margin/liquidation risk binds; spot and futures cash flows differ; basis may widen before convergence; capital is tied up; expiry data may be wrong. Current stored units and delivery linkage are insufficient, so any present dollar-PnL result would be fabricated.

## 3. Multi-instrument Deribit order-flow/inventory market making — rank 3

**Hypothesis.** Completed Deribit order-flow and book states across `BTC_USDC` spot, the USDC perpetual, and liquid dated USDC futures improve the post-fill executable markout of Deribit-only quotes versus symmetric touch quoting, after inventory penalties and complete costs.

**Required fields.** Fresh books with best prices/sizes and preferably contiguous deltas; Deribit trades with taker direction; instrument states/specs/fees; feature ages; own order/fill/cancel/ack events for calibration; BTC, USDC, future-delta and collateral inventory. Current books/trades support features and markouts, not calibrated fills.

**Point-in-time feature.** Per instrument: spread, microprice, top-$k$ imbalance, Cont-style OFI, signed trade flow, return, volatility, depth and update gap over completed trailing windows. Cross-instrument: maturity-normalized residuals and lagged flow innovations, all as-of $t-L$. Cont, Kukanov & Stoikov find short-horizon price changes related to best-quote OFI with impact varying inversely with depth in their equity sample ([primary paper](https://arxiv.org/abs/1011.6402)); Kolm, Turiel & Westray study stationary multi-level order flow at multiple horizons ([publisher DOI](https://doi.org/10.1111/mafi.12413)). `[INFERENCE]` These motivate a Deribit feature horse race, not transferred coefficients.

**Executable Deribit legs.** Post-only bid/ask orders only on verified Deribit BTC instruments; hedge accumulated delta using the verified, freshest, cheapest Deribit spot/future leg. For an initial safe experiment, quote only `BTC_USDC` and use inventory-reducing Deribit orders rather than a synthetic hedge. Deribit order docs expose post-only, reject-post-only, IOC/FOK and validity controls ([`private/buy`](https://docs.deribit.com/api-reference/trading/private-buy)).

**Fill/cost model.** Quote acknowledgement/cancel latency; price-time queue bounds from idea 4; partial fills; cancel races; post-only repricing/rejection; taker hedge at later Deribit depth-VWAP; timestamped fees; executable opposite-BBO markouts at 1/5/10/30/60 seconds; inventory/collateral charges. Compare no-fill, trade-through upper bound, and conservative queue sensitivities.

**Falsification test.** Walk-forward train/freeze/test by time. Candidate must beat the same risk-gated symmetric Deribit-only baseline in worst credible fills, with positive post-fee executable markout and stable inventory tails. Ablate each flow source; reject a feature if it adds no OOS value or only predicts midpoint returns without improving filled-order markouts.

**Why it may fail.** Predictive flow can coincide with toxic fills; correlated BTC instruments duplicate rather than add information; snapshots alias events; maker rebates may not apply; hedge spread dominates. Guéant's multi-asset model shows why covariance and inventories enter joint quoting, but its closed-form approximations and credit-index application are not Deribit performance evidence ([primary paper](https://arxiv.org/abs/1605.01862)). Fodra–Labadie's directional/inventory quotes likewise motivate a reservation-price test only ([primary paper](https://arxiv.org/abs/1206.4810)).

## 4. Queue-survival and adverse-selection gate — rank 4

**Hypothesis.** Conditioning quote placement/cancellation on queue state, recent depletion, opposite-side pressure and price-move hazard filters toxic fills sufficiently to improve conservative executable markout.

**Required fields.** Full initial book, contiguous `change_id`/`prev_change_id` deltas, exchange and receive time, trade sequence/side/size, own order acknowledgement and queue position or order-by-order data. Current snapshots plus trades provide only displayed-depth proxies and fill bounds.

**Point-in-time feature.** Queue ahead at submitted price; signed insert/cancel/trade intensities by queue-size regime; probability of fill before adverse mid move; quote age; cancel latency; opposite-queue depletion. The official stream's first event is a full book and later events are incremental; continuity is validated with `prev_change_id == prior change_id` ([book channel](https://docs.deribit.com/subscriptions/orderbook/bookinstrument_nameinterval.md)). Huang, Lehalle & Rosenbaum model state-dependent order-flow intensities inside constant-reference-price periods and position the queue-reactive framework as a simulator/TCA tool ([primary paper](https://arxiv.org/abs/1312.0563)).

**Executable Deribit legs.** A post-only Deribit quote on one verified BTC instrument; after fill, inventory is unwound or hedged exclusively on Deribit. No external leg.

**Fill/cost model.** Do not equate touch with fill. Report: (a) no fill unless trade-through; (b) FIFO with 100% displayed queue ahead; (c) calibrated cancellation allocation if own-order data becomes available; and (d) optimistic upper bound. Model partials, hidden/iceberg uncertainty, cancel acknowledgement, and adverse book changes during the race. Apply actual fee by realized liquidity role.

**Falsification test.** The gate must improve OOS markout conditional on comparable eligible states without merely removing almost all fills. Reject if results reverse across plausible cancellation allocations, if confidence intervals overlap the symmetric gate, or if benefit disappears when timestamps are delayed by measured latency.

**Why it may fail.** Snapshot data cannot identify queue priority or cancellations. Queue-reactive results from large-tick equities need not fit small-tick BTC. Cancel-on-toxic-flow can be too late, while frequent repricing forfeits queue priority. The current local passive replay already has negative mean executable markout at all reported horizons for both 0 and 0.5 displayed-queue-ahead sensitivities.

## 5. Maker-first paired execution — rank 5

**Hypothesis.** For basis/calendar entries, resting the scarce or rich leg post-only and crossing the paired Deribit hedge immediately after each partial fill reduces expected spread/fee cost more than it adds first-leg adverse selection and hedge slippage.

**Required fields.** Both legs' books/trades/timestamps; point-in-time specs and fees; own order acknowledgements/fills/cancels; measured gateway latency; inventory and margin; partial-fill identifiers. Current data permits only sensitivity counterfactuals.

**Point-in-time feature.** Before placement, compute locked net edge under a maker fill at price $p_m$ and a hedge at the worst Deribit depth-VWAP reachable after latency $L$: $E_t=\text{gross spread}-\text{maker fee}-\text{hedge taker fee}-\text{latency buffer}$. Quote only if worst credible $E_t>0$ and the inventory state permits the unmatched leg. `[INFERENCE]`

**Executable Deribit legs.** Post-only first leg on Deribit; upon **each actual partial fill**, IOC/FOK or marketable-limit hedge on the matched Deribit spot/future/calendar leg. Cancel remainder when the edge expires; liquidate unmatched inventory on Deribit. For pure futures calendars, prefer an observed Deribit combo book because it avoids separate-leg execution; combo availability/liquidity must be observed, not assumed.

**Fill/cost model.** Event state machine: submit → acknowledge/reject/reprice → partial fill → hedge request → hedge fill/partial/reject → cancel race. Include queue bounds, post-only price modification unless `reject_post_only=true`, hedge depth/latency, unmatched liquidation, and fees by realized role. Compare all-taker, maker-first each direction, and combo execution under identical signals.

**Falsification test.** Reject if maker-first worst-credible net edge is no better than all-taker, if unmatched-leg tail loss consumes spread savings, if advantage exists only under optimistic queue cancellation, or if fill-conditioned hedge slippage exceeds the pre-fill estimate.

**Why it may fail.** Maker fills are selected when fair value moves through the quote; the hedge becomes expensive exactly when needed. A passive order may not fill, may partially fill, or may lose priority after edits. Separate legs are non-atomic. Current history lacks own-order timing, so this cannot yet support deployment.

## 6. Inventory/collateral-aware curve allocation — rank 6

**Hypothesis.** A hard collateral shadow price and joint BTC/USDC/delta inventory penalty improve the survival and tail behavior of otherwise identical curve/basis/MM signals; apparent high carry should be rejected when incremental margin and liquidation-buffer consumption are large.

**Required fields.** Normalized contract amounts, settlement currencies, spot balances, positions, equity, initial/maintenance margin, available funds, mark/index paths, realized fees/funding/delivery, liquidation rules, open orders and stress scenarios. These account histories are absent from `deribit_btc`.

**Point-in-time feature.** Incremental margin and stressed available funds for candidate positions, plus inventory covariance and concentration by expiry/currency. Reservation price includes $-\Gamma_t q_t$ and candidate score subtracts a collateral shadow cost. Deribit's current `private/simulate_portfolio` returns simulated initial/maintenance margin, available funds and cross-collateral aggregates ([official API](https://docs.deribit.com/api-reference/account-management/private-simulate_portfolio)); it is a live/current calculator, not historical proof.

**Executable Deribit legs.** Only the Deribit legs from ideas 1–5. Size down, quote only the inventory-reducing side, or do not trade when limits bind. No Binance collateral or hedge.

**Fill/cost model.** Maintain separate BTC, USDC, inverse-future and linear-future ledgers; mark with applicable Deribit mark/index for margin but value exits at executable Deribit BBO/depth. Stress basis widening, BTC jumps, funding caps, correlation breaks, and partial hedge. Never net currencies without a documented conversion rule.

**Falsification test.** Compare identical signals with/without the constraint in chronological replay. Require lower liquidation/limit breaches and improved downside after charging forgone edge; reject if the rule is merely an ex-post loss filter, if simulated margin cannot be reconstructed point-in-time, or if results hinge on a single arbitrary penalty.

**Why it may fail.** Portfolio margin is nonlinear and account-specific; current API rules differ from historical rules; collateral haircuts and cross-currency conversion move in stress. Conservative limits can eliminate capacity. The local schema cannot currently calculate this as cash PnL.

## 7. Delayed Binance price-discovery ablation — rank 7

**Hypothesis.** A completed, aged Binance Vision `BTCUSDC` trade VWAP/signed-flow innovation may predict the next Deribit mid/markout enough to gate or skew a **Deribit-only** quote; missing/stale reference must be neutral.

**Required fields.** Binance Vision spot trades (`trade id`, price, quantity, quote quantity, microsecond time, `isBuyerMaker`) plus download/publication time; Deribit books/trades and receive time; clock offset; feature age. Binance's official archive says daily files arrive the next day and spot timestamps from 2025 are microseconds ([official data README](https://github.com/binance/binance-public-data/blob/master/README.md)); therefore historical files are suitable for offline research, not evidence of a live executable Binance quote.

**Point-in-time feature.** Completed trailing 5-second Binance trade VWAP and aggressive-flow imbalance, observed no later than $t-L$, joined backward to Deribit with a strict age cap; cross-venue edge is reference VWAP minus Deribit mid. The feature may only gate/skew Deribit orders. `[INFERENCE]` Treat reference age and missingness as features and require incremental value over Deribit-only flow.

**Executable Deribit legs.** The Deribit quote and any hedge/unwind are exactly those in ideas 2–5. **There is no Binance leg under any state.**

**Fill/cost model.** Same Deribit fill/cost model as the matched baseline. Binance contributes no price, spread, fee, fill or PnL. Include data-publication/ingest delay appropriate to the intended research mode; a next-day archive cannot justify a same-day live decision.

**Falsification test.** Train on chronological data, freeze edge buckets, then compare Deribit-only versus Deribit-plus-reference under identical fills. Reject unless extreme buckets have adequate count, directional/markout improvement is OOS, survives latency/age perturbation, and adds value beyond Deribit flow. The current holdout fails its declared evidence rule: Q5 directional hit rate was 23.35% despite a +0.0104 bp Q5-minus-Q1 one-second return spread; `supports_quote_skew=false`.

**Why it may fail.** A delayed trade VWAP is not a BBO; lead/lag can reverse by regime; shared index constituents create common response rather than causal leadership; clock/aggregation leakage is easy. Cross-market price-discovery findings are venue/sample specific and do not prove this archived feature is tradable. The relevant research claim is only worth re-testing as an ablation.

## 8. Perpetual funding basis — rank 8 (blocked)

**Hypothesis.** When the Deribit `BTC_USDC-PERPETUAL` is rich to Deribit `BTC_USDC` spot and expected realized funding paid to shorts exceeds entry/exit costs and adverse basis movement, long spot/short perpetual may earn positive net carry; reverse when signs and inventory permit.

**Required fields.** Spot/perpetual books and trades; exact contract amount/notional and settlement currency; continuous realized funding rate path, accrual convention and actual payment ledger; mark/index; fees; margin/collateral; positions and liquidation. The present numeric `asset_contexts.funding` and `perpetuals.interest` lack enough semantics for cash PnL.

**Point-in-time feature.** Executable perp premium $P^{bid}_t/S^{ask}_t-1$, trailing realized funding and a training-only funding forecast, each with age. Deribit currently states funding is expressed as an 8-hour rate but calculated continuously; positive funding is paid by longs to shorts, with a $\pm0.025\%$ damper and instrument-dependent caps ([official Funding Specifications](https://support.deribit.com/hc/en-us/articles/31424939178397-Funding-Specifications)). Historical hourly observations are available from `public/get_funding_rate_history` with `interest_1h` and `interest_8h` ([official API](https://docs.deribit.com/api-reference/market-data/public-get_funding_rate_history)). These current definitions must not be retroactively imposed without version evidence.

**Executable Deribit legs.** Buy Deribit `BTC_USDC` spot / sell verified linear Deribit `BTC_USDC-PERPETUAL`, or reverse, sized from persisted contract specs. Both entry and exit remain on Deribit.

**Fill/cost model.** All-taker depth-VWAP baseline, then maker-first sensitivity; continuously accrue verified realized funding over exact holding intervals; charge fees, hedge latency, margin and executable unwind. Stress funding sign reversal and cap. Mark price is only for funding/margin; exit at executable book.

**Falsification test.** Once semantics are captured, walk-forward forecast funding and compare against zero/last-rate baselines. Reject if net carry is non-positive under actual realized funding and worst credible execution, if forecast has no OOS skill, or if drawdown/collateral tails dominate. Until then, the only valid output is a feature study labeled **not cash PnL**.

**Why it may fail.** Funding is endogenous to the same premium being traded and can reverse; no terminal convergence date exists; continuous funding and mark-to-market losses create collateral stress. A recent working paper argues frequent funding can reduce basis risk under constrained arbitrage, but its multi-venue estimates do not transfer to Deribit ([Gornall, Rinaldi & Xiao, primary working paper](https://www.aeaweb.org/conference/2026/program/paper/ByyFEfr4)).

## Common simulator contract

1. **Decision clock:** use only events received by $t-L$; record exchange time, receive time, feature completion and age separately. Never select the last event in a bucket and pretend it was available at bucket start.
2. **Book integrity:** require active state, uncrossed positive book, fresh legs, and contiguous deltas where available. Gaps invalidate the book until a new snapshot.
3. **Specifications:** attach a versioned metadata record to every decision/fill. Use `instrument_type`, amount units, `contract_size`, settlement/counter/base currencies, ticks/lots/minimums, expiry and fees. No symbol-derived linear/inverse inference.
4. **Orders:** simulate submission, acknowledgement, partial fill, edit/reprice, cancel race, rejection and self-trade prevention. Touch is not fill. Every paired strategy must expose unmatched inventory through hedge completion.
5. **Accounting:** separate signal bps, normalized PnL, and cash PnL. Cash PnL is unavailable if any amount/funding/delivery/currency rule is unverified. Use Deribit executable depth-VWAP for entry and exit; include actual liquidity-role fees, funding, delivery and collateral when applicable.
6. **Validation:** contiguous walk-forward folds; parameters frozen before each test block; purge label/fill/hold horizon; report every fold, regimes, trade/fill counts, tails, capacity and block-bootstrap uncertainty. Compare no-trade and correct Deribit-only baselines.
7. **Promotion rule:** `[INFERENCE]` require a positive lower confidence bound for post-cost executable performance in the worst credible fill/collateral scenario, with no lifecycle/spec gaps and no dependence on Binance execution. A positive midpoint return or external-paper performance is never sufficient.

## Limitations

- Coverage is a short, still-ingesting August 2026 window. Span overlap does not prove continuity or synchronized executable liquidity; it is inadequate for a stable Sharpe or broad regime claim.
- Book tables are snapshots, not stored own-order/MBO history. Queue priority, hidden size, cancellations, acknowledgements, partial fills, rejects and cancel races are unknown.
- Latest instrument metadata is current-at-observation, not a historical version for every event. Amount units, multiplier, settlement and delivery cannot be reconstructed from symbols.
- Funding numeric regularity is not semantic evidence. Current official formulas cannot be backfilled as historical facts without versioning.
- Estimated expiry prices are index-keyed and cannot presently be joined to instrument settlement cash flow. Delivery PnL is blocked.
- Raw displayed future size is retained in venue units. It is not BTC, USDC, hedge capacity or deployable notional until verified.
- Mark/oracle/index values are context for signal, funding and margin; they are not executable fills.
- The auto-paper notebooks are useful research maps, but their Binance proxies, equity/LOBSTER source samples, simplified fills and short smoke windows are not replications of Deribit execution.
- Binance Vision data is delayed, archive-based and non-executable here. Any feature result is a reference ablation only; Binance is never an execution or hedge venue.

## Primary and official sources

### Contract, market data, execution, and risk

- Deribit [`public/get_instruments`](https://docs.deribit.com/api-reference/market-data/public-get_instruments): current contract types, units, multiplier, currencies, tick/lot/minimum, expiry and commissions.
- Deribit [full-book snapshot/delta subscription](https://docs.deribit.com/subscriptions/orderbook/bookinstrument_nameinterval.md): snapshot/change semantics and sequence continuity.
- Deribit [`public/get_last_trades_by_instrument`](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_instrument): trade price, amount, direction and identifiers.
- Deribit [`public/get_funding_rate_history`](https://docs.deribit.com/api-reference/market-data/public-get_funding_rate_history) and [Funding Specifications](https://support.deribit.com/hc/en-us/articles/31424939178397-Funding-Specifications).
- Deribit [`public/get_delivery_prices`](https://docs.deribit.com/api-reference/market-data/public-get_delivery_prices): historical delivery-price API; a stored instrument/index linkage is still required.
- Deribit [combo creation](https://docs.deribit.com/api-reference/combo-books/private-create_combo), [order placement](https://docs.deribit.com/api-reference/trading/private-buy), and [portfolio simulation](https://docs.deribit.com/api-reference/account-management/private-simulate_portfolio).
- Binance [Public Data / Vision README](https://github.com/binance/binance-public-data/blob/master/README.md): archive availability, schemas and timestamp units; reference data only.

### Primary research

- Schmeling, Schrimpf & Todorov, [*Crypto carry*](https://www.bis.org/publ/work1087.htm), BIS Working Paper 1087, revised October 2025: cash-and-carry and limits to arbitrage.
- Guéant, [*Optimal market making*](https://arxiv.org/abs/1605.01862), arXiv:1605.01862v5: multi-asset inventory-aware market making.
- Fodra & Labadie, [*High-frequency market-making with inventory constraints and directional bets*](https://arxiv.org/abs/1206.4810): inventory penalty and directional reservation price.
- Cont, Kukanov & Stoikov, [*The Price Impact of Order Book Events*](https://arxiv.org/abs/1011.6402): best-quote OFI and depth-dependent short-horizon impact in equities.
- Huang, Lehalle & Rosenbaum, [*Simulating and analyzing order book data: The queue-reactive model*](https://arxiv.org/abs/1312.0563): state-dependent queues and market simulation/TCA.
- Kolm, Turiel & Westray, [*Deep order flow imbalance: Extracting alpha at multiple horizons from the limit order book*](https://doi.org/10.1111/mafi.12413), *Mathematical Finance* 33(4): stationary multi-level order-flow forecasting; cited only as a feature-design motivation.
- Gornall, Rinaldi & Xiao, [*Perpetual Futures and Basis Risk: Evidence from Cryptocurrency*](https://www.aeaweb.org/conference/2026/program/paper/ByyFEfr4), May 2025 working paper: perpetual contract design under constrained arbitrage; no performance transfer claimed.

