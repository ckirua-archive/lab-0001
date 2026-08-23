# Flow, Speed, Aggregate Depth, and Direction Research

## Decision

**Do not promote a strategy or quote gate.** The fixed studies support one narrow result: BTC 300-aggTrade aggressor flow has modest short-horizon directional ordering. HYPE ordering is weak, event speed is not a stable standalone direction effect, and aggregate percentage-band depth does not add broad out-of-sample value over flow on matched rows. The fixed direction gate is rejected: BTC has no valid full-fold comparison because the gated folds breach the inventory cap, while HYPE's paired completed folds show only a 0.0935 percentage-point mean-return difference and slightly worse one-footprint fill markout.

## Sources, coverage, and semantics

This synthesis uses the current generated artifacts and their reports:

- [`footprint_direction_study.json`](footprint_direction_study.json) and [`FOOTPRINT_DIRECTION_STUDY.md`](FOOTPRINT_DIRECTION_STUDY.md): May-fitted logistic direction models, June validation, and July held-out evaluation.
- [`flow_speed_depth_behavior.json`](flow_speed_depth_behavior.json) and [`FLOW_SPEED_DEPTH_BEHAVIOR.md`](FLOW_SPEED_DEPTH_BEHAVIOR.md): fixed-bin descriptive behavior with UTC-day cluster-bootstrap uncertainty.
- [`directional_pingpong_study.json`](directional_pingpong_study.json) and [`DIRECTIONAL_PINGPONG_STUDY.md`](DIRECTIONAL_PINGPONG_STUDY.md): the fixed probability gate applied to the aggressor-touch inventory replay.

The schema-v3 feature population contains 558,039 BTC and 258,633 HYPE exact 300-aggTrade footprints. The underlying aggregate-depth input has 336,651 snapshots per asset across 122 verified April–July UTC days, with no missing days. A footprint feature and its decision are known at `close[i]`; strictly prior rolling references use 300 prior observations. Forward outcomes are `close[i+h] / close[i] - 1` for `h = 1, 3, 10`, starting at `close[i]` and ending strictly after *i* at `close[i+h]`.

Those forward returns are **descriptive close-to-close market returns**, not net trading returns. They do not include a quote price, spread capture, fill probability, queue priority, fees, inventory path, or liquidation. Likewise, Binance Vision `bookDepth` is cumulative bid/ask base or notional depth inside percentage bands. It is not BBO size, an L2/L3 book or queue, own-order position, executable liquidity, or a fill guarantee. Latest-prior depth can also be stale; the direction features include measured staleness and impose a 60-second maximum.

## Fixed protocol and month roles

- **April 2026:** warmup only; it supplies prior rolling references and no reported outcomes.
- **May 2026:** the only fit month for logistic coefficients, 1/99 winsor limits, and standardization. In the behavior study, May is merely the first separately reported descriptive cohort; its bins do not tune anything.
- **June 2026:** validation with the May preprocessing and coefficients frozen.
- **July 2026:** held-out test, not used to select a model, feature, bin, or gate threshold.

The direction models are predeclared logistic regressions with intercept, fixed L2 = 1, and horizons 1, 3, and 10. `flow_only` uses all rows with flow features. `depth_only` uses all rows with depth features. `combined` uses flow plus aggregate-depth features. **Only `flow_matched` may be compared with `combined` to infer incremental depth value**, because it refits the flow columns on exactly the same combined complete-case rows in every split. `flow_only` remains a useful descriptive baseline but has a different denominator.

The behavior bins are also fixed: normalized notional delta is negative below -0.1 and positive above 0.1; relative trade speed is slow below 0.5×, typical from 0.5× through 2×, and fast above 2× its strictly-prior 300-footprint median; 0.2% aggregate-depth imbalance is negative below -0.2 and positive above 0.2. Reported 95% intervals are deterministic percentile intervals from 2,000 whole-UTC-day cluster-bootstrap replicates. They address within-day dependence but do not establish causality or remove dependence across adjacent days.

## Fixed-bin descriptive evidence

To avoid choosing a favorable month or asset, the table below uses the same one-footprint horizon and the same representative fixed bins for **all six asset-month cohorts**. Each cell is mean forward bps with its UTC-day cluster-bootstrap 95% interval. Neutral rows and the full h3/h10 results remain in the source artifact.

| Asset | Cohort | Flow negative | Flow positive | Speed typical | Speed fast | Depth negative | Depth positive |
|---|---|---:|---:|---:|---:|---:|---:|
| BTC | May | -0.1951 [-0.2184, -0.1714] | 0.1952 [0.1588, 0.2312] | -0.0129 [-0.0308, 0.0039] | 0.0131 [-0.0143, 0.0396] | -0.0473 [-0.0946, 0.0009] | 0.0336 [-0.0038, 0.0718] |
| BTC | June | -0.2210 [-0.2436, -0.1972] | 0.1944 [0.1680, 0.2187] | -0.0279 [-0.0458, -0.0084] | 0.0341 [-0.0042, 0.0675] | -0.0653 [-0.1210, -0.0035] | 0.0057 [-0.0265, 0.0425] |
| BTC | July | -0.1948 [-0.2137, -0.1736] | 0.2110 [0.1815, 0.2401] | 0.0125 [-0.0062, 0.0311] | 0.0050 [-0.0234, 0.0323] | -0.0202 [-0.0897, 0.0385] | 0.0265 [-0.0149, 0.0718] |
| HYPE | May | -0.0236 [-0.1331, 0.0953] | 0.2000 [0.1004, 0.3047] | 0.0887 [-0.0045, 0.1790] | 0.0875 [-0.0695, 0.2495] | 0.1219 [-0.1488, 0.3717] | 0.0769 [-0.0644, 0.2620] |
| HYPE | June | -0.0620 [-0.1527, 0.0377] | 0.0624 [-0.0288, 0.1501] | -0.0647 [-0.1497, 0.0241] | 0.2523 [0.1262, 0.3730] | -0.1530 [-0.3562, 0.0643] | 0.0238 [-0.1685, 0.2207] |
| HYPE | July | -0.0893 [-0.2211, 0.0457] | 0.0134 [-0.0777, 0.1182] | -0.0936 [-0.1841, 0.0007] | 0.1841 [0.0176, 0.3566] | 0.0059 [-0.2955, 0.3183] | 0.1503 [-0.0887, 0.4026] |

BTC flow signs and intervals repeat across May, June, and July. HYPE's May positive-flow bin does not repeat with an interval excluding zero in June or July. HYPE's fast-speed mean is positive with intervals above zero in June and July, but not May; BTC fast-speed intervals include zero in every month. Thus speed is conditional descriptive evidence, not a standalone stable direction result. The depth endpoints are imprecise and inconsistent: the BTC June negative-depth interval is below zero, but the corresponding May and July intervals include zero, as do both HYPE depth endpoints in all three months. At h1, BTC's fixed flow/depth agreement and disagreement bins preserve the sign of flow in May, June, and July, so they do not isolate an incremental depth effect.

## Frozen-model evidence

The exact one-footprint July held-out metrics are:

| Asset | Model | N | Up rate | Accuracy | ROC AUC | Log loss | Brier | Q1/Q2/Q3/Q4/Q5 mean signed bps |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BTC | flow_only | 113523 | 0.500145 | 0.528395 | 0.539728 | 0.690767 | 0.248812 | -0.325/-0.115/-0.006/0.117/0.362 |
| BTC | flow_matched | 113507 | 0.500119 | 0.528285 | 0.539650 | 0.690781 | 0.248819 | -0.323/-0.112/-0.006/0.110/0.363 |
| BTC | combined | 113507 | 0.500119 | 0.528161 | 0.539658 | 0.690771 | 0.248814 | -0.330/-0.113/0.008/0.110/0.357 |
| BTC | depth_only | 113507 | 0.500119 | 0.501670 | 0.503019 | 0.693142 | 0.249997 | -0.006/0.022/-0.013/0.021/0.008 |
| HYPE | flow_only | 45602 | 0.492040 | 0.508684 | 0.511643 | 0.692941 | 0.249897 | -0.068/-0.089/-0.026/-0.176/0.145 |
| HYPE | flow_matched | 45595 | 0.492071 | 0.508521 | 0.511412 | 0.692945 | 0.249899 | -0.008/-0.133/-0.018/-0.177/0.122 |
| HYPE | combined | 45595 | 0.492071 | 0.509025 | 0.510598 | 0.692982 | 0.249917 | -0.003/-0.166/-0.075/-0.082/0.112 |
| HYPE | depth_only | 45595 | 0.492071 | 0.505209 | 0.501974 | 0.693146 | 0.250000 | 0.115/-0.092/-0.143/-0.001/-0.094 |

The matched incremental-depth comparison across both out-of-sample months and all horizons is:

| Asset | Horizon | June flow_matched AUC | June combined AUC | June Δ | July flow_matched AUC | July combined AUC | July Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1 | 0.536524 | 0.536817 | +0.000293 | 0.539650 | 0.539658 | +0.000008 |
| BTC | 3 | 0.521534 | 0.522371 | +0.000837 | 0.519512 | 0.520736 | +0.001224 |
| BTC | 10 | 0.514310 | 0.515592 | +0.001282 | 0.510322 | 0.516070 | +0.005748 |
| HYPE | 1 | 0.513507 | 0.512191 | -0.001316 | 0.511412 | 0.510598 | -0.000814 |
| HYPE | 3 | 0.511988 | 0.511591 | -0.000397 | 0.507513 | 0.505348 | -0.002165 |
| HYPE | 10 | 0.510993 | 0.511142 | +0.000149 | 0.500053 | 0.489366 | -0.010687 |

BTC h1 flow ordering is modest but repeatable: `flow_only` AUC is 0.536700 in June and 0.539728 in July, with ordered probability-quintile mean returns in July. HYPE is much weaker. Aggregate depth is near chance alone at h1, and adding it is effectively neutral for BTC h1 and worse for HYPE h1. BTC shows small matched AUC increases at h3/h10, largest at July h10, but that pattern does not transfer to HYPE. Therefore the supported conclusion is **no broad incremental aggregate-depth value**, not that every individual matched comparison is exactly zero.

## Fixed direction-gate evidence

The gate uses the predeclared May-fitted h1 `combined` model: `p_up < 0.45` disables the bid, `p_up > 0.55` disables the ask, inclusive boundary values change neither side, and missing/invalid depth disables both. A score uses only records timestamped no later than footprint *i* completion; it changes quotes only after *i*, and the retained quote is tested against footprint *i+1* aggressor extrema. The replay is an aggressor-touch accounting proxy, not a queue or execution simulation.

Full-fold comparison is valid only when both variants complete the same fold. Both BTC gated folds terminate at the inventory cap while their baselines complete, so every BTC gate-minus-baseline return, drawdown, PnL, and activity comparison is null. The reported BTC rejected-prefix fills and markouts are accounting records only and cannot be compared with the completed baselines.

Only the two HYPE June/July folds are paired and completed. Aggregated across those identical folds:

| Variant | Paired folds | Fills | Cycles | Turnover $ | Fees $ | PnL $ | Mean return | Worst MDD | h1 markout bps | h3 | h10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 81387 | 31913 | 306543.1861 | 30.6534 | -138.4016 | -69.2008% | 84.5275% | -3.5438 | -3.5439 | -3.6279 |
| gated | 2 | 81029 | 31773 | 305793.9376 | 30.5785 | -138.2146 | -69.1073% | 84.3678% | -3.5466 | -3.5493 | -3.6219 |

Gate minus baseline is 0.0935 percentage points in mean return and -0.1597 percentage points in worst drawdown, but the h1 fill markout is 0.0028 bps worse (-3.5466 versus -3.5438). These are two paired proxy folds, not an execution result, and they do not justify the gate. BTC supplies no comparable estimate at all. The fixed gate is therefore rejected rather than retuned.

## Limitations and next experiment

The evidence spans one warmup month and three outcome months for two assets. Forward horizons overlap, day-bootstrap intervals do not establish causality, and no reported direction metric supplies execution, spread, fee, queue, or own-order information. The quote replay's aggressor-touch rule and cap censoring prevent deployability or fill-quality conclusions. Aggregate percentage-band depth cannot answer whether a quote was at the BBO, how much size was ahead, or whether an own order would have filled.

The next data experiment is **synchronized BBO/L2/own-order queue shadow logging**, not another threshold sweep. For the same fixed 300-aggTrade decisions, record exchange-sequenced BBO and L2 updates, trades, clock offsets, and shadow own-order submit/ack/cancel state with estimated size ahead and queue evolution. Predeclare the quote rule and a later held-out period, then measure quote eligibility, queue-conditioned shadow fills, adverse markout, and inventory/cap paths. Until those observables exist, neither percentage-band depth nor another probability cutoff can resolve the execution question.
