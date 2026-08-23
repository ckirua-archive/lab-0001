# BTCUSDT USDⓈ-M strategy search: evidence and decision

## Decision

**No strategy was accepted and nothing is approved for deployment.** Every evaluated
candidate family below has either a `rejected` result artifact or, in the OI/funding
case, could not form a complete chronological evaluation. No reported return is a
claim of profitability, executable fills, or deployable alpha. The zero-signal,
zero-inventory comparator is a research baseline, not a recommendation.

## Exact source coverage and limits

The universe is Binance Vision USDⓈ-M (`um`) **BTCUSDT**, UTC dates
**2026-05-11 through 2026-08-08 inclusive**. The completed
[trade source manifest](../results/btcusdt-2026-05-11_2026-08-08.source-manifest.json)
(`start_date`, `end_date`, `archive_count`, `available_archive_count`, `sources`)
records **90/90** daily `trades` archives as available, with verified sibling
checksums, totaling **2,316,899,504** archive bytes. It is the provenance record for
all trade-derived results here.

| Source family | Coverage actually available to this search | Evidence and implication |
| --- | --- | --- |
| Native daily `trades` | 90/90 days, 2026-05-11--2026-08-08 | The [trade manifest](../results/btcusdt-2026-05-11_2026-08-08.source-manifest.json) is authoritative. Its direct reduction produced 313,901,955 trades and 129,600 one-minute bars, as recorded in the [`data` section of the locked-holdout artifact](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json). |
| Daily `bookDepth` | 90/90 available, downloaded, and checksum-verified | The [ancillary catalog](../results/btcusdt-2026-05-11_2026-08-08.ancillary-catalog.json) records the availability and file provenance. This is sampled aggregate depth, not an L2/BBO event stream; the [data contract](data-contract.md) prohibits inferring queues, individual levels, spread, or bid/ask side from it. |
| Daily `metrics` (including OI) | 90/90 available and checksum-verified | The [metrics/funding catalog](../results/btcusdt-2026-05-11_2026-08-08.metrics-funding-catalog.json) records the files used by the OI candidate search. Native OI observation cadence is retained; it is not assumed to be a trade-tick signal. |
| Monthly `fundingRate` | May, June, and July available and verified; August unavailable | The same [metrics/funding catalog](../results/btcusdt-2026-05-11_2026-08-08.metrics-funding-catalog.json) records three available monthly archives and the unavailable August archive. The corrected OI tournament explicitly excludes the unavailable 2026-08-01--2026-09-01 funding interval in its [configuration](../results/oi-tournament/af0330576fa5afd6aebc5cd5829244aa199c3af82d8ab49cdee3e43cf783dd78.json). |
| Daily `liquidationSnapshot` | **0/90 available** | The [ancillary catalog](../results/btcusdt-2026-05-11_2026-08-08.ancillary-catalog.json) records all 90 dates as `unavailable`, not as zero liquidation rows. Thus liquidation-based ideas were **not evaluated**; this is an availability limitation, not a failed liquidation strategy. |

The archives establish historical observations, not executable trading conditions. In
particular, the available depth data cannot validate queue position, fill probability,
latency, partial fills, realized spread, or realized slippage; those semantic limits are
frozen in the [data contract](data-contract.md). The return calculations below are
therefore counterfactual research proxies under stated costs, not live-fill evidence.

## Candidate families and chronological method

All candidate definitions, grids, costs, fold boundaries, selections, and outcomes are
stored in the linked JSON; this table is an index, not a substitute for the artifacts.

| Family | Candidate dimensions searched | Chronological method and cost model | Artifact |
| --- | --- | --- | --- |
| Profile/VWAP mean reversion | 20-bar VWAP; deviation 1.0/1.5; 1/3-bar holding; 60,000/300,000 ms bars; fee and half-spread 0.5/1.0 bps | 41 sequential train-only selections and 1,000-bar OOS folds; artifact requires at least two folds, 2,000 training bars, 100 active OOS samples, and positive mean OOS net return. | [Profile/VWAP evaluation](../results/experiments/dde3fa2bd4305963625e69b5606d89fdee9a115aa495c19de22251a4a167ca4a.json) |
| Profile mean reversion | 12 combinations: prior-session profile session Asia/London/New York; minimum delta fraction 0.25/0.5; minimum extension 5/10 bps; value-area fraction 0.7 | Causal prior-session profile events with 5-minute markouts; six expanding train-only selections before the locked holdout under `expanding_train_only_oos_then_locked_holdout`; 0.5-bps fee plus 0.5-bps half-spread per side (2.0 bps round trip). | [Profile mean-reversion tournament](../results/profile-tournament/8315f335907d3d125f11c79309f783bf06d63f453af3ab32b0a05047e6791d52.json) |
| Minute-bar order-flow divergence/stall | Delta z-score 1.5/2.0; imbalance 0.5/0.75; lookback 20/60; extension 1.0/3.0 bps; 1/3/5-bar holding | 41 sequential train-only selections and 1,000-bar OOS folds; 0.5-bps fee plus 0.5-bps half-spread per side (2.0 bps round trip). | [Order-flow evaluation](../results/2daeca96407a2168bd102ba64627b33e01b8f2ec4ae6a82e895499e5393a1cd6.json) and [locked holdout](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json) |
| Footprint stacked-imbalance stall reversal | 108 combinations: time-60,000-ms or tick-1,000-trade bars; imbalance ratio 2/3/4; stack length 2/3/4; context 0/5 bps; 1/3/5-bar horizon | `expanding_train_only_oos_then_locked_holdout`; 213 recorded expanding folds, 10,000 minimum train decisions, 2,000 test decisions, and 2.0-bps round-trip cost. | [Footprint tournament](../results/footprint-tournament/5b8a9acb6f53844a3c4d88146aa8ba76c6b03bc8d92e8c70ba806aea034ba3b2.json) |
| Sampled-depth state | Four combinations: percentage band 0.2/5; maximum age 60,000/300,000 ms; thin/deep thresholds 10/100 or 50/500; 5-bar horizon | `expanding_train_only_oos_then_locked_holdout`; 59 recorded expanding folds, 10,000 minimum train decisions, 2,000 test decisions, and 2.0-bps round-trip cost. Missing or stale depth is skipped, never zero-filled. | [Depth tournament](../results/depth-tournament/f0245b6e985f228d675d67a06f09ab3781b6142903597f35091862cc661ba064.json) |
| OI/funding-conditioned footprint | Base quantity; imbalance ratio 2/3; stack 1/2; delta fraction 0.25/0.5; OI change 0.01/0.03; funding rate 0.00005/0.0001 | Intended chronological train/gap/test procedure with 2,000 train and 500 test decisions; the corrected run produced no complete fold. | [OI tournament](../results/oi-tournament/af0330576fa5afd6aebc5cd5829244aa199c3af82d8ab49cdee3e43cf783dd78.json) |

For the footprint and depth tournaments, each fold selects using only its preceding
training window, then evaluates the selected definition out of sample; both artifacts
name the protocol `expanding_train_only_oos_then_locked_holdout`. Their final locked
holdout is the disjoint half-open interval **[2026-07-10T00:00:00Z,
2026-08-09T00:00:00Z)**, recorded as epoch boundaries in the respective
[footprint](../results/footprint-tournament/5b8a9acb6f53844a3c4d88146aa8ba76c6b03bc8d92e8c70ba806aea034ba3b2.json)
and [depth](../results/depth-tournament/f0245b6e985f228d675d67a06f09ab3781b6142903597f35091862cc661ba064.json)
artifacts. This order prevents a fold or locked-holdout result from selecting its own
parameters.

## Rejection record

| Evaluation | Recorded outcome | Why it is not a profitable-strategy claim |
| --- | --- | --- |
| Profile/VWAP | `rejected`: OOS mean net return did not exceed the predefined threshold. | Its [evaluation artifact](../results/experiments/dde3fa2bd4305963625e69b5606d89fdee9a115aa495c19de22251a4a167ca4a.json) reports OOS mean net return -0.00004868378655823426. |
| Profile mean reversion | `rejected`, with no accepted candidate. The train-only selection had 834 active locked-holdout observations, mean net return -0.0002951040683798518, and net q05 -0.0018896297780701676. | The [profile mean-reversion tournament artifact](../results/profile-tournament/8315f335907d3d125f11c79309f783bf06d63f453af3ab32b0a05047e6791d52.json) records failure of the locked-holdout positive mean-net-return and lower-tail gates. |
| Minute-bar order flow | `rejected`: 21 active OOS observations, below the required 100, and OOS mean net return did not exceed zero. The separately pre-registered holdout also rejects the selected definition. | The [evaluation artifact](../results/2daeca96407a2168bd102ba64627b33e01b8f2ec4ae6a82e895499e5393a1cd6.json) and [locked-holdout artifact](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json) record the thresholds and rejection reasons. |
| Footprint | `rejected`, with no accepted candidate. On the final holdout, 64,506 active observations had mean net return -0.00022211637835967273 and net q05 -0.0017164080091880084. | The [tournament artifact](../results/footprint-tournament/5b8a9acb6f53844a3c4d88146aa8ba76c6b03bc8d92e8c70ba806aea034ba3b2.json) records failure of both positive mean-net-return and positive lower-tail gates. |
| Sampled depth | `rejected`, with no accepted candidate. On the final holdout, 43,194 active observations had gross return mean 0, mean net return -0.0002000000000001621, and net q05 -0.00020000000000000004. | The [tournament artifact](../results/depth-tournament/f0245b6e985f228d675d67a06f09ab3781b6142903597f35091862cc661ba064.json) records failure of both positive mean-net-return and positive lower-tail gates. |
| OI/funding-conditioned footprint | The **tournament** is `rejected` because there were not enough observations for one full chronological train/gap/test fold; it has zero folds and no selected candidate. | The corrected [OI artifact](../results/oi-tournament/af0330576fa5afd6aebc5cd5829244aa199c3af82d8ab49cdee3e43cf783dd78.json) records that reason. It supersedes the prior OI artifact, which is invalidated for markout-completion boundary leakage. This is not a performance rejection of a fully evaluated candidate and is not evidence of profitability. |

The `ranked` and `rejected` companion records preserve the terminal candidate details:
[footprint ranked](../results/footprint-tournament/5b8a9acb6f53844a3c4d88146aa8ba76c6b03bc8d92e8c70ba806aea034ba3b2.ranked.json),
[footprint rejected](../results/footprint-tournament/5b8a9acb6f53844a3c4d88146aa8ba76c6b03bc8d92e8c70ba806aea034ba3b2.rejected.json),
[depth ranked](../results/depth-tournament/f0245b6e985f228d675d67a06f09ab3781b6142903597f35091862cc661ba064.ranked.json),
[depth rejected](../results/depth-tournament/f0245b6e985f228d675d67a06f09ab3781b6142903597f35091862cc661ba064.rejected.json),
[OI ranked](../results/oi-tournament/af0330576fa5afd6aebc5cd5829244aa199c3af82d8ab49cdee3e43cf783dd78.ranked.json),
and [OI rejected](../results/oi-tournament/af0330576fa5afd6aebc5cd5829244aa199c3af82d8ab49cdee3e43cf783dd78.rejected.json).

## Status of unavailable and future work

Two categories must not be relabeled as rejected strategies:

1. **Unavailable liquidation data:** every requested `liquidationSnapshot` archive is
   unavailable (0/90), so no liquidation candidate had a source to test. This is a data
   availability result in the [ancillary catalog](../results/btcusdt-2026-05-11_2026-08-08.ancillary-catalog.json), not a zero-liquidation observation and not a liquidation-strategy failure.
2. **Untested future work:** a new hypothesis, newly available liquidation/funding or
   executable quote/depth data, additional non-overlapping regimes, and a newly
   predeclared chronological evaluation would be future research. None exists in the
   current artifacts, and none is a rejected candidate merely because it has not been
   tested.

Accordingly, this search supplies no parameter set to tune, paper-trade, shadow, or
deploy. Any future deployment claim would require new, independent evidence with
executable quote and fill validation as well as a new untouched holdout; it cannot be
inferred from these rejected proxy evaluations.
