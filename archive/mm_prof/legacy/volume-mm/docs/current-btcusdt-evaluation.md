# Current BTCUSDT evaluation evidence

**Conclusion:** no strategy was accepted, and there is **no deployment evidence** from
this research cycle. The two walk-forward artifacts and the pre-registered locked
holdout artifact are all `rejected`. The zero-signal, zero-inventory baseline remains
the only baseline represented here; it is not a tradable deployment recommendation.

## Exact source universe and reduction

The universe is Binance Vision USDⓈ-M (`um`) **BTCUSDT** daily `trades` archives for
UTC dates **2026-05-11 through 2026-08-08 inclusive**. The completed
[source manifest](../results/btcusdt-2026-05-11_2026-08-08.source-manifest.json)
records all **90/90 available archives**, each archive URL, its sibling checksum URL,
the verified SHA-256, and local archive path. It reports 2,316,899,504 archive bytes
and 8,640 checksum bytes. There are no substituted market types or archive fallbacks.

Direct reduction of those verified raw trades produced **313,901,955 trades** into
**129,600 one-minute bars** over 7,776,000,000 ms (90 calendar days). These values,
the reducer run ID `btcusdt-2026-05-11_2026-08-08-direct-bars-v1`, and the local
DuckDB path are recorded under `data` in the
[locked-holdout artifact](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json).

The 30-day walk-forward evaluations use the final 2026-07-10--2026-08-08 slice:
**74,459,346 raw trades** reduced directly to **43,200 one-minute bars** over
2,592,000,000 ms. Its archive-level ingest manifest is
[the 30-day fast manifest](../results/btcusdt-2026-07-10_2026-08-08.fast-manifest.json).
Both walk-forward artifacts identify that manifest by SHA-256 and list its source
archive checksums.

## Predeclared evaluation protocol

All reported returns are counterfactual research proxies based on minute bars, not
live fills. In every evaluation, the comparator is
`zero_signal_zero_inventory`: zero active observations, zero gross return, and zero
cost. A candidate had to exceed a mean OOS net-return threshold of 0, have at least
100 active OOS observations, use at least two folds, have at least 2,000 training
bars, and meet the configured minimum coverage (1,209,600,000 ms). The artifacts,
not this summary, are the authoritative complete parameter grids and fold-by-fold
selection records.

| Protocol | Candidate definition and predeclared grid | Costs and OOS procedure |
| --- | --- | --- |
| [Profile/VWAP walk-forward](../results/experiments/dde3fa2bd4305963625e69b5606d89fdee9a115aa495c19de22251a4a167ca4a.json) | `profile_vwap_mean_reversion_quote_skew_proxy`; VWAP window 20 bars; deviation 1.0 or 1.5; holding horizon 1 or 3 bars; bar size 60,000 or 300,000 ms; fee and half-spread independently 0.5 or 1.0 bps. | 41 sequential train-only selections and 1,000-test-bar folds. Each selected candidate is evaluated OOS; fee plus half-spread assumptions are included in its selected parameter record. |
| [Order-flow walk-forward](../results/2daeca96407a2168bd102ba64627b33e01b8f2ec4ae6a82e895499e5393a1cd6.json) | `minute_bar_delta_divergence_stall_quote_skew_proxy`; delta z-score 1.5 or 2.0, imbalance 0.5 or 0.75, lookback 20 or 60 bars, price extension 1.0 or 3.0 bps, holding horizon 1, 3, or 5 bars. The signal uses the closed current minute and preceding completed minutes only; classified imbalance is explicitly not treated as absorption. | 0.5 bps fee and 0.5 bps half-spread per side (2.0 bps round trip), 41 sequential train-only selections, and 1,000-test-bar folds. |

For both walk-forwards, `min_train_bars`, `test_bars`, `min_folds`, the coverage
threshold, selection scope, configurations, fold windows, selected parameter IDs,
and OOS aggregates are in their linked JSON artifacts. The
[profile audit report](../results/reports/dde3fa2bd4305963625e69b5606d89fdee9a115aa495c19de22251a4a167ca4a.report.json)
is a derived evidence-only report for the profile run; it also marks deployment as
`not_demonstrated`.

## Measured walk-forward outcomes

| Evaluation | OOS observations / active observations | Gross return mean | Cost mean | Net return mean | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Profile/VWAP | 12,141 / 2,646 (21.7939%) | -0.00000509594371168126 | 0.00004358784284655301 | **-0.00004868378655823426** | Rejected: OOS mean net return did not exceed 0. |
| Order-flow | 40,857 / 21 (0.0514%) | -0.00000006757824698344583 | 0.00000010279756222923858 | **-0.00000017037580921268437** | Rejected: 21 active observations is below 100, and OOS mean net return did not exceed 0. |

The net figures above are the `out_of_sample.signal_metrics.net_return.mean` values
in the respective artifacts. Their zero-inventory baseline mean is exactly 0. The
profile artifact also records OOS net-return q01/q05 of
-0.0017382208634096452 / -0.0006612240175851934. The order-flow artifact records an
active-net q05 of -0.001288684116236749. These are reported as measurements, not as
claims of robustness.

## Locked holdout: pre-registered boundary and outcome

The order-flow parameter selection was restricted to the 60-day training window
**[2026-05-11T00:00:00Z, 2026-07-10T00:00:00Z)** (86,400 minute bars). The holdout
was then evaluated once on the disjoint 30-day window
**[2026-07-10T00:00:00Z, 2026-08-09T00:00:00Z)** (43,200 minute bars). The complete
pre-registered result, including windows in epoch milliseconds and the train-only
chosen parameter ID, is the
[locked-holdout artifact](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json).

The selected train-only order-flow parameters were delta z-score 2.0, imbalance
0.75, lookback 20 bars, price extension 1.0 bps, and holding horizon 5 bars, with
the same 0.5-bps fee and 0.5-bps half-spread per side (2.0 bps round trip). On the
holdout it generated **6 active observations of 43,195** (0.0139%), below the
required 100. Mean gross return was -0.00000004823544542521518, mean cost was
0.00000002778099317050585, and mean net return was
**-0.00000007601643859572101**. The zero-inventory baseline mean was 0; the recorded
mean-net-return difference was -0.00000007601643859572101. The artifact therefore
records all three rejection reasons: insufficient active observations, failure to
beat the baseline, and failure to exceed the predefined mean-net-return threshold.

## Audit and reproduction pointers

Every number in this document is directly inspectable without interpretation at the
following JSON locations:

- Source range, availability, archive/checksum provenance, and byte totals:
  [90-day source manifest](../results/btcusdt-2026-05-11_2026-08-08.source-manifest.json)
  (`start_date`, `end_date`, counts, totals, and `sources`).
- Full-period direct-reduction count and 60/30-day boundaries:
  [locked-holdout artifact](../results/locked-holdout/4fdbfc6c312b43bf4882028309163bb6a642d93a75b91597f7bd3dbf1c34214d.json)
  (`data`, `locked_holdout.train_window`, `locked_holdout.holdout_window`,
  `locked_holdout.selection`, and `locked_holdout.evaluation`).
- 30-day archive ingestion count and file-level provenance:
  [fast manifest](../results/btcusdt-2026-07-10_2026-08-08.fast-manifest.json)
  (`configuration`, `row_count`, `sources`).
- Profile configuration, 41 fold selections, OOS aggregates, and verdict:
  [profile experiment](../results/experiments/dde3fa2bd4305963625e69b5606d89fdee9a115aa495c19de22251a4a167ca4a.json)
  (`configuration`, `folds`, `out_of_sample`, `reasons`, `verdict`).
- Order-flow equivalents:
  [order-flow experiment](../results/2daeca96407a2168bd102ba64627b33e01b8f2ec4ae6a82e895499e5393a1cd6.json)
  (the same fields).

## Condition for another independent iteration

This cycle does **not** supply a candidate to tune or deploy. Before an independent
new strategy iteration could make a promotable claim, it would need a newly
predeclared hypothesis and grid; additional verified, non-overlapping data spanning
enough regimes to satisfy the active-observation requirement; and an untouched final
holdout. Its execution validation would need contemporaneous executable quote/depth
and fill evidence (including latency, queue/partial-fill behavior, and realized fees
and slippage), because minute-bar trade proxies cannot establish those properties.
The new evaluation would also need to retain the zero-inventory comparison, apply
costs before selection, use train-only selection with walk-forward OOS reporting,
and pass the predeclared activity, net-return, tail-risk, and holdout criteria. These
are requirements for future evidence, not a claim that such evidence presently
exists.
