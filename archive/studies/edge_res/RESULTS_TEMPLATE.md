# Phase 1 experiment result

> Complete this record only from a saved `ExperimentResult` and the pre-registered
> analysis artifacts. This template makes no performance claim.

## Provenance

- Experiment / hypothesis ID:
- Feature-builder version or source revision:
- Target definition and horizon:
- Symbol(s), UTC date range, and session calendar:
- Source tables / extracts and immutable identifiers:
- Decision-time eligibility and exclusions applied:
- Feature and target row counts; joined and complete observations:
- Configuration: join keys, quantiles, fold settings, and fixed seed:

## Chronological folds

| Fold | Train window | Validation window | Untouched test window | Test observations | Top/bottom selected observations | Embargo / purge |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1 |  |  |  |  |  |  |
| 2 |  |  |  |  |  |  |
| 3 |  |  |  |  |  |  |

## Conditional distributions

Record nonempty target distributions by training-derived decile, then the required
symbol, session, and target-specific conditioning buckets.

| Conditioning bucket | Count | Mean | Median | P10 | P25 | P75 | P90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  |  |  |  |  |  |  |  |

## Effect and decay

- Out-of-sample top-versus-bottom effect (or stated oriented contrast):
- Fold-level contrast signs and consistency:
- Controlled effect and 95% moving-block-bootstrap interval:
- Permuted-null contrast and seed / block construction:
- Applicable naive-control contrast, fit data, and unavailable inputs:
- Decay horizon(s) evaluated and conditional effect at each horizon:

## Cost and computation

- Gross target convention:
- Marketable/passive fee configuration and total selected-observation cost:
- Compute environment, execution time, memory / storage cost, and artifact paths:

## Disposition

- `insufficient_data`, `rejected`, or `candidate`:
- Evidence for each promotion condition: stated falsification rule, at least two
  matching fold signs, comparison with permuted null, and comparison with the
  applicable naive control:
- Caveats, missing comparisons, and next permitted action:
