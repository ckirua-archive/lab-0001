# Direction-Gated Inventory Ping-Pong Study

## Fixed protocol

This is an aggressor-touch proxy, **not executable liquidity, L2/L3 queue simulation, or a deployable strategy**. Binance Vision `bookDepth` values are aggregate sizes at percentage bands, not top-of-book size.
- Model: per-asset `combined` logistic model, horizon 1, trained on 2026-05 only with fixed L2=1.0. Coefficients are frozen before validation/test replay.
- Replay: independent $100 folds for 2026-06, 2026-07; baseline is the exact `magnet_toxicity_inventory` replay.
- Gate: p_up < 0.45 disables bid; p_up > 0.55 disables ask; inclusive boundary scores leave both baseline sides unchanged. Missing/invalid required depth disables both.
- Timing: a score uses only records timestamped no later than footprint i completion, changes only quote sides after i, and the quote is tested only against i+1 aggressor extrema.
- The gate never changes quote price, retained-side notional, fill proxy, cost, cap, lifecycle, markout, or terminal-liquidation accounting.
- Rejected folds: baseline 0, gated 2, either variant 2 (first inventory-cap breach terminates only that fold).

## Full-fold comparability

PnL, return, drawdown, and activity differences are defined only when both variants complete the same fold. A cap-rejected prefix is never compared with a completed fold.
- **BTC: the gate cannot be compared full-fold for 2026-06, 2026-07** because at least one variant was rejected; every per-fold delta is null.
- **HYPE: paired completed deltas are valid for 2026-06, 2026-07** because both variants completed the identical folds.

### Aggregate performance on paired completed folds only

| variant | paired folds | fills | cycles | turnover $ | fees $ | PnL $ | mean return | worst MDD | m1 bps | m3 bps | m10 bps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 81387 | 31913 | 306543.1861 | 30.6534 | -138.4016 | -69.2008% | 84.5275% | -3.5438 | -3.5439 | -3.6279 |
| gated | 2 | 81029 | 31773 | 305793.9376 | 30.5785 | -138.2146 | -69.1073% | 84.3678% | -3.5466 | -3.5493 | -3.6219 |

Paired aggregate delta status: **comparable** (`same_folds_and_both_variants_completed`). Gate minus baseline: fills -358, cycles -140, turnover $-749.2485, fees $-0.0749, PnL $0.1870, mean return 0.0935 percentage points, worst MDD -0.1597 percentage points.

### Per-fold paired completed deltas

| asset | month | fills Δ | cycles Δ | turnover $ Δ | fees $ Δ | PnL $ Δ | return Δ pp | MDD Δ pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HYPE | 2026-06 | -352.0000 | -138.0000 | -740.5940 | -0.0741 | 0.1597 | 0.1597 | -0.1597 |
| HYPE | 2026-07 | -6.0000 | -2.0000 | -8.6545 | -0.0009 | 0.0273 | 0.0273 | -0.0272 |

### Non-comparable folds

| asset | month | baseline status | gated status | comparison status | reason |
|---|---|---|---|---|---|
| BTC | 2026-06 | completed | cap_violation | not_comparable | `unequal_censoring_at_inventory_cap` |
| BTC | 2026-07 | completed | cap_violation | not_comparable | `unequal_censoring_at_inventory_cap` |

## Rejected-prefix activity (not full-fold performance)

These fills, turnover, fees, and markouts occurred only before cap termination. They are accounting records, not gate-performance comparisons.

| asset | month | variant | fills | cycles | turnover $ | fees $ | m1 bps | m3 bps | m10 bps |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 2026-06 | gated | 18968 | 7567 | 116997.3703 | 11.6997 | -1.5068 | -1.5215 | -1.5791 |
| BTC | 2026-07 | gated | 30667 | 12300 | 174506.8117 | 17.4507 | -1.4300 | -1.3959 | -1.3574 |

## Unpaired completed records (not a gate comparison)

A completed record listed here is retained in full, but its rejected counterpart makes every cross-variant delta invalid.

| asset | month | variant | fills | turnover $ | fees $ | PnL $ | return | MDD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BTC | 2026-06 | baseline | 107927 | 334936.3290 | 33.4933 | -86.2348 | -86.2348% | 86.2348% |
| BTC | 2026-07 | baseline | 63098 | 280354.4762 | 28.0347 | -66.1673 | -66.1673% | 66.1676% |

## Gate and score diagnostics

### BTC 2026-06

- Gate reasons: `{"high_probability_disables_ask": 3996, "low_probability_disables_bid": 4729, "missing_or_invalid_depth": 848, "neutral_probability_no_change": 28279}`
- Fully skipped decisions: 848; reasons: `{"missing_or_invalid_depth": 848}`
- Live sides removed: bid 2387, ask 2198.
- Depth staleness seconds: n=37004, mean=15.3272, median=14.7870, p95=30.0125, max=59.9980.
- Gated fill score-side alignment: 10910/18968 (57.5179%), mean signed probability edge 0.0181.

### BTC 2026-07

- Gate reasons: `{"high_probability_disables_ask": 5560, "low_probability_disables_bid": 6722, "missing_or_invalid_depth": 9, "neutral_probability_no_change": 46628}`
- Fully skipped decisions: 9; reasons: `{"missing_or_invalid_depth": 9}`
- Live sides removed: bid 2595, ask 2028.
- Depth staleness seconds: n=58910, mean=14.8709, median=14.7165, p95=28.9110, max=57.2820.
- Gated fill score-side alignment: 17266/30667 (56.3016%), mean signed probability edge 0.0151.

### HYPE 2026-06

- Gate reasons: `{"low_probability_disables_bid": 57, "missing_or_invalid_depth": 646, "neutral_probability_no_change": 104320}`
- Fully skipped decisions: 646; reasons: `{"missing_or_invalid_depth": 646}`
- Live sides removed: bid 528, ask 528.
- Depth staleness seconds: n=104377, mean=15.0399, median=14.7840, p95=29.1690, max=59.9680.
- Gated fill score-side alignment: 32842/56193 (58.4450%), mean signed probability edge 0.0069.

### HYPE 2026-07

- Gate reasons: `{"low_probability_disables_bid": 17, "missing_or_invalid_depth": 7, "neutral_probability_no_change": 45578}`
- Fully skipped decisions: 7; reasons: `{"missing_or_invalid_depth": 7}`
- Live sides removed: bid 6, ask 7.
- Depth staleness seconds: n=45595, mean=14.6900, median=14.3080, p95=28.6850, max=55.1580.
- Gated fill score-side alignment: 13975/24836 (56.2691%), mean signed probability edge 0.0053.

## Frozen May model parameters

### BTC

```json
{
  "coefficients": {
    "depth_imbalance_0_2pct": 0.003947710779647487,
    "depth_imbalance_0_2pct_change": 0.01506700384858609,
    "depth_imbalance_1pct": -0.0019113930932433145,
    "depth_imbalance_5pct": 0.0026178231484172824,
    "depth_staleness_seconds": -0.009294188679474168,
    "log_depth_notional_0_2pct_relative_median": -0.0027195186926575296,
    "log_notional_speed_relative_median": 0.026482846036927382,
    "log_trade_speed_relative_median": -0.030759591606782245,
    "mean_trade_size_imbalance": -0.03453327853685343,
    "normalized_notional_delta": 0.17820894335976234,
    "poc_migration_8_normalized": -0.018321931220172893
  },
  "converged": true,
  "feature_names": [
    "normalized_notional_delta",
    "log_trade_speed_relative_median",
    "log_notional_speed_relative_median",
    "mean_trade_size_imbalance",
    "poc_migration_8_normalized",
    "depth_imbalance_0_2pct",
    "depth_imbalance_1pct",
    "depth_imbalance_5pct",
    "log_depth_notional_0_2pct_relative_median",
    "depth_imbalance_0_2pct_change",
    "depth_staleness_seconds"
  ],
  "intercept": -0.010851128917078354,
  "l2_penalty": 1.0,
  "model": "combined",
  "sample_scope": "combined_flow_and_depth_complete_case_rows",
  "solver": "deterministic_newton",
  "solver_iterations": 4,
  "standardization_mean": [
    0.0005901361018843355,
    0.27978582515543593,
    0.3197543567426169,
    0.0013066386122526671,
    -0.000350167527654455,
    0.004653273413507921,
    -0.0022461715285754433,
    -0.04241360890260707,
    0.031061254078498628,
    0.00048104261457357676,
    15.990892814282665
  ],
  "standardization_scale": [
    0.5009839868084107,
    1.3505438928272195,
    1.6271011809628206,
    0.3632154668678065,
    0.11411944955524281,
    0.17077618380565157,
    0.24502489490253695,
    0.1165240814844014,
    0.22352661572595187,
    0.10041352472546798,
    10.351560843544153
  ],
  "training_count": 107491,
  "training_split": "May",
  "winsor_lower_1_percent": [
    -0.9765907825968868,
    -1.5936913195780746,
    -2.037374120794084,
    -0.8158342269348072,
    -0.2912769366953836,
    -0.5934134479389133,
    -0.49643000245163954,
    -0.26306685130509716,
    -0.47172129952206504,
    -0.3322299315214944,
    0.25590000000000007
  ],
  "winsor_upper_99_percent": [
    0.9759387028983108,
    6.261937510675441,
    7.259217719811757,
    0.81053621535309,
    0.28738552772957177,
    0.4722321740634801,
    0.4593689375235888,
    0.21413641113038703,
    1.1706480349515338,
    0.33045404045769666,
    50.27040000000002
  ]
}
```

### HYPE

```json
{
  "coefficients": {
    "depth_imbalance_0_2pct": -0.019319623336632393,
    "depth_imbalance_0_2pct_change": 0.010379651569661532,
    "depth_imbalance_1pct": -0.006102334723445832,
    "depth_imbalance_5pct": 0.008482594885756216,
    "depth_staleness_seconds": 0.004495905007882089,
    "log_depth_notional_0_2pct_relative_median": 0.014576808755698927,
    "log_notional_speed_relative_median": -0.009603302187921062,
    "log_trade_speed_relative_median": -0.005923577881014364,
    "mean_trade_size_imbalance": -0.02668551037524689,
    "normalized_notional_delta": 0.05720746653651951,
    "poc_migration_8_normalized": 0.014333606882363275
  },
  "converged": true,
  "feature_names": [
    "normalized_notional_delta",
    "log_trade_speed_relative_median",
    "log_notional_speed_relative_median",
    "mean_trade_size_imbalance",
    "poc_migration_8_normalized",
    "depth_imbalance_0_2pct",
    "depth_imbalance_1pct",
    "depth_imbalance_5pct",
    "log_depth_notional_0_2pct_relative_median",
    "depth_imbalance_0_2pct_change",
    "depth_staleness_seconds"
  ],
  "intercept": -0.005308254136511811,
  "l2_penalty": 1.0,
  "model": "combined",
  "sample_scope": "combined_flow_and_depth_complete_case_rows",
  "solver": "deterministic_newton",
  "solver_iterations": 3,
  "standardization_mean": [
    0.0011009696728663254,
    0.19877114861443085,
    0.21061997408935404,
    0.0024667507301998084,
    0.002480643878493652,
    0.014069045764122226,
    0.11021260966046958,
    0.1157787352346318,
    0.03009676972745389,
    0.0006050938943508388,
    16.023714780350346
  ],
  "standardization_scale": [
    0.4049046619226924,
    0.9930751017632351,
    1.2380372180113823,
    0.3038111016310614,
    0.11190035634114838,
    0.19875154767598552,
    0.1266616958237181,
    0.1494697086883779,
    0.24330953198233404,
    0.20638677754198945,
    10.446423088275038
  ],
  "training_count": 73936,
  "training_split": "May",
  "winsor_lower_1_percent": [
    -0.8153831682511433,
    -1.2202250078591428,
    -1.743258184456456,
    -0.6657412086469923,
    -0.2765070704437057,
    -0.5452309786468132,
    -0.19452706823815083,
    -0.18471321190572115,
    -0.5236857585256584,
    -0.5996677055872964,
    0.27070000000000005
  ],
  "winsor_upper_99_percent": [
    0.818245639138178,
    4.905088168610596,
    5.523707061308571,
    0.6697611092252229,
    0.2774573006234561,
    0.5450040584840072,
    0.4017733756694738,
    0.46148941590726933,
    0.9338214321426809,
    0.6058324152655599,
    51.071299999999994
  ]
}
```

## Interpretation limits

- June is validation and July is held-out test; neither month selects, ranks, or tunes the model or thresholds.
- The baseline and gate share exact quote construction, aggressor-touch fills, fees, cap rail, account lifecycle, markouts, and terminal close semantics.
- Full fill-level and cap-breach records remain in each raw JSON fold. Comparison fields are null whenever either variant is rejected.
