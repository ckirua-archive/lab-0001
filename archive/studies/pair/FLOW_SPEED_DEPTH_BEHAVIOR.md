# Flow, Event-Speed, and Aggregate-Depth Behavior Study

## Fixed design

This is a descriptive BTCUSDT/HYPEUSDT study on causal 300-aggTrade footprint rows. A row's features and decision are known at footprint `close[i]`; its forward return interval starts at `close[i]` and ends strictly after *i* at `close[i+h]`. April 2026 is warmup only. May, June, and July are shown separately; nothing here selects a parameter, model, threshold, month, or trading strategy.

**Aggregate-depth limitation:** Binance Vision `bookDepth` is aggregate bid/ask base quantity within percentage bands. It is **not** top-of-book size, an L2 queue or queue position, executable liquidity, or a fill guarantee.

### Fixed bins

- **flow_delta:** normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.
- **relative_trade_speed:** trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.
- **depth_imbalance_0_2pct:** aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.
- **flow_depth_relation:** using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

### Outcomes and uncertainty

close-to-close return from close[i] to close[i+h], in basis points; close[i+h] is strictly after i; up means strictly positive return.

Intervals are deterministic percentile 95% UTC-day cluster-bootstrap intervals (2000 requested replicates per bin; base seed 20260810). Each sampled UTC decision day contributes all of its rows with its sampled multiplicity. An interval is not computed with fewer than two day clusters or zero requested replicates.

## Coverage

| Asset | Shared feature rows | April warmup only | May–July report rows | Other excluded rows |
|---|---:|---:|---:|---:|
| BTC | 558039 | 138480 | 419559 | 0 |
| HYPE | 258633 | 30607 | 228026 | 0 |

## Complete fixed-bin results

### BTC

#### 2026-05 (112203 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48562 | 31 | -0.1951 | [-0.2184, -0.1714] | 46.30% | [45.84%, 46.73%] | computed |
| neutral | 14923 | 31 | -0.0234 | [-0.0549, 0.0109] | 49.60% | [48.80%, 50.43%] | computed |
| positive | 48718 | 31 | 0.1952 | [0.1588, 0.2312] | 53.39% | [52.76%, 54.05%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 21155 | 31 | 0.0066 | [-0.0227, 0.0361] | 50.42% | [49.76%, 51.08%] | computed |
| typical | 63407 | 31 | -0.0129 | [-0.0308, 0.0039] | 49.63% | [49.27%, 49.94%] | computed |
| fast | 27641 | 31 | 0.0131 | [-0.0143, 0.0396] | 49.79% | [49.13%, 50.45%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9435 | 31 | -0.0473 | [-0.0946, 0.0009] | 49.50% | [48.41%, 50.71%] | computed |
| neutral | 87407 | 31 | -0.0058 | [-0.0243, 0.0123] | 49.77% | [49.46%, 50.07%] | computed |
| positive | 10650 | 31 | 0.0336 | [-0.0038, 0.0718] | 49.62% | [48.80%, 50.40%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8485 | 31 | -0.2326 | [-0.2932, -0.1820] | 46.27% | [44.98%, 47.34%] | computed |
| positive_agreement | 9954 | 31 | 0.1916 | [0.1386, 0.2509] | 52.71% | [51.61%, 53.96%] | computed |
| flow_positive_depth_negative | 11253 | 31 | 0.1835 | [0.1274, 0.2334] | 53.41% | [52.23%, 54.50%] | computed |
| flow_negative_depth_positive | 12998 | 31 | -0.1350 | [-0.1754, -0.0965] | 46.96% | [46.14%, 47.70%] | computed |
| neutral_or_one_sided | 64802 | 31 | -0.0129 | [-0.0295, 0.0050] | 49.64% | [49.37%, 49.93%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48562 | 31 | -0.2161 | [-0.2641, -0.1715] | 47.95% | [47.46%, 48.40%] | computed |
| neutral | 14923 | 31 | -0.0173 | [-0.0825, 0.0481] | 49.70% | [48.94%, 50.42%] | computed |
| positive | 48718 | 31 | 0.2014 | [0.1302, 0.2755] | 52.38% | [51.78%, 53.02%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 21155 | 31 | -0.0554 | [-0.1342, 0.0206] | 50.09% | [49.31%, 50.82%] | computed |
| typical | 63407 | 31 | -0.0027 | [-0.0592, 0.0521] | 50.15% | [49.56%, 50.71%] | computed |
| fast | 27641 | 31 | 0.0144 | [-0.0415, 0.0753] | 50.01% | [49.40%, 50.78%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9435 | 31 | -0.2014 | [-0.3429, -0.0633] | 49.18% | [47.62%, 50.69%] | computed |
| neutral | 87407 | 31 | -0.0081 | [-0.0607, 0.0430] | 50.02% | [49.54%, 50.51%] | computed |
| positive | 10650 | 31 | 0.0781 | [-0.0288, 0.1994] | 50.69% | [49.57%, 51.96%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8485 | 31 | -0.3168 | [-0.4363, -0.2144] | 48.00% | [46.74%, 49.06%] | computed |
| positive_agreement | 9954 | 31 | 0.2033 | [0.0828, 0.3342] | 52.13% | [50.94%, 53.31%] | computed |
| flow_positive_depth_negative | 11253 | 31 | 0.1444 | [0.0060, 0.2720] | 51.98% | [50.86%, 52.99%] | computed |
| flow_negative_depth_positive | 12998 | 31 | -0.1606 | [-0.2554, -0.0492] | 48.12% | [47.10%, 49.30%] | computed |
| neutral_or_one_sided | 64802 | 31 | -0.0101 | [-0.0622, 0.0447] | 49.98% | [49.50%, 50.49%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48562 | 31 | -0.2057 | [-0.3296, -0.0860] | 48.68% | [48.16%, 49.25%] | computed |
| neutral | 14923 | 31 | -0.0547 | [-0.2188, 0.1028] | 49.71% | [48.58%, 50.81%] | computed |
| positive | 48718 | 31 | 0.1572 | [-0.0154, 0.3367] | 50.87% | [50.07%, 51.74%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 112203 | 0 | 112203 | 0 | 112203 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 21155 | 31 | -0.1894 | [-0.4591, 0.0839] | 49.53% | [48.38%, 50.80%] | computed |
| typical | 63407 | 31 | 0.0247 | [-0.1455, 0.2033] | 49.89% | [49.03%, 50.76%] | computed |
| fast | 27641 | 31 | -0.0253 | [-0.2000, 0.1782] | 49.67% | [48.76%, 50.68%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9435 | 31 | -0.7138 | [-1.2120, -0.3037] | 46.98% | [44.33%, 49.35%] | computed |
| neutral | 87407 | 31 | -0.0244 | [-0.1925, 0.1408] | 49.79% | [49.00%, 50.55%] | computed |
| positive | 10650 | 31 | 0.3827 | [0.0149, 0.7535] | 51.59% | [49.54%, 53.50%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112203 | 107492 | 4711 | 112203 | 0 | 107492 | 0 | 4711 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8485 | 31 | -0.5358 | [-0.8082, -0.3304] | 47.51% | [46.15%, 48.54%] | computed |
| positive_agreement | 9954 | 31 | 0.2975 | [-0.0123, 0.6559] | 51.63% | [49.87%, 53.52%] | computed |
| flow_positive_depth_negative | 11253 | 31 | 0.0493 | [-0.3316, 0.3743] | 49.98% | [47.90%, 51.88%] | computed |
| flow_negative_depth_positive | 12998 | 31 | -0.1018 | [-0.3585, 0.1794] | 48.82% | [47.36%, 50.51%] | computed |
| neutral_or_one_sided | 64802 | 31 | -0.0376 | [-0.2000, 0.1244] | 49.86% | [49.04%, 50.67%] | computed |

#### 2026-06 (193832 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 82911 | 30 | -0.2210 | [-0.2436, -0.1972] | 46.85% | [46.51%, 47.23%] | computed |
| neutral | 27489 | 30 | -0.0027 | [-0.0349, 0.0300] | 49.55% | [49.00%, 50.13%] | computed |
| positive | 83432 | 30 | 0.1944 | [0.1680, 0.2187] | 52.61% | [52.21%, 52.98%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 29679 | 30 | -0.0076 | [-0.0513, 0.0405] | 49.82% | [49.24%, 50.46%] | computed |
| typical | 121888 | 30 | -0.0279 | [-0.0458, -0.0084] | 49.58% | [49.29%, 49.87%] | computed |
| fast | 42265 | 30 | 0.0341 | [-0.0042, 0.0675] | 50.03% | [49.47%, 50.57%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 13049 | 30 | -0.0653 | [-0.1210, -0.0035] | 49.57% | [48.83%, 50.40%] | computed |
| neutral | 159420 | 30 | -0.0094 | [-0.0232, 0.0042] | 49.77% | [49.56%, 50.01%] | computed |
| positive | 20493 | 30 | 0.0057 | [-0.0265, 0.0425] | 49.29% | [48.55%, 50.04%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 13288 | 30 | -0.3158 | [-0.3647, -0.2669] | 46.14% | [45.38%, 46.90%] | computed |
| positive_agreement | 18896 | 30 | 0.2195 | [0.1760, 0.2727] | 52.60% | [51.92%, 53.43%] | computed |
| flow_positive_depth_negative | 19809 | 30 | 0.1675 | [0.1240, 0.2096] | 52.27% | [51.67%, 52.84%] | computed |
| flow_negative_depth_positive | 26201 | 30 | -0.1371 | [-0.1754, -0.0921] | 47.52% | [46.93%, 48.21%] | computed |
| neutral_or_one_sided | 114768 | 30 | -0.0167 | [-0.0331, -0.0025] | 49.69% | [49.48%, 49.92%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 82911 | 30 | -0.2575 | [-0.3149, -0.1952] | 47.72% | [47.21%, 48.29%] | computed |
| neutral | 27489 | 30 | -0.0218 | [-0.0962, 0.0596] | 49.44% | [48.78%, 50.14%] | computed |
| positive | 83432 | 30 | 0.1852 | [0.1152, 0.2500] | 51.15% | [50.61%, 51.74%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 29679 | 30 | 0.0126 | [-0.0681, 0.0957] | 50.44% | [49.68%, 51.12%] | computed |
| typical | 121888 | 30 | -0.0666 | [-0.1225, -0.0088] | 49.20% | [48.70%, 49.75%] | computed |
| fast | 42265 | 30 | 0.0294 | [-0.0489, 0.1013] | 49.42% | [48.76%, 50.05%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 13049 | 30 | -0.2265 | [-0.3773, -0.0839] | 48.58% | [47.37%, 49.84%] | computed |
| neutral | 159420 | 30 | -0.0226 | [-0.0627, 0.0194] | 49.61% | [49.28%, 49.98%] | computed |
| positive | 20493 | 30 | -0.0057 | [-0.1096, 0.1027] | 48.61% | [47.65%, 49.76%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 13288 | 30 | -0.4442 | [-0.5742, -0.3131] | 46.90% | [45.79%, 48.03%] | computed |
| positive_agreement | 18896 | 30 | 0.2330 | [0.1372, 0.3414] | 50.62% | [49.82%, 51.53%] | computed |
| flow_positive_depth_negative | 19809 | 30 | 0.0927 | [-0.0349, 0.2106] | 51.01% | [50.01%, 51.94%] | computed |
| flow_negative_depth_positive | 26201 | 30 | -0.1288 | [-0.2326, -0.0185] | 48.04% | [47.25%, 48.95%] | computed |
| neutral_or_one_sided | 114768 | 30 | -0.0317 | [-0.0701, 0.0105] | 49.59% | [49.25%, 49.96%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 82911 | 30 | -0.3417 | [-0.4909, -0.1739] | 47.65% | [46.85%, 48.60%] | computed |
| neutral | 27489 | 30 | -0.0961 | [-0.2464, 0.0842] | 48.84% | [47.93%, 49.92%] | computed |
| positive | 83432 | 30 | 0.1116 | [-0.0226, 0.2522] | 50.10% | [49.51%, 50.70%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 193832 | 0 | 193832 | 0 | 193832 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 29679 | 30 | -0.0111 | [-0.2207, 0.2032] | 49.36% | [48.63%, 50.11%] | computed |
| typical | 121888 | 30 | -0.2052 | [-0.3609, -0.0500] | 48.62% | [47.88%, 49.49%] | computed |
| fast | 42265 | 30 | 0.0870 | [-0.0916, 0.2726] | 49.25% | [48.50%, 50.03%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 13049 | 30 | -0.9160 | [-1.3218, -0.5426] | 46.36% | [44.65%, 47.91%] | computed |
| neutral | 159420 | 30 | -0.0589 | [-0.1873, 0.0748] | 49.17% | [48.61%, 49.79%] | computed |
| positive | 20493 | 30 | -0.0028 | [-0.2607, 0.3073] | 48.21% | [46.99%, 49.88%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 193832 | 192962 | 870 | 193832 | 0 | 192962 | 0 | 870 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 13288 | 30 | -0.8442 | [-1.1849, -0.5180] | 46.36% | [44.71%, 47.96%] | computed |
| positive_agreement | 18896 | 30 | 0.2161 | [-0.0854, 0.4795] | 49.62% | [48.24%, 50.87%] | computed |
| flow_positive_depth_negative | 19809 | 30 | -0.1283 | [-0.4175, 0.1382] | 49.14% | [47.96%, 50.15%] | computed |
| flow_negative_depth_positive | 26201 | 30 | -0.0664 | [-0.2759, 0.1775] | 47.63% | [46.51%, 48.99%] | computed |
| neutral_or_one_sided | 114768 | 30 | -0.0870 | [-0.2153, 0.0620] | 49.29% | [48.66%, 50.04%] | computed |

#### 2026-07 (113524 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113523 | 1 | 113523 | 1 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48616 | 31 | -0.1948 | [-0.2137, -0.1736] | 47.00% | [46.55%, 47.44%] | computed |
| neutral | 15737 | 31 | -0.0103 | [-0.0561, 0.0352] | 49.66% | [48.80%, 50.45%] | computed |
| positive | 49170 | 31 | 0.2110 | [0.1815, 0.2401] | 53.11% | [52.65%, 53.59%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113523 | 1 | 113523 | 1 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 18205 | 31 | -0.0144 | [-0.0564, 0.0313] | 49.67% | [48.99%, 50.38%] | computed |
| typical | 69999 | 31 | 0.0125 | [-0.0062, 0.0311] | 50.10% | [49.76%, 50.41%] | computed |
| fast | 25319 | 31 | 0.0050 | [-0.0234, 0.0323] | 50.04% | [49.46%, 50.65%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113523 | 1 | 113507 | 1 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9025 | 31 | -0.0202 | [-0.0897, 0.0385] | 50.13% | [49.06%, 51.19%] | computed |
| neutral | 94345 | 31 | 0.0068 | [-0.0112, 0.0265] | 50.04% | [49.75%, 50.33%] | computed |
| positive | 10137 | 31 | 0.0265 | [-0.0149, 0.0718] | 49.63% | [48.78%, 50.58%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113523 | 1 | 113507 | 1 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8892 | 31 | -0.2920 | [-0.3385, -0.2474] | 46.28% | [45.53%, 47.04%] | computed |
| positive_agreement | 9323 | 31 | 0.2713 | [0.2113, 0.3326] | 53.08% | [52.07%, 54.25%] | computed |
| flow_positive_depth_negative | 12270 | 31 | 0.1905 | [0.1058, 0.2738] | 53.35% | [52.29%, 54.34%] | computed |
| flow_negative_depth_positive | 12598 | 31 | -0.1224 | [-0.1592, -0.0801] | 47.62% | [47.02%, 48.26%] | computed |
| neutral_or_one_sided | 70424 | 31 | -0.0001 | [-0.0187, 0.0200] | 49.92% | [49.58%, 50.25%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113521 | 3 | 113521 | 3 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48615 | 31 | -0.1433 | [-0.1953, -0.0937] | 48.29% | [47.81%, 48.75%] | computed |
| neutral | 15736 | 31 | -0.0123 | [-0.1127, 0.0872] | 50.52% | [49.45%, 51.55%] | computed |
| positive | 49170 | 31 | 0.1908 | [0.1197, 0.2604] | 51.33% | [50.72%, 51.96%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113521 | 3 | 113521 | 3 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 18205 | 31 | 0.0002 | [-0.1097, 0.1103] | 49.64% | [48.53%, 50.61%] | computed |
| typical | 69997 | 31 | 0.0391 | [-0.0186, 0.0938] | 50.13% | [49.65%, 50.62%] | computed |
| fast | 25319 | 31 | -0.0205 | [-0.0897, 0.0439] | 49.51% | [48.78%, 50.11%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113521 | 3 | 113505 | 3 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9025 | 31 | -0.0427 | [-0.2463, 0.1193] | 49.45% | [47.95%, 50.68%] | computed |
| neutral | 94343 | 31 | 0.0188 | [-0.0313, 0.0712] | 49.96% | [49.52%, 50.38%] | computed |
| positive | 10137 | 31 | 0.0778 | [-0.0430, 0.2130] | 49.90% | [48.70%, 51.45%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113521 | 3 | 113505 | 3 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8891 | 31 | -0.2613 | [-0.4059, -0.1501] | 47.71% | [46.63%, 48.66%] | computed |
| positive_agreement | 9323 | 31 | 0.3164 | [0.1947, 0.4422] | 51.81% | [50.55%, 53.10%] | computed |
| flow_positive_depth_negative | 12270 | 31 | 0.1591 | [-0.0303, 0.3316] | 51.45% | [49.98%, 52.87%] | computed |
| flow_negative_depth_positive | 12598 | 31 | -0.0383 | [-0.1506, 0.0734] | 48.99% | [47.98%, 50.08%] | computed |
| neutral_or_one_sided | 70423 | 31 | 0.0012 | [-0.0488, 0.0565] | 49.84% | [49.36%, 50.34%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113514 | 10 | 113514 | 10 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 48610 | 31 | -0.0912 | [-0.2511, 0.0661] | 49.12% | [48.30%, 49.93%] | computed |
| neutral | 15734 | 31 | 0.0616 | [-0.2096, 0.3091] | 49.71% | [48.31%, 51.05%] | computed |
| positive | 49170 | 31 | 0.2212 | [0.0526, 0.3890] | 50.70% | [50.01%, 51.38%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113524 | 0 | 113514 | 10 | 113514 | 10 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 18205 | 31 | -0.0640 | [-0.4159, 0.2681] | 49.09% | [47.61%, 50.60%] | computed |
| typical | 69992 | 31 | 0.1264 | [-0.0517, 0.2882] | 50.14% | [49.36%, 50.84%] | computed |
| fast | 25317 | 31 | -0.0106 | [-0.2211, 0.1786] | 49.76% | [48.75%, 50.66%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113514 | 10 | 113498 | 10 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 9025 | 31 | -0.2410 | [-0.9024, 0.2701] | 48.31% | [45.29%, 50.96%] | computed |
| neutral | 94336 | 31 | 0.0648 | [-0.1054, 0.2343] | 49.93% | [49.14%, 50.69%] | computed |
| positive | 10137 | 31 | 0.3398 | [-0.0169, 0.7747] | 50.87% | [48.88%, 53.40%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 113524 | 113508 | 16 | 113514 | 10 | 113498 | 10 | 16 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8890 | 31 | -0.3245 | [-0.6573, -0.0083] | 48.20% | [46.53%, 49.71%] | computed |
| positive_agreement | 9323 | 31 | 0.4789 | [0.2179, 0.7733] | 51.53% | [50.18%, 53.07%] | computed |
| flow_positive_depth_negative | 12270 | 31 | 0.0461 | [-0.4122, 0.4681] | 49.89% | [48.11%, 51.52%] | computed |
| flow_negative_depth_positive | 12598 | 31 | 0.1478 | [-0.1296, 0.4560] | 50.46% | [49.15%, 52.09%] | computed |
| neutral_or_one_sided | 70417 | 31 | 0.0480 | [-0.1457, 0.2405] | 49.78% | [48.84%, 50.69%] | computed |

### HYPE

#### 2026-05 (77399 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 32085 | 31 | -0.0236 | [-0.1331, 0.0953] | 48.71% | [48.09%, 49.39%] | computed |
| neutral | 12954 | 31 | 0.0505 | [-0.1053, 0.2058] | 50.13% | [49.31%, 51.20%] | computed |
| positive | 32360 | 31 | 0.2000 | [0.1004, 0.3047] | 50.95% | [50.42%, 51.59%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 8483 | 31 | 0.0326 | [-0.2338, 0.3078] | 49.64% | [48.64%, 50.69%] | computed |
| typical | 53316 | 31 | 0.0887 | [-0.0045, 0.1790] | 50.05% | [49.67%, 50.45%] | computed |
| fast | 15600 | 31 | 0.0875 | [-0.0695, 0.2495] | 49.44% | [48.59%, 50.34%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 8956 | 31 | 0.1219 | [-0.1488, 0.3717] | 51.04% | [49.94%, 52.11%] | computed |
| neutral | 53298 | 31 | 0.0687 | [-0.0025, 0.1416] | 49.80% | [49.40%, 50.25%] | computed |
| positive | 11683 | 31 | 0.0769 | [-0.0644, 0.2620] | 49.29% | [48.38%, 50.37%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 6514 | 31 | 0.0329 | [-0.1676, 0.2310] | 49.71% | [48.96%, 50.53%] | computed |
| positive_agreement | 7986 | 31 | 0.1834 | [-0.0705, 0.4578] | 50.44% | [49.23%, 51.97%] | computed |
| flow_positive_depth_negative | 9437 | 31 | 0.2429 | [0.0442, 0.4275] | 51.74% | [50.98%, 52.56%] | computed |
| flow_negative_depth_positive | 11180 | 31 | -0.0977 | [-0.2648, 0.0948] | 47.96% | [47.04%, 48.87%] | computed |
| neutral_or_one_sided | 38820 | 31 | 0.0714 | [-0.0265, 0.1627] | 49.87% | [49.42%, 50.39%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 32085 | 31 | 0.2669 | [-0.0139, 0.5619] | 49.60% | [48.74%, 50.44%] | computed |
| neutral | 12954 | 31 | 0.1849 | [-0.1818, 0.5862] | 50.30% | [49.45%, 51.26%] | computed |
| positive | 32360 | 31 | 0.2514 | [-0.0083, 0.4934] | 51.33% | [50.65%, 52.14%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 8483 | 31 | 0.2809 | [-0.3215, 0.8539] | 50.55% | [49.04%, 52.02%] | computed |
| typical | 53316 | 31 | 0.2397 | [-0.0256, 0.5055] | 50.63% | [50.04%, 51.25%] | computed |
| fast | 15600 | 31 | 0.2519 | [-0.1379, 0.6414] | 49.76% | [48.71%, 50.90%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 8956 | 31 | 0.1570 | [-0.5347, 0.8489] | 51.38% | [49.92%, 53.00%] | computed |
| neutral | 53298 | 31 | 0.1937 | [-0.0528, 0.4272] | 50.37% | [49.72%, 51.07%] | computed |
| positive | 11683 | 31 | 0.3734 | [0.0379, 0.7300] | 49.89% | [48.80%, 50.92%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 6514 | 31 | 0.3893 | [-0.1214, 0.9366] | 51.04% | [49.81%, 52.43%] | computed |
| positive_agreement | 7986 | 31 | 0.2911 | [-0.1781, 0.8694] | 50.58% | [49.18%, 51.97%] | computed |
| flow_positive_depth_negative | 9437 | 31 | 0.2729 | [-0.2477, 0.8261] | 51.92% | [50.69%, 53.24%] | computed |
| flow_negative_depth_positive | 11180 | 31 | 0.2181 | [-0.1064, 0.6112] | 49.06% | [48.15%, 50.00%] | computed |
| neutral_or_one_sided | 38820 | 31 | 0.1602 | [-0.0931, 0.3922] | 50.30% | [49.65%, 50.97%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 32085 | 31 | 1.3837 | [0.5444, 2.1820] | 51.24% | [50.00%, 52.37%] | computed |
| neutral | 12954 | 31 | 0.5328 | [-0.2252, 1.1980] | 50.60% | [49.55%, 51.63%] | computed |
| positive | 32360 | 31 | 0.3804 | [-0.3610, 1.1655] | 51.19% | [50.17%, 52.21%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 77399 | 0 | 77399 | 0 | 77399 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 8483 | 31 | 0.5122 | [-0.7305, 1.8271] | 50.38% | [48.74%, 52.07%] | computed |
| typical | 53316 | 31 | 0.7549 | [-0.1953, 1.5833] | 51.00% | [49.75%, 52.14%] | computed |
| fast | 15600 | 31 | 1.2190 | [0.3992, 2.1051] | 51.87% | [50.67%, 53.03%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 8956 | 31 | 0.8294 | [-0.9240, 2.5612] | 51.49% | [49.50%, 53.47%] | computed |
| neutral | 53298 | 31 | 0.4370 | [-0.3307, 1.2705] | 50.67% | [49.63%, 51.79%] | computed |
| positive | 11683 | 31 | 2.1489 | [0.9590, 3.2032] | 52.28% | [50.52%, 53.78%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 77399 | 73937 | 3462 | 77399 | 0 | 73937 | 0 | 3462 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 6514 | 31 | 1.6638 | [0.3032, 2.9487] | 51.89% | [50.11%, 53.63%] | computed |
| positive_agreement | 7986 | 31 | 0.9267 | [-0.1513, 2.0447] | 51.05% | [49.06%, 52.91%] | computed |
| flow_positive_depth_negative | 9437 | 31 | 0.6829 | [-0.7756, 2.1836] | 52.01% | [50.45%, 53.53%] | computed |
| flow_negative_depth_positive | 11180 | 31 | 1.8379 | [1.0242, 2.6004] | 51.38% | [49.95%, 52.62%] | computed |
| neutral_or_one_sided | 38820 | 31 | 0.2729 | [-0.4305, 0.9592] | 50.54% | [49.53%, 51.51%] | computed |

#### 2026-06 (105024 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 44230 | 30 | -0.0620 | [-0.1527, 0.0377] | 48.84% | [48.31%, 49.40%] | computed |
| neutral | 16424 | 30 | -0.0285 | [-0.1755, 0.1128] | 49.79% | [49.15%, 50.43%] | computed |
| positive | 44370 | 30 | 0.0624 | [-0.0288, 0.1501] | 50.94% | [50.53%, 51.31%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 7917 | 30 | -0.0110 | [-0.2580, 0.1994] | 50.59% | [49.46%, 51.60%] | computed |
| typical | 78397 | 30 | -0.0647 | [-0.1497, 0.0241] | 49.72% | [49.34%, 50.13%] | computed |
| fast | 18710 | 30 | 0.2523 | [0.1262, 0.3730] | 50.24% | [49.72%, 50.80%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 11807 | 30 | -0.1530 | [-0.3562, 0.0643] | 50.33% | [49.39%, 51.42%] | computed |
| neutral | 72429 | 30 | 0.0119 | [-0.0690, 0.0928] | 49.90% | [49.58%, 50.22%] | computed |
| positive | 20142 | 30 | 0.0238 | [-0.1685, 0.2207] | 49.53% | [48.45%, 50.59%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8106 | 30 | -0.2962 | [-0.5055, -0.0969] | 48.46% | [47.56%, 49.40%] | computed |
| positive_agreement | 13061 | 30 | 0.1885 | [-0.0058, 0.3848] | 51.19% | [50.17%, 52.19%] | computed |
| flow_positive_depth_negative | 12578 | 30 | 0.0580 | [-0.0922, 0.2097] | 51.14% | [50.26%, 51.94%] | computed |
| flow_negative_depth_positive | 18697 | 30 | -0.0011 | [-0.1949, 0.2124] | 49.10% | [48.17%, 50.17%] | computed |
| neutral_or_one_sided | 51936 | 30 | -0.0238 | [-0.0961, 0.0418] | 49.74% | [49.40%, 50.10%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 44230 | 30 | -0.0617 | [-0.3276, 0.2340] | 48.89% | [48.22%, 49.67%] | computed |
| neutral | 16424 | 30 | -0.1187 | [-0.4164, 0.1558] | 49.63% | [48.86%, 50.47%] | computed |
| positive | 44370 | 30 | 0.0764 | [-0.1705, 0.2963] | 50.61% | [50.04%, 51.15%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 7917 | 30 | 0.0875 | [-0.4358, 0.6283] | 50.11% | [48.72%, 51.44%] | computed |
| typical | 78397 | 30 | -0.1621 | [-0.3634, 0.0488] | 49.39% | [48.94%, 49.83%] | computed |
| fast | 18710 | 30 | 0.5734 | [0.3032, 0.8414] | 51.03% | [50.26%, 51.83%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 11807 | 30 | -0.2902 | [-0.8476, 0.2286] | 50.19% | [48.82%, 51.60%] | computed |
| neutral | 72429 | 30 | 0.0101 | [-0.1964, 0.2071] | 49.73% | [49.27%, 50.16%] | computed |
| positive | 20142 | 30 | 0.0789 | [-0.3968, 0.5221] | 49.43% | [48.28%, 50.53%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8106 | 30 | -0.3267 | [-0.7178, 0.1431] | 48.79% | [47.78%, 50.06%] | computed |
| positive_agreement | 13061 | 30 | 0.2606 | [-0.1673, 0.7131] | 50.98% | [49.88%, 52.07%] | computed |
| flow_positive_depth_negative | 12578 | 30 | -0.0251 | [-0.4500, 0.3698] | 50.95% | [49.83%, 51.97%] | computed |
| flow_negative_depth_positive | 18697 | 30 | -0.0024 | [-0.4764, 0.4577] | 48.69% | [47.49%, 49.91%] | computed |
| neutral_or_one_sided | 51936 | 30 | -0.0289 | [-0.1962, 0.1477] | 49.64% | [49.18%, 50.12%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 44230 | 30 | -0.0675 | [-0.6606, 0.5758] | 49.27% | [48.59%, 50.03%] | computed |
| neutral | 16424 | 30 | -0.3068 | [-1.0835, 0.4618] | 49.48% | [48.40%, 50.55%] | computed |
| positive | 44370 | 30 | 0.0807 | [-0.5833, 0.7717] | 50.42% | [49.54%, 51.40%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 105024 | 0 | 105024 | 0 | 105024 | 0 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 7917 | 30 | 0.0936 | [-1.3043, 1.4743] | 50.04% | [48.08%, 51.89%] | computed |
| typical | 78397 | 30 | -0.4062 | [-1.0354, 0.2830] | 49.31% | [48.56%, 50.13%] | computed |
| fast | 18710 | 30 | 1.4246 | [0.5365, 2.2455] | 51.70% | [50.35%, 53.02%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 11807 | 30 | -0.5646 | [-1.9574, 0.6497] | 50.00% | [47.97%, 52.08%] | computed |
| neutral | 72429 | 30 | -0.0346 | [-0.6979, 0.6529] | 49.78% | [48.94%, 50.66%] | computed |
| positive | 20142 | 30 | 0.2671 | [-0.8898, 1.3188] | 49.72% | [48.41%, 51.08%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 105024 | 104378 | 646 | 105024 | 0 | 104378 | 0 | 646 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 8106 | 30 | -0.2768 | [-1.3555, 1.0733] | 49.21% | [47.67%, 51.26%] | computed |
| positive_agreement | 13061 | 30 | 0.3028 | [-0.5746, 1.2881] | 50.42% | [49.37%, 51.51%] | computed |
| flow_positive_depth_negative | 12578 | 30 | -0.2119 | [-1.3522, 1.1388] | 50.44% | [48.76%, 52.24%] | computed |
| flow_negative_depth_positive | 18697 | 30 | -0.1350 | [-0.9166, 0.7208] | 48.95% | [47.87%, 50.16%] | computed |
| neutral_or_one_sided | 51936 | 30 | -0.0061 | [-0.6873, 0.6846] | 49.87% | [49.00%, 50.79%] | computed |

#### 2026-07 (45603 candidate rows)

##### Forward horizon: 1 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45602 | 1 | 45602 | 1 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 18947 | 31 | -0.0893 | [-0.2211, 0.0457] | 48.20% | [47.56%, 48.88%] | computed |
| neutral | 7903 | 31 | -0.0645 | [-0.2643, 0.1266] | 49.45% | [48.32%, 50.65%] | computed |
| positive | 18752 | 31 | 0.0134 | [-0.0777, 0.1182] | 50.11% | [49.52%, 50.74%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45602 | 1 | 45602 | 1 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 3445 | 31 | -0.0296 | [-0.3180, 0.2310] | 49.40% | [47.61%, 51.06%] | computed |
| typical | 34595 | 31 | -0.0936 | [-0.1841, 0.0007] | 48.91% | [48.27%, 49.55%] | computed |
| fast | 7562 | 31 | 0.1841 | [0.0176, 0.3566] | 50.46% | [49.42%, 51.52%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45602 | 1 | 45595 | 1 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 3153 | 31 | 0.0059 | [-0.2955, 0.3183] | 50.21% | [48.24%, 52.14%] | computed |
| neutral | 36022 | 31 | -0.0816 | [-0.1490, -0.0106] | 49.04% | [48.58%, 49.52%] | computed |
| positive | 6420 | 31 | 0.1503 | [-0.0887, 0.4026] | 49.66% | [48.40%, 51.00%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45602 | 1 | 45595 | 1 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 2789 | 31 | -0.1424 | [-0.4596, 0.2083] | 47.83% | [46.15%, 49.55%] | computed |
| positive_agreement | 4994 | 31 | 0.0569 | [-0.2044, 0.3300] | 49.88% | [48.54%, 51.32%] | computed |
| flow_positive_depth_negative | 4173 | 31 | -0.0136 | [-0.3570, 0.3595] | 50.95% | [49.34%, 52.72%] | computed |
| flow_negative_depth_positive | 7351 | 31 | 0.0547 | [-0.1439, 0.2460] | 48.88% | [47.73%, 49.98%] | computed |
| neutral_or_one_sided | 26288 | 31 | -0.0833 | [-0.1879, 0.0121] | 49.04% | [48.36%, 49.72%] | computed |

##### Forward horizon: 3 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45600 | 3 | 45600 | 3 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 18947 | 31 | -0.0866 | [-0.4398, 0.2854] | 49.06% | [47.98%, 50.06%] | computed |
| neutral | 7902 | 31 | -0.3115 | [-0.6937, 0.0871] | 48.84% | [47.71%, 50.06%] | computed |
| positive | 18751 | 31 | -0.0919 | [-0.3202, 0.1187] | 49.46% | [48.88%, 50.09%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45600 | 3 | 45600 | 3 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 3443 | 31 | -0.0251 | [-0.5970, 0.5907] | 49.81% | [48.12%, 51.57%] | computed |
| typical | 34595 | 31 | -0.1881 | [-0.4746, 0.0977] | 49.05% | [48.36%, 49.80%] | computed |
| fast | 7562 | 31 | 0.1015 | [-0.3478, 0.5617] | 49.52% | [48.06%, 50.98%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45600 | 3 | 45593 | 3 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 3152 | 31 | -0.0049 | [-0.7328, 0.7243] | 50.70% | [48.62%, 52.76%] | computed |
| neutral | 36021 | 31 | -0.1769 | [-0.4109, 0.0707] | 49.14% | [48.54%, 49.76%] | computed |
| positive | 6420 | 31 | 0.0910 | [-0.4973, 0.6095] | 48.71% | [47.09%, 50.31%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45600 | 3 | 45593 | 3 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 2789 | 31 | -0.0333 | [-0.7495, 0.8214] | 49.52% | [47.47%, 51.66%] | computed |
| positive_agreement | 4994 | 31 | 0.1038 | [-0.4914, 0.7015] | 48.60% | [46.74%, 50.32%] | computed |
| flow_positive_depth_negative | 4172 | 31 | -0.2190 | [-0.7842, 0.4716] | 50.29% | [49.09%, 51.78%] | computed |
| flow_negative_depth_positive | 7351 | 31 | -0.0323 | [-0.4636, 0.4551] | 48.69% | [47.33%, 50.21%] | computed |
| neutral_or_one_sided | 26287 | 31 | -0.1932 | [-0.4484, 0.0690] | 49.23% | [48.57%, 49.88%] | computed |

##### Forward horizon: 10 footprints

**flow_delta** — normalized notional delta: negative < -0.1; neutral [-0.1, 0.1]; positive > 0.1.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45593 | 10 | 45593 | 10 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 18943 | 31 | -0.1482 | [-1.2122, 0.9060] | 49.11% | [47.60%, 50.69%] | computed |
| neutral | 7902 | 31 | -0.2899 | [-1.2715, 0.6948] | 48.97% | [47.33%, 50.57%] | computed |
| positive | 18748 | 31 | -0.7600 | [-1.5493, -0.0057] | 48.72% | [47.50%, 49.97%] | computed |

**relative_trade_speed** — trade speed / strictly-prior trailing-300-footprint median: slow < 0.5; typical [0.5, 2]; fast > 2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45603 | 0 | 45593 | 10 | 45593 | 10 | 0 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| slow | 3437 | 31 | 0.1438 | [-1.7804, 2.0829] | 49.90% | [47.08%, 52.94%] | computed |
| typical | 34594 | 31 | -0.6278 | [-1.5730, 0.2507] | 48.56% | [47.13%, 49.86%] | computed |
| fast | 7562 | 31 | 0.2479 | [-1.0599, 1.5610] | 50.16% | [48.43%, 51.95%] | computed |

**depth_imbalance_0_2pct** — aggregate base-depth imbalance at 0.2%: negative < -0.2; neutral [-0.2, 0.2]; positive > 0.2.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45593 | 10 | 45586 | 10 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative | 3152 | 31 | 0.3705 | [-1.8332, 2.2841] | 50.86% | [47.28%, 54.18%] | computed |
| neutral | 36017 | 31 | -0.5109 | [-1.3658, 0.3578] | 48.82% | [47.60%, 50.09%] | computed |
| positive | 6417 | 31 | -0.3256 | [-1.8088, 1.1671] | 48.51% | [46.44%, 50.74%] | computed |

**flow_depth_relation** — using ±0.1 signs for both normalized flow delta and 0.2% aggregate-depth imbalance: same-sign positive/negative agreement, the two directional disagreements, otherwise neutral or one-sided.

| Candidate | Feature available | Feature missing | Target observable | Target censored | Complete case | Available but censored | Observable but feature missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 45603 | 45596 | 7 | 45593 | 10 | 45586 | 10 | 7 |

| Fixed bin | Denominator | UTC days | Mean forward bps | Day-bootstrap 95% interval | Up rate | Day-bootstrap 95% interval | Bootstrap status |
|---|---:|---:|---:|---:|---:|---:|---|
| negative_agreement | 2789 | 31 | -0.3396 | [-2.0863, 1.5475] | 48.48% | [45.48%, 51.53%] | computed |
| positive_agreement | 4991 | 31 | -0.8975 | [-2.2451, 0.5235] | 48.07% | [45.74%, 50.48%] | computed |
| flow_positive_depth_negative | 4172 | 31 | 0.4167 | [-1.0686, 1.9133] | 50.31% | [47.82%, 52.58%] | computed |
| flow_negative_depth_positive | 7348 | 31 | 0.2785 | [-1.1149, 1.6149] | 49.46% | [47.53%, 51.36%] | computed |
| neutral_or_one_sided | 26286 | 31 | -0.6726 | [-1.5572, 0.1527] | 48.76% | [47.54%, 49.94%] | computed |

## Denominators, censoring, and missingness

- **candidate_rows:** shared causal feature rows whose close[i] UTC month is the displayed cohort.
- **feature_available_rows:** candidate rows with every feature required for that bin family finite.
- **target_observable_rows:** candidate rows with close[i+h] available for the displayed horizon.
- **target_censored_rows:** candidate rows lacking close[i+h] at the data boundary.
- **complete_case_rows:** rows with both the bin-family feature(s) and the return from close[i] to close[i+h].
- **bin_denominator:** complete-case rows assigned to the displayed fixed bin.
- **up_rate:** strictly positive forward returns divided by the bin denominator; zero returns are not up.

## Interpretation limits

- This is a descriptive conditional-behavior study, not a parameter search, model comparison, trading strategy, quote/fill simulation, or causal intervention estimate.
- Binance Vision bookDepth fields are aggregate bid/ask base depth within percentage bands. They are not top-of-book size, L2 queue position or size, executable liquidity, or a fill guarantee.
- Latest-prior depth can be stale; staleness is part of the shared causal feature row, while this predeclared report bins only the specified 0.2% aggregate-depth imbalance.
- Overlapping forward horizons create dependent observations. Intervals resample complete UTC days rather than treating footprint rows as independent, but do not remove dependence across adjacent days or establish causality.
- A missing required feature is excluded only from that family's complete-case denominator. An unavailable close[i+h] is reported as target censoring and excluded for that horizon.
- May, June, and July results remain separate; no reported result is used to select or rank bins, thresholds, models, or months.
