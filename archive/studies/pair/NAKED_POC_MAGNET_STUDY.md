# Naked-POC Magnet Study

## Scope

Fixed descriptive BTC/HYPE research on 300-aggTrade footprints. May, June, and July 2026 are pre-specified creation cohorts; April supplies warmup. This is **not** a strategy, fill, queue, PnL, or deployability study.

## Lifecycle and denominators

A completed footprint creates one active POC at its exact price tick unless that tick is already active. A strictly later footprint touches it when `low <= level <= high`, then retires it. Mirrored controls use the same creation event and equal tick distance on the other side of the creation close.

At each horizon, the eligible denominator contains events touched by then plus untouched events with at least that much followup. Earlier untouched end-of-data censors are excluded from the complete-case rate; matched effects use only events for which both outcomes are known. Kaplan–Meier survival uses all events until touch or censoring. Touched-only medians state their observed-touch denominator; KM medians include censoring.

Overlapping levels and events are not treated as independent confidence evidence. Percentile uncertainty resamples UTC creation days and applies only to the matched complete-case hit-rate difference shown beside it, not the separately displayed Kaplan–Meier difference. Wherever a reported group contains both assets, their same-day events remain in the same cluster.

## Overall results

### All fixed cohorts

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 647583 | -7.7% | [-8.0%, -7.3%] |
| 3 | 647580 | -5.5% | [-5.8%, -5.2%] |
| 10 | 647575 | -3.3% | [-3.5%, -3.0%] |
| 30 | 647563 | -1.9% | [-2.1%, -1.8%] |
| 100 | 647546 | -1.1% | [-1.2%, -1.0%] |
| 300 | 647524 | -0.6% | [-0.7%, -0.5%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 48.9% | 56.5% | -7.7% |
| 3 | 66.6% | 72.1% | -5.5% |
| 10 | 80.7% | 84.0% | -3.3% |
| 30 | 88.8% | 90.7% | -1.9% |
| 100 | 93.9% | 94.9% | -1.1% |
| 300 | 96.5% | 97.1% | -0.6% |

Created events: **647585**. Observed POC touches: **646045**; right-censored: **1540**; KM median: **2** bars. Mirror KM median: **1** bars.

## Asset breakdown

### BTC

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 419558 | -11.3% | [-11.6%, -10.9%] |
| 3 | 419557 | -8.1% | [-8.4%, -7.8%] |
| 10 | 419553 | -4.8% | [-5.0%, -4.6%] |
| 30 | 419543 | -2.8% | [-2.9%, -2.6%] |
| 100 | 419539 | -1.5% | [-1.6%, -1.4%] |
| 300 | 419530 | -0.9% | [-1.0%, -0.8%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 43.2% | 54.4% | -11.3% |
| 3 | 62.5% | 70.6% | -8.1% |
| 10 | 78.2% | 83.0% | -4.8% |
| 30 | 87.3% | 90.1% | -2.8% |
| 100 | 93.1% | 94.6% | -1.5% |
| 300 | 96.0% | 96.9% | -0.9% |

Created events: **419559**. Observed POC touches: **418426**; right-censored: **1133**; KM median: **2** bars. Mirror KM median: **1** bars.

### HYPE

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 228025 | -1.0% | [-1.3%, -0.7%] |
| 3 | 228023 | -0.8% | [-1.2%, -0.5%] |
| 10 | 228022 | -0.4% | [-0.7%, -0.2%] |
| 30 | 228020 | -0.4% | [-0.6%, -0.2%] |
| 100 | 228007 | -0.2% | [-0.4%, -0.1%] |
| 300 | 227994 | -0.1% | [-0.2%, 0.0%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 59.4% | 60.4% | -1.0% |
| 3 | 74.1% | 75.0% | -0.8% |
| 10 | 85.3% | 85.8% | -0.4% |
| 30 | 91.5% | 91.9% | -0.4% |
| 100 | 95.4% | 95.6% | -0.2% |
| 300 | 97.3% | 97.4% | -0.1% |

Created events: **228026**. Observed POC touches: **227619**; right-censored: **407**; KM median: **1** bars. Mirror KM median: **1** bars.

## Creation-month breakdown

### 2026-05

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 189602 | -7.9% | [-8.9%, -7.1%] |
| 3 | 189602 | -5.8% | [-6.5%, -5.1%] |
| 10 | 189602 | -3.4% | [-4.0%, -3.0%] |
| 30 | 189602 | -2.0% | [-2.3%, -1.8%] |
| 100 | 189602 | -1.1% | [-1.3%, -0.9%] |
| 300 | 189602 | -0.6% | [-0.7%, -0.5%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 49.0% | 56.9% | -7.9% |
| 3 | 66.6% | 72.4% | -5.8% |
| 10 | 80.7% | 84.2% | -3.4% |
| 30 | 88.8% | 90.8% | -2.0% |
| 100 | 93.9% | 95.0% | -1.1% |
| 300 | 96.5% | 97.1% | -0.6% |

Created events: **189602**. Observed POC touches: **189050**; right-censored: **552**; KM median: **2** bars. Mirror KM median: **1** bars.

### 2026-06

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 298856 | -7.0% | [-7.4%, -6.5%] |
| 3 | 298856 | -5.1% | [-5.5%, -4.6%] |
| 10 | 298856 | -3.0% | [-3.3%, -2.6%] |
| 30 | 298856 | -1.8% | [-2.1%, -1.6%] |
| 100 | 298856 | -1.0% | [-1.2%, -0.8%] |
| 300 | 298856 | -0.6% | [-0.7%, -0.4%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 49.7% | 56.8% | -7.0% |
| 3 | 67.2% | 72.3% | -5.1% |
| 10 | 81.1% | 84.1% | -3.0% |
| 30 | 88.9% | 90.8% | -1.8% |
| 100 | 94.0% | 95.0% | -1.0% |
| 300 | 96.5% | 97.1% | -0.6% |

Created events: **298856**. Observed POC touches: **298519**; right-censored: **337**; KM median: **2** bars. Mirror KM median: **1** bars.

### 2026-07

#### Matched complete-case effects

| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |
|---:|---:|---:|---:|
| 1 | 159125 | -8.5% | [-9.0%, -8.1%] |
| 3 | 159122 | -6.0% | [-6.3%, -5.6%] |
| 10 | 159117 | -3.5% | [-3.8%, -3.2%] |
| 30 | 159105 | -2.0% | [-2.2%, -1.7%] |
| 100 | 159088 | -1.1% | [-1.2%, -0.9%] |
| 300 | 159066 | -0.7% | [-0.8%, -0.5%] |

#### Kaplan–Meier touch estimates (no bootstrap interval)

| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |
|---:|---:|---:|---:|
| 1 | 47.1% | 55.6% | -8.5% |
| 3 | 65.4% | 71.4% | -6.0% |
| 10 | 80.1% | 83.6% | -3.5% |
| 30 | 88.5% | 90.4% | -2.0% |
| 100 | 93.7% | 94.8% | -1.1% |
| 300 | 96.4% | 97.0% | -0.7% |

Created events: **159127**. Observed POC touches: **158476**; right-censored: **651**; KM median: **2** bars. Mirror KM median: **1** bars.

## Creation features

All features are measured when the creation footprint completes: absolute distance in bps and trailing 48-bar ATR units, volume-normalized delta, eight-bar POC migration in bps, fixed range/ATR regime, largest-gap presence and direction, UTC session, asset, and above/below/at side. The JSON contains fixed-bin descriptive breakdowns and finite-value denominators for every continuous feature.

## Interpretation limits

- Descriptive aggressor-trade footprint research only; it contains no fill, queue, execution, strategy-PnL, or deployability claim.
- A footprint range crossing a tick establishes a touch, not ordering within the 300 trades.
- Levels and matched events overlap in clock time; event-level binomial independence is not assumed. Day-cluster bootstrap intervals describe uncertainty only for matched complete-case hit-rate differences, not Kaplan--Meier differences.
- Matched mirrors are controls for equal creation distance, not proof of a causal POC effect.
- May, June, and July are reported independently and are not searched or selected after outcomes.
