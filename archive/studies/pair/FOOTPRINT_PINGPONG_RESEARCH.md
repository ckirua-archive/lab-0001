# BTC/HYPE 300-aggTrade Footprint and Inventory Ping-Pong Research

## Decision

**Reject strategy promotion.** The evidence supports descriptive market-structure research, not a deployable passive strategy. Naked POCs are revisited frequently in absolute terms, but they underperform same-event, equal-distance mirrored prices overall. The symmetric inventory rule breaches the 30% inventory rail in all six folds; the linear-inventory rule breaches it in two folds and loses heavily in the four completed folds; the magnet-plus-toxicity rule respects the rail but loses heavily in all six folds. Historical aggTrades do not identify queue priority or executable fills.

No configuration is selected or ranked. All subgroup results are exploratory descriptions of the fixed bins, not a parameter search or a retuning prescription.

## Data, lifecycle, and features

May, June, and July 2026 are fixed UTC creation cohorts; April and earlier available footprints are warmup only. Each footprint contains 300 aggTrades. The naked-POC study has **647,585** newly created exact-tick POC events—**419,559 BTC** and **228,026 HYPE**—representing **194,275,500 cohort aggTrades by construction**. The six asset-month inventory folds expose one fewer actionable decision than footprints because a decision after footprint `i` is evaluated only on `i+1`.

| Creation cohort | BTC POC events | HYPE POC events | Total |
|---|---:|---:|---:|
| 2026-05 | 112,203 | 77,399 | 189,602 |
| 2026-06 | 193,832 | 105,024 | 298,856 |
| 2026-07 | 113,524 | 45,603 | 159,127 |
| **Total** | **419,559** | **228,026** | **647,585** |

A completed footprint creates one active POC at its exact price tick unless that tick is already active. A first strictly later footprint with `low <= level <= high` touches and retires it. The matched control is the same creation event mirrored by equal tick distance around the creation close. This controls distance, not causality.

Creation-time features are fixed and causal:

- **Distance:** absolute POC-to-close distance in bps; `atr_units` divides that distance by the trailing-inclusive 48-footprint true-range mean.
- **Delta:** `(buy_volume - sell_volume) / total_volume`.
- **Migration:** creation POC minus the POC eight footprints earlier, in creation-close bps.
- **Gap:** the largest finite price-gap interval; presence requires positive gap ticks, and direction is above, below, or straddling the creation close. The output labels no qualifying gap as `none`.
- **Range regime:** creation range divided by trailing-inclusive 48-bar ATR: low `<0.75`, normal `0.75–1.5`, high `>1.5` in the magnet study. The inventory protocol separately uses a causal 48-bar mean-range statistic versus up to 300 prior observations: low `<0.75x`, high `>1.25x`, otherwise normal.
- **Session:** the fixed `footprint300` UTC session label (`Asia`, `London`, `US`, `Off`); no session boundary was redefined in this report.

## Naked-POC revisit evidence

### Overall matched result and uncertainty

The eligible horizon denominator includes events touched by the horizon plus untouched events followed through it. Earlier untouched end-of-data censors are excluded. Matched effects require both POC and mirror outcomes to be known. Kaplan–Meier (KM) touch estimates use all events through touch or censoring.

| Horizon (footprint bars) | Matched complete-case n | POC KM touch | Mirror KM touch | Matched hit-rate difference, POC − mirror | UTC-day cluster bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 647,583 | 48.9% | 56.5% | -7.7% | [-8.0%, -7.3%] |
| 3 | 647,580 | 66.6% | 72.1% | -5.5% | [-5.8%, -5.2%] |
| 10 | 647,575 | 80.7% | 84.0% | -3.3% | [-3.5%, -3.0%] |
| 30 | 647,563 | 88.8% | 90.7% | -1.9% | [-2.1%, -1.8%] |
| 100 | 647,546 | 93.9% | 94.9% | -1.1% | [-1.2%, -1.0%] |
| 300 | 647,524 | 96.5% | 97.1% | -0.6% | [-0.7%, -0.5%] |

There were **646,045 observed POC touches** and **1,540 right-censored POCs**; the POC KM median was **2 bars**. The schema-v2 JSON reports **646,224 observed mirror touches**, **1,361 right-censored mirrors**, and a **1-bar** mirror KM median. Thus the high absolute revisit rate is not evidence of a distinctive POC magnet: the equal-distance mirror is faster and more likely to be touched at every fixed overall horizon.

The percentile intervals resample UTC creation days, pooling same-day BTC and HYPE events in the same cluster. They apply only to the matched complete-case difference beside them, not to the separately shown KM difference. Overlapping active levels and events are not treated as independent binomial evidence.

### Asset and month

Cells below are `POC KM touch / mirror KM touch`; `n` is created events. Percentages are displayed to two decimals from schema-v2 values.

| Group | n | 1 bar | 10 bars | 300 bars |
|---|---:|---:|---:|---:|
| BTC | 419,559 | 43.17% / 54.42% | 78.24% / 83.03% | 96.00% / 96.88% |
| HYPE | 228,026 | 59.38% / 60.42% | 85.33% / 85.78% | 97.34% / 97.43% |
| 2026-05 | 189,602 | 49.00% / 56.93% | 80.74% / 84.18% | 96.51% / 97.13% |
| 2026-06 | 298,856 | 49.75% / 56.77% | 81.09% / 84.10% | 96.51% / 97.06% |
| 2026-07 | 159,127 | 47.10% / 55.62% | 80.07% / 83.58% | 96.36% / 97.04% |

BTC supplies most of the overall short-horizon deficit: its matched 1-bar effect is **-11.3%**, day-cluster 95% interval **[-11.6%, -10.9%]**. HYPE is closer to parity: **-1.0% [-1.3%, -0.7%]** at 1 bar and **-0.1% [-0.2%, 0.0%]** at 300 bars. Each month remains negative at 1 and 300 bars: May **-7.9% [-8.9%, -7.1%]** and **-0.6% [-0.7%, -0.5%]**; June **-7.0% [-7.4%, -6.5%]** and **-0.6% [-0.7%, -0.4%]**; July **-8.5% [-9.0%, -8.1%]** and **-0.7% [-0.8%, -0.5%]**. These are pre-specified month reports, not selected months.

### Session, delta, and migration

These fixed-bin slices have no subgroup bootstrap intervals in the JSON and therefore remain descriptive. Cells are again `POC KM / mirror KM`.

| Feature | Bin | n | 1 bar | 10 bars | 300 bars |
|---|---|---:|---:|---:|---:|
| Session | Asia | 185,658 | 48.68% / 56.54% | 80.56% / 83.88% | 96.31% / 96.91% |
| Session | London | 116,726 | 49.16% / 56.63% | 80.93% / 84.04% | 96.44% / 97.05% |
| Session | Off | 64,583 | 47.66% / 56.07% | 80.27% / 83.66% | 96.39% / 97.19% |
| Session | US | 280,618 | 49.17% / 56.60% | 80.88% / 84.14% | 96.61% / 97.17% |
| Normalized delta | `-0.35–<0.35` | 319,233 | 51.81% / 58.86% | 82.24% / 85.13% | 96.73% / 97.33% |
| Normalized delta | `<-0.35` | 163,629 | 46.12% / 54.16% | 79.33% / 82.98% | 96.20% / 96.89% |
| Normalized delta | `>=0.35` | 164,723 | 45.94% / 54.39% | 79.21% / 82.82% | 96.23% / 96.77% |
| 8-bar migration | `-5–<5 bps` | 210,559 | 44.77% / 54.65% | 78.77% / 83.19% | 96.18% / 96.93% |
| 8-bar migration | `<-5 bps` | 219,529 | 50.89% / 57.24% | 81.81% / 84.41% | 96.72% / 97.21% |
| 8-bar migration | `>=5 bps` | 217,497 | 50.83% / 57.65% | 81.56% / 84.37% | 96.49% / 97.08% |

Session differences are small relative to the common POC-versus-mirror deficit. Absolute revisit is lower in both delta tails than in the central bin. Large signed migration has higher absolute revisit and a smaller mirror deficit than the `-5–<5 bps` bin. None of those comparisons establishes a tradable conditioning effect.

### Gap, distance, and range

| Feature | Bin | n | 1 bar POC / mirror | 10 bars POC / mirror | 300 bars POC / mirror |
|---|---|---:|---:|---:|---:|
| Gap present | false | 70,374 | 65.68% / 66.40% | 88.32% / 88.60% | 97.91% / 97.94% |
| Gap present | true | 577,211 | 46.83% / 55.33% | 79.81% / 83.44% | 96.29% / 96.97% |
| Gap direction | above | 288,932 | 46.93% / 55.23% | 79.76% / 83.56% | 96.26% / 97.03% |
| Gap direction | below | 288,279 | 46.73% / 55.43% | 79.86% / 83.32% | 96.33% / 96.91% |
| Distance | `<1 bps` | 206,815 | 66.48% / 77.77% | 88.61% / 92.46% | 97.98% / 98.67% |
| Distance | `1–<3 bps` | 241,777 | 45.89% / 55.05% | 79.95% / 83.90% | 96.34% / 97.07% |
| Distance | `3–<10 bps` | 166,621 | 37.07% / 39.78% | 74.93% / 77.22% | 95.38% / 95.78% |
| Distance | `>=10 bps` | 32,372 | 19.51% / 18.19% | 66.23% / 65.57% | 93.40% / 93.57% |
| Range regime | low | 164,681 | 59.08% / 67.71% | 85.66% / 88.96% | 97.47% / 98.10% |
| Range regime | normal | 426,880 | 46.76% / 54.18% | 79.97% / 83.22% | 96.31% / 96.91% |
| Range regime | high | 56,024 | 35.03% / 41.64% | 72.12% / 75.37% | 94.71% / 95.31% |

Gap-present levels behave similarly whether the largest gap is above or below the close. No-gap cases revisit more often and are nearly mirror-neutral. Distance is the dominant mechanical gradient in absolute touch probability. The `>=10 bps` bin is the sole displayed distance subgroup where POC exceeds mirror at 1 and 10 bars (**+1.32** and **+0.67 percentage points** in KM touch), but it reverses by 300 bars (**-0.17 points**) and has no subgroup interval. This is an exploratory heterogeneity observation, not a selected setup. Low-range footprints revisit most; high-range footprints revisit least, while all three range bins trail their mirrors.

## Fixed inventory comparison

The inventory experiment fixes exactly three rules, with no sweep: symmetric VAL/VAH quoting; fixed linear inventory suppression plus reservation shift; and the same inventory logic augmented by causal active-POC unwind targets and a fixed toxicity side-disable rule. Every asset/strategy/month starts with **$100.00**, quotes **10%** marked-equity clips, has a **30%** absolute inventory cap, pays **1 bp** per proxy fill, and pays **5 bp** to close terminal inventory only on completed folds. A dual touch fills neither side; otherwise at most one full quote fills at the posted price.

The table strictly separates completed-fold performance from terminated, unliquidated prefixes.

| Fixed rule | Completed / rejected folds | Completed fills / cycle events | Completed PnL | Completed mean return | Completed worst MDD | Completed turnover | Completed maker fees | Terminal cost | Rejected-prefix fills | Rejected-prefix turnover / fees | Cap rail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| symmetric_value | 0 / 6 | 0 / 0 | NA | NA | NA | $0.0000 | $0.0000 | $0.0000 | 53 | $460.0856 / $0.0460 | fail |
| linear_inventory | 4 / 2 | 245,445 / 113,764 | -$362.9212 | -90.7303% | 98.8114% | $652,152.1048 | $65.2149 | $0.0013 | 125,694 | $455,257.7929 / $45.5258 | fail |
| magnet_toxicity_inventory | 6 / 0 | 356,286 / 142,178 | -$426.3669 | -71.0612% | 86.2348% | $1,380,054.8682 | $138.0032 | $0.0115 | 0 | $0.0000 / $0.0000 | pass |

All six symmetric folds terminate after only **3–24 fills** on marked cap breaches; their breach excesses are **0.0040%–0.0129%** of marked equity. The linear rule terminates the BTC May and June prefixes after **41,337** and **84,357** fills, with marked excesses of **0.0082%** and **0.0086%**. Metrics after those breach events and terminal liquidation of rejected folds are intentionally absent. Consequently, symmetric has no completed performance, and neither its 53 prefix fills nor the two linear prefixes may be presented as completed strategy results.

### Completed-fold adverse selection

Mean markout is signed from the passive fill side at 1/3/10 subsequent footprints. Every one of the **30 completed-fold × horizon** means below is negative.

| Fixed rule | Asset-month | Return | MDD | Turnover | Mean markout 1 / 3 / 10 bars (bps) |
|---|---|---:|---:|---:|---:|
| linear_inventory | BTC 2026-07 | -87.8641% | 87.8641% | $276,544.0148 | -2.1295 / -2.0943 / -2.1277 |
| linear_inventory | HYPE 2026-05 | -95.1187% | 95.1188% | $128,750.3813 | -6.4240 / -6.3975 / -6.0640 |
| linear_inventory | HYPE 2026-06 | -98.8114% | 98.8114% | $125,507.9052 | -6.7653 / -6.7351 / -6.8066 |
| linear_inventory | HYPE 2026-07 | -81.1270% | 81.1276% | $121,349.8035 | -5.7714 / -5.6091 / -5.6180 |
| magnet_toxicity_inventory | BTC 2026-05 | -64.5542% | 64.5542% | $282,522.3372 | -1.3559 / -1.3563 / -1.3497 |
| magnet_toxicity_inventory | BTC 2026-06 | -86.2348% | 86.2348% | $334,936.3290 | -1.5690 / -1.5641 / -1.5986 |
| magnet_toxicity_inventory | BTC 2026-07 | -66.1673% | 66.1676% | $280,354.4762 | -1.4580 / -1.4373 / -1.4383 |
| magnet_toxicity_inventory | HYPE 2026-05 | -71.0091% | 71.0703% | $175,698.5398 | -3.4371 / -3.3276 / -3.1955 |
| magnet_toxicity_inventory | HYPE 2026-06 | -84.5274% | 84.5275% | $181,007.2768 | -3.6555 / -3.6505 / -3.7043 |
| magnet_toxicity_inventory | HYPE 2026-07 | -53.8742% | 54.0381% | $125,535.9093 | -3.2895 / -3.3015 / -3.4540 |

The fixed inventory mechanisms generate very high proxy turnover—**$652,152** over four completed $100 linear accounts and **$1,380,055** over six completed $100 magnet/toxicity accounts. Maker fees consume **$65.2149** and **$138.0032**, while terminal costs are negligible. Negative markouts at every completed fold and horizon show adverse post-touch price movement under the proxy; fees amplify, but do not by themselves explain, the losses. A “cycle event” merely means a fill opposing nonzero pre-fill inventory; it is not a profitable completed round trip. Nor is reported turnover executable turnover, because the proxy assumes a full fill whenever its one-sided aggressor-extremum condition is met.

## Ranked research insights

1. **Equal-distance control is decisive.** POC touch is high in absolute terms but lower than mirror touch overall at all six horizons, with UTC-day clustered intervals below zero.
2. **The deficit is persistent but heterogeneous.** It is much larger for BTC than HYPE and remains negative in every pre-specified month. Session variation is modest. Delta, migration, gap, distance, and range describe structure, but their fixed-bin contrasts are not independently uncertainty-qualified.
3. **Distance explains much of absolute revisit.** Close levels touch quickly; distant levels touch slowly. The short/intermediate `>=10 bps` reversal versus mirror is narrow, descriptive, and gone by 300 bars.
4. **Inventory control and economic viability are separate.** Magnet/toxicity respects the cap in six folds, yet all six lose heavily. Linear inventory still breaches twice and the four completed folds lose heavily. Symmetric quoting never produces a completed fold.
5. **Adverse selection accompanies turnover.** All completed fold/horizon mean markouts are negative; high proxy cycle counts and turnover therefore do not establish profitable liquidity capture.

These are rankings of evidence strength and research importance, not rankings of strategies or tunable configurations.

## What aggTrades can and cannot establish

From historical aggTrades and the fixed 300-trade construction, one can learn:

- executed aggressor prices, quantities, direction, and chronology as represented in the source;
- footprint volume-at-price, exact-tick POC, value area, delta, gaps, range, migration, and UTC-session descriptors;
- whether a later footprint's observed trade-price range crossed a level;
- censor-aware revisit timing, equal-distance matched-control behavior, and subsequent trade-price markouts;
- how a fully specified causal aggressor-touch accounting rule behaves on historical prints.

They cannot establish:

- displayed or hidden depth, spread state between trades, book replenishment, cancellations, or order-book priority;
- the quantity ahead of a hypothetical order, whether that queue depleted, or whether the order received any, partial, or full execution;
- order acknowledgement/cancel latency, stale-quote exposure, rejects, self-trade prevention, or the ordering needed to resolve the study's dual-touch bars;
- realized maker eligibility, rebates/fees, slippage, or executable turnover and PnL.

A footprint-range cross is therefore a **touch**, not a queue fill. The inventory results are aggressor-touch accounting outcomes, not queue simulation results.

## Narrow next data experiment

The directly implied next experiment is prospective data collection, not parameter retuning: run the same fixed quote decisions in shadow mode for one untouched cohort while logging synchronized live L2 incremental book updates, exchange/local timestamps, hypothetical or own order acknowledgements/cancellations, queue-ahead estimates, and any partial fills. Pre-specify the primary measurements as (1) fill probability conditional on an aggTrade touch, (2) queue-ahead depletion and partial-fill fraction, and (3) realized 1/3/10-footprint markouts after actual fills. Until those logs exist, no queue accuracy, profitability, or deployability claim is supportable.
