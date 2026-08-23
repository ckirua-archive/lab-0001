# BTC/HYPE Pair Research — Experiment Session

**Session date:** 2026-08-08  
**Status:** research only; do not deploy.

## Objective

Test whether BTC and HYPE hourly USD prices support a beta-neutral, statistical
mean-reversion trade after realistic per-leg execution costs. Historical prices
come from the existing `stink-quoter` Kraken research loader:

```python
load_ohlcvt("BTC", interval=60, source="trades")
load_ohlcvt("HYPE", interval=60, source="trades")
```

The loader aggregates Kraken trade history into OHLCV. It supplied 1,497 aligned
hourly bars from **2026-01-28 15:00 UTC** through **2026-03-31 23:00 UTC**.
HYPE's shorter history determines the usable sample.

## Simulator

`pair_research.py` implements:

- 72, 168, or 336-hour rolling OLS of `log(HYPE)` on `log(BTC)`.
- Residual z-score calculated from bars strictly before the signal bar.
- Signal at an hourly close and entry at the next hourly close; no same-bar fill.
- Dollar-neutral long/short basket: long HYPE / short beta-adjusted BTC for a
  negative residual, and the reverse for a positive residual.
- Exit on reversion, z-stop, 336-hour time-stop, or forced end-of-data liquidation.
- Four fills per round trip. Because each leg is one-half of gross exposure, the
  gross-notional round-trip fee is `2 × cost_bps_per_leg`, i.e. 40 bps at the
  20-bps-per-leg scenario.

This is a close-to-close pricing simulation, not a fill simulator. It excludes
funding, borrow rates, liquidations, order-book spread/impact, partial fills,
latency beyond one hourly bar, and venue basis.

## Baseline

Configuration: 168-hour lookback, entry $|z| \ge 2$, reversion exit $|z| \le 0.5$,
z-stop $|z| \ge 4$, 336-hour maximum hold.

| Cost per leg | Closed trades | Cumulative net return | Mean net return/trade |
|---:|---:|---:|---:|
| 0 bps | 17 | -5.22% | -0.285% |
| 20 bps | 17 | -11.49% | -0.685% |

The baseline is negative before costs. It is rejected.

## Grid Protocol

The grid evaluates 108 configurations:

- Lookback: 72, 168, 336 hours.
- Entry threshold: 1.5, 2.0, 2.5 standard deviations.
- Reversion exit: 0.25 or 0.50 standard deviations.
- Stop: 3.5 or 4.5 standard deviations.
- Maximum hold: 336 hours.
- Cost per leg: 10, 20, or 30 bps.

The chronological split is at bar 998, **2026-03-11 05:00 UTC**. A configuration
is selected independently for each cost scenario using only pre-split closed
trades: highest training cumulative net return, with at least three trades.
Trades crossing the split are excluded from both training and holdout metrics.
The split prevents selection from reading a holdout trade outcome, although the
small sample makes it only a preliminary check.

## Selected Training Winners and Holdout

All three fee scenarios selected the same mean-reversion parameters: 336-hour
lookback, 1.5 entry z-score, 0.25 exit z-score, 3.5 z-stop, 336-hour maximum
hold. The 30-bps winner also ties under a 4.5 z-stop; the report uses the
first deterministic winner.

| Cost/leg | Training trades | Training net cumulative | Holdout trades | Holdout net cumulative | Holdout max drawdown |
|---:|---:|---:|---:|---:|---:|
| 10 bps | 11 | +19.49% | 3 | +1.51% | -1.63% |
| 20 bps | 11 | +16.93% | 3 | +0.90% | -1.83% |
| 30 bps | 11 | +14.41% | 3 | +0.30% | -2.03% |

The selected configuration is positive over its three completed holdout trades,
but that is not sufficient evidence of an edge.

## Robustness Across All Configurations

| Cost/leg | Positive holdout configs | Total configs | Best holdout | Worst holdout |
|---:|---:|---:|---:|---:|
| 10 bps | 21 | 36 | +5.05% | -6.21% |
| 20 bps | 15 | 36 | +4.01% | -8.82% |
| 30 bps | 8 | 36 | +2.99% | -11.41% |

Performance decays as execution costs rise, and the holdout consists of only
three trades for the selected configuration. This is a research lead, not a
tradable result.

## Raw Trade Events and 300-Tick Volume Profile

The candle simulations are signal-frequency experiments, not execution models.
`trade_event_research.py` instead processes all **5,756,665 BTC** and **374,392
HYPE** trade prints. Each HYPE signal uses its trade price and the preceding BTC
print; the seven-day OLS fit excludes that event. A buy fills at the first
subsequent buyer-initiated print and a sell at the first subsequent
seller-initiated print, separately for both legs.

That raw-event baseline (2.0 entry z-score / 0.5 exit / 4.0 stop) completed 30
trades and lost **-6.19% before fees**, or **-16.84%** at 20 bps per leg. It is
rejected.

The requested 300-tick **volume profile** test is implemented in
`profile_event_experiment.py`. It builds HYPE profiles from the preceding 48
completed 300-tick bars, using the existing `stink_quoter.strategy.profile`
HVN/LVN definitions and ATR-scaled bins. The profile is mapped only to later
raw trade events, so it cannot inspect an in-progress bar.

Hypothesis: permit long-HYPE/short-BTC residual-reversion entries only within
30 bps of an LVN, and short-HYPE/long-BTC entries only within 30 bps of an HVN.

| Raw-event model at 20 bps/leg | Completed trades | Net cumulative | Mean net/trade | Max drawdown |
|---|---:|---:|---:|---:|
| No profile filter | 30 | -16.84% | -0.587% | -18.76% |
| LVN-long / HVN-short filter | 11 | -0.28% | +0.035% | -10.74% |

The filter removes most of the loss but does not establish an edge: total
return remains negative and the 11 trades are not an out-of-sample result.
Profile coverage is asymmetric—9.35% of raw HYPE prints are near an HVN but
only 1.33% are near an LVN—so the filter needs an explicit holdout grid before
any conclusion beyond “promising hypothesis.”

## 300-Tick HVN/LVN Quote-Hit Viability

HVN/LVN is more appropriate for resting-quote placement than for a binary
pair-entry filter. `profile_quote_viability.py` tests exactly that use:

- build a causal HYPE volume profile from 48 completed 300-tick bars;
- quote the nearest eligible LVN or just below the nearest eligible HVN, no more
  than three ATRs below the decision price;
- keep the quote live for the next 300 tick bars;
- count a fill only when a future **seller-initiated raw trade** prints at or
  below the bid.

ATR provides a stable cross-regime quote-distance scale. VWAP is the
volume-weighted typical price of the same completed 48-bar profile window; the
table groups fill probability by `(close - VWAP) / ATR`.

| Quote type / ATR distance | Quotes | Raw sell-print hits | Hit rate |
|---|---:|---:|---:|
| LVN, <0.5 ATR | 21 | 19 | 90.5% |
| LVN, 0.5–1 ATR | 35 | 31 | 88.6% |
| LVN, 1–2 ATR | 103 | 73 | 70.9% |
| LVN, >=2 ATR | 133 | 103 | 77.4% |
| Below HVN, <0.5 ATR | 114 | 111 | 97.4% |
| Below HVN, 0.5–1 ATR | 109 | 104 | 95.4% |
| Below HVN, 1–2 ATR | 139 | 124 | 89.2% |
| Below HVN, >=2 ATR | 103 | 66 | 64.1% |

VWAP regime confirms that volatility state matters. For below-HVN bids, fills
were 100.0% when the decision close was more than one ATR below profile VWAP
(42 quotes), 93.6% within ±1 ATR (203), and 78.6% more than one ATR above VWAP
(220). LVN fill rates were 85.0%, 74.6%, and 70.6% in those same regimes.

**Research use:** below-HVN bids inside one ATR of price have the most reliable
300-tick hit behavior. The next simulator should price maker fills at those
levels, impose a queue/depth haircut, and measure post-fill markout and exit
quality. Hit rates alone are not PnL, and adjacent 300-tick decision windows
overlap, so these observations are not independent.

## Five-Minute Trade-Data Experiment

The hourly bars discard most of the supplied trade data, so the same protocol was
run on **five-minute trade-aggregated bars**. The window lengths remain expressed
in elapsed hours: 72/168/336 hours become 864/2,016/4,032 bars and the
336-hour maximum hold becomes 4,032 bars. This preserves the economic horizon
while using next-five-minute-bar execution.

The five-minute overlap has 17,036 bars from **2026-01-28 15:05 UTC** through
**2026-03-31 23:55 UTC**. Its chronological split is at **2026-03-11 21:25
UTC**. The same 108 configurations were evaluated and independently selected
using only closed pre-split trades.

All fee scenarios select: 168-hour lookback (2,016 bars), 1.5 entry z-score,
0.5 exit z-score, 4.5 z-stop, and 336-hour maximum hold.

| Cost/leg | Training trades | Training net cumulative | Holdout trades | Holdout net cumulative | Holdout max drawdown |
|---:|---:|---:|---:|---:|---:|
| 10 bps | 20 | +21.64% | 13 | +0.34% | -4.04% |
| 20 bps | 20 | +16.91% | 13 | -2.24% | -4.82% |
| 30 bps | 20 | +12.36% | 13 | -4.76% | -6.05% |

The smaller bars provide 13 holdout trades instead of three, but the outcome is
less favorable at realistic 20–30 bps per-leg costs. This rejects five-minute
mean reversion under the current close-to-close execution proxy. It also makes
the missing executable bid/ask, fill, and impact model more material, not less.

Holdout-positive configurations: 22/36 at 10 bps, 15/36 at 20 bps, and 8/36 at
30 bps. Those counts match the hourly cost sensitivity, so they do not establish
a robust intraday edge.

## Decision and Next Experiments

**Do not promote any configuration to paper or live trading.** The baseline
fails gross of costs; the best grid result is selected from a small, correlated
parameter search and has too little holdout evidence.

Before reconsidering:

1. Obtain a longer BTC/HYPE history spanning multiple independent regimes.
2. Replace close-to-close fills with executable perp/spot bid-ask data.
3. Include funding, borrow availability/rates, leverage constraints, and
   liquidation rules for both legs.
4. Run rolling walk-forward re-selection with embargoes and report all folds,
   rather than one short holdout.
5. Compare this mean-reversion family with beta-neutral momentum and regime
   filters without reusing the final holdout for design choices.

## Reproduction

From `/home/dev/dev/lab/pair`:

```bash
/home/dev/.venvs/dev/bin/python -m pytest -q
/home/dev/.venvs/dev/bin/python pair_research.py --trades-output btc_hype_trades.json
/home/dev/.venvs/dev/bin/python experiments.py --interval 60
/home/dev/.venvs/dev/bin/python experiments.py --interval 5
/home/dev/.venvs/dev/bin/python trade_event_research.py
/home/dev/.venvs/dev/bin/python profile_event_experiment.py
/home/dev/.venvs/dev/bin/python profile_quote_viability.py
```

Artifacts:

- `btc_hype_trades.json` — baseline trade ledger.
- `btc_hype_60m_experiments.json` — hourly grid results.
- `btc_hype_5m_experiments.json` — five-minute trade-data grid results.
- `btc_hype_trade_events.json` — raw event-time baseline ledger.
- `btc_hype_300tick_profile.json` — 300-tick HVN/LVN filter result.
- `hype_300tick_quote_viability.json` — ATR/VWAP-stratified raw quote-hit results.
- `profile_quote_viability.py` — causal HVN/LVN quote viability simulator.
- `trade_event_research.py` — raw aggressor-print execution simulator.
- `profile_event_experiment.py` — causal 300-tick profile filter experiment.
- `pair_research.py` — simulator.
- `experiments.py` — leakage-safe selection and holdout runner.


## 2026-08-10 — 300-aggTrade Footprint and Ping-Pong Audit

### Decision and scope

**Do not promote the naked-POC hypothesis or any passive ping-pong model to
paper or live trading.** This section supersedes the earlier raw quote-hit
optimism. A high probability that later aggressor trades reach a quoted price
is not maker profitability, and historical `aggTrades` cannot establish queue
priority, executable size, partial fills, latency, or cancellation outcomes.

The fixed descriptive study uses BTC and HYPE footprints containing exactly
300 `aggTrades`. May, June, and July 2026 are the pre-specified creation and
reporting cohorts; April is warmup. A newly completed footprint creates one
exact-tick POC unless that level is already active. The first strictly later
footprint whose range crosses the level retires it. Each control is created at
the same event and mirrored to the opposite side of the creation close at the
same tick distance.

### Naked-POC result

Across **647,585** created POCs, **646,045** were observed touched and **1,540**
were right-censored. The Kaplan–Meier median touch time was **2 footprint
bars**, versus **1 bar** for the mirrored control. The pooled fixed-horizon
results consistently favor the equal-distance mirror:

| Horizon (footprint bars) | POC KM touch | Mirror KM touch | Matched complete-case denominator | POC − mirror | UTC-day-cluster bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 48.9% | 56.5% | 647,583 | -7.7% | [-8.0%, -7.3%] |
| 3 | 66.6% | 72.1% | 647,580 | -5.5% | [-5.8%, -5.2%] |
| 10 | 80.7% | 84.0% | 647,575 | -3.3% | [-3.5%, -3.0%] |
| 30 | 88.8% | 90.7% | 647,563 | -1.9% | [-2.1%, -1.8%] |
| 100 | 93.9% | 94.9% | 647,546 | -1.1% | [-1.2%, -1.0%] |
| 300 | 96.5% | 97.1% | 647,524 | -0.6% | [-0.7%, -0.5%] |

BTC drives much of the pooled gap: its matched POC-minus-mirror difference is
**-11.3%** at one bar and **-0.9%** at 300 bars. HYPE is closer to neutral but
still does not support a broad magnet claim: **-1.0%** at one bar and **-0.1%**
at 300 bars. The fixed May, June, and July pooled effects are also negative at
every reported horizon. Asset, month, session, side, range, distance, delta,
migration, and gap breakdowns remain exploratory descriptive subgroups, not
selection evidence.

The absolute revisit rate is therefore high, but the equal-distance matched
control refutes the broad claim that a naked POC is an unusually strong price
magnet. The control removes the main distance-to-price explanation; it does not
prove a causal POC effect.

### Audited estimands and execution accounting

- Horizon rates exclude untouched events censored before the horizon. Matched
  effects use only events for which both POC and mirror outcomes are known.
  Kaplan–Meier estimates retain right-censored events.
- The reported 500-replicate percentile intervals resample **92 UTC creation
  days**, pooling same-day BTC and HYPE events, and apply to the matched
  complete-case hit-rate difference. They are not intervals for the separately
  displayed Kaplan–Meier difference, and overlapping events are not asserted
  independent.
- For ping-pong decisions made after footprint `i`, quotes live only during
  `i+1`. A bid proxy fills only if the next footprint has a finite
  seller-aggressor low at or below the bid; an ask proxy fills only if it has a
  finite buyer-aggressor high at or above the ask. A dual touch is ambiguous
  and fills neither side. A footprint range crossing alone does not establish
  within-footprint ordering.
- Inventory is signed base times the current mark plus cash. Maker fees debit
  cash, reducing-side size cannot cross flat, and exact post-fee side capacity
  enforces the 30% absolute marked-equity cap. The first post-fill or marked
  breach terminates and rejects that fold. Metrics from a rejected fold are a
  **censored prefix through the breach**, not completed-fold performance; no
  later fills, PnL, markouts, or terminal liquidation are imputed.

### Inventory-aware ping-pong result

Each asset/strategy/month fold independently starts with **$100.00**. Quotes
use a **10%** marked-equity clip, a **30%** absolute inventory cap, a **1 bp**
maker fee per proxy fill, and a **5 bp** terminal close cost.

| Fixed model | Completed folds | Rejected folds | Completed fills | Completed cycles | Completed PnL | Completed mean return | Completed worst MDD | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Symmetric VAL/VAH | 0 | 6 | 0 | 0 | NA | NA | NA | Breached the cap in all six folds; only censored prefixes exist |
| Linear inventory | 4 | 2 | 245,445 | 113,764 | -$362.9212 | -90.7303% | 98.8114% | Failed the rail twice and lost heavily in every completed fold |
| Magnet + toxicity inventory | 6 | 0 | 356,286 | 142,178 | -$426.3669 | -71.0612% | 86.2348% | Passed every cap rail but lost heavily in all six folds |

The four completed linear-inventory folds returned **-87.8641%** (BTC July),
**-95.1187%** (HYPE May), **-98.8114%** (HYPE June), and **-81.1270%** (HYPE
July). Its BTC May and June folds instead terminated at marked cap breaches;
their **-60.3787%** and **-89.3048%** values are returns through the breach,
not completed-fold returns.

The six completed magnet-plus-toxicity folds returned **-64.5542%**,
**-86.2348%**, and **-66.1673%** for BTC May–July, and **-71.0091%**,
**-84.5274%**, and **-53.8742%** for HYPE May–July. Avoiding cap violations did
not rescue the economics under this aggressor-touch proxy. Conversely, because
the proxy assumes a full fill when an eligible aggressor extremum reaches the
quote, these losses are not claims of achievable live PnL any more than the
earlier high hit rates were claims of maker profitability.

### Artifacts and reproduction

From `/home/dev/dev/lab/pair`, using the verified derived footprint cache:

```bash
/home/dev/.venvs/dev/bin/python naked_poc_magnet_study.py \
  --cache /home/dev/.cache/momentum_portfolio/btc_hype_footprint300.npz \
  --output-dir .
/home/dev/.venvs/dev/bin/python inventory_pingpong_study.py \
  --cache-path /home/dev/.cache/momentum_portfolio/btc_hype_footprint300.npz \
  --output-dir .
```

The authoritative generated artifacts are:

- `naked_poc_magnet_study.json` (schema version 2) and
  `NAKED_POC_MAGNET_STUDY.md`;
- `inventory_pingpong_study.json` and `INVENTORY_PINGPONG_STUDY.md`.

## 2026-08-10 — Flow, Speed, Aggregate Depth, Direction, and Quote Gate

### Decision

**Do not promote the direction gate or use this session to change quoting
parameters.** The held-out evidence supports only a modest short-horizon
directional ordering from BTC aggressor flow, with a weaker HYPE result.
Event speed is not a stable standalone direction effect, and aggregate
percentage-band depth adds no broad incremental value on matched rows. The
fixed quote gate is rejected.

This remains research on close-to-close ordering and an aggressor-touch quote
proxy. It does not establish causality, deployability, executable liquidity,
queue position, fills, or profitability.

### Verified sources and schema-v3 features

The regenerated footprint source is
`/home/dev/.cache/momentum_portfolio/btc_hype_footprint300_v3.npz`, with
sidecar `btc_hype_footprint300_v3.json`. It contains **558,039 BTC** and
**258,633 HYPE** footprints of exactly 300 `aggTrades`, built from
**167,411,963 BTC** and **77,590,118 HYPE** source trades. The incomplete
acquisition tails are 263 and 218 trades, respectively. Both assets cover
every UTC day from 2026-04-01 through 2026-07-31 (122 days).

Schema v3 retains the price, volume, profile, aggressor-extrema, UTC-hour, and
session fields and records the added causal flow/speed fields:
`start_ms`, `end_ms`, `duration_ms`, `buy_count`, `sell_count`, `notional`,
`buy_notional`, `sell_notional`, `notional_delta`, `mean_buy_size`,
`mean_sell_size`, `max_buy_size`, `max_sell_size`, `trades_per_second`,
`volume_per_second`, and `notional_per_second`. Buyer aggressors are
`is_buyer_maker=false`; duration is raw last-minus-first transaction time with
a 1 ms rate floor.

The aggregate-depth source is
`/home/dev/.cache/momentum_portfolio/btc_hype_band_depth.npz`, with sidecar
`btc_hype_band_depth.json`. It contains **336,651 snapshots per asset** over
the same 122 verified days, with no missing BTC or HYPE days, at cumulative
0.2%, 0.5%, 1%, 2%, 3%, 4%, and 5% bands. Each band stores aggregate bid/ask
base quantity and notional. Binance Vision `bookDepth` is cumulative
percentage-band depth, not best-bid/offer size, an L2 book or queue, or
executable liquidity.

The audited sidecar hashes are:

| Derived source | NPZ SHA-256 | Feature-schema SHA-256 | Source identity |
|---|---|---|---|
| `btc_hype_footprint300_v3.npz` | `a3aa7f1f0e08fcb5384e66f53809af3f67f5db96eab9597a3c20c730c9c4d27a` | `3b976785b0f8805130d55a85065fc8d4e8f2bdc1bd3c82bb06956f155558c65d` | manifest SHA-256 `64679c378e3a7a372df89d20790dcdc939d68f39051df4d256455d476c77149a`; fingerprint `a48580ae89300086a429dbaf8fdaad25fa9f71f111202edfa3e485c382f52021` |
| `btc_hype_band_depth.npz` | `79ee6024cf20b4b6c295c432ce7382cddf5885cc3969e8d723947b2fd94be99d` | `d0b2947ee877333f9741980864ad1f63e7a2c599cf5b6638abc2368842b906fa` | source fingerprint `413efdeaec18a542bc5da9767e92c8df75cbb7c4c54f79823f359d483274537f` |

### Fixed design

- April 2026 is warmup only; May fits the immutable 1/99 winsor limits,
  standardization, intercept, and coefficients; June validates; July is held
  out. Rolling references use exactly 300 strictly prior footprints.
- The predeclared logistic models are `flow_only`, `depth_only`, `combined`,
  and `flow_matched`, at 1, 3, and 10 footprint horizons. All use an intercept,
  fixed L2 = 1, and a deterministic Newton solver. `flow_matched` uses only
  flow columns on exactly the same complete-case rows as `combined`;
  `flow_only` retains the larger all-flow-available descriptive sample.
- Features and the decision are known at `close[i]`. The target is
  `close[i+h] / close[i] - 1`: its interval starts at `close[i]` and ends
  strictly after *i* at `close[i+h]`; “up” means strictly positive.
- Fixed descriptive bins are normalized notional delta below -0.1, within
  [-0.1, 0.1], or above 0.1; trade speed relative to its strictly-prior
  trailing-300 median below 0.5, within [0.5, 2], or above 2; and 0.2%
  aggregate-depth imbalance below -0.2, within [-0.2, 0.2], or above 0.2.
  The flow/depth relation uses ±0.1 signs to label same-sign agreements,
  directional disagreements, and neutral/one-sided rows. The displayed
  descriptive intervals are 2,000-replicate UTC-day cluster-bootstrap
  percentile intervals with base seed 20260810.
- The fixed quote replay uses the May-fitted per-asset `combined` h1 score on
  independent June and July $100 folds against the exact
  `magnet_toxicity_inventory` baseline. A score below 0.45 disables the bid;
  above 0.55 disables the ask; inclusive boundaries leave both sides
  unchanged; missing or invalid required depth disables both. A score uses
  records no later than footprint *i* completion, changes only quotes after
  *i*, and those quotes are tested only against footprint *i+1* aggressor
  extrema. The gate does not change price, retained-side notional, costs,
  inventory cap, lifecycle, markouts, or terminal accounting.

### June validation and July held-out direction

The headline h1 ROC AUCs are:

| Asset | Split | `flow_only` | `flow_matched` | `combined` | `depth_only` |
|---|---|---:|---:|---:|---:|
| BTC | June validation | 0.536700 | 0.536524 | 0.536817 | 0.501776 |
| BTC | July held out | 0.539728 | 0.539650 | 0.539658 | 0.503019 |
| HYPE | June validation | 0.513396 | 0.513507 | 0.512191 | 0.503399 |
| HYPE | July held out | 0.511643 | 0.511412 | 0.510598 | 0.501974 |

BTC flow therefore has modest h1 ordering in both later months; HYPE is weak.
The fixed flow bins preserve this directional descriptive pattern more clearly
than the standalone speed bins. Speed does not show a stable standalone
direction effect across assets, months, and horizons.

The incremental-depth comparison is `combined` versus `flow_matched`, not
`flow_only`. On identical h1 rows, the AUC differences are +0.000293 (BTC
June), +0.000008 (BTC July), -0.001316 (HYPE June), and -0.000814 (HYPE July).
Together with depth-only AUCs near 0.5, this provides no broad evidence that
the aggregate-depth features add directional value to the matched flow model.

### Fixed quote-gate outcome and censoring

Only the two HYPE folds are valid paired full-fold comparisons:

| Variant | Paired folds | Fills | Cycles | PnL | Mean return | Worst MDD | h1 markout | h3 markout | h10 markout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 2 | 81,387 | 31,913 | -$138.4016 | -69.2008% | 84.5275% | -3.5438 bps | -3.5439 bps | -3.6279 bps |
| Gated | 2 | 81,029 | 31,773 | -$138.2146 | -69.1073% | 84.3678% | -3.5466 bps | -3.5493 bps | -3.6219 bps |

Gate minus baseline on those paired HYPE folds is 0.0935 percentage points of
mean return and $0.1870 of PnL, but h1 markout is slightly worse by 0.0028 bps
and both variants lose heavily under the proxy. This does not support the
gate.

BTC is not a full-fold comparison. The baseline completed June and July, but
the gated variant breached the inventory cap in both months. Every BTC
cross-variant delta is therefore null. The gated BTC fill, turnover, fee, and
markout records are censored prefixes through the first breach, not completed
performance, and are not pooled with the paired HYPE outcome.

### Audit findings and corrections

1. **Matched comparator:** the initial incremental-depth reading compared
   `combined` with all-available-row `flow_only`. The correction added and
   regenerated `flow_matched`, fitted and evaluated on exactly the combined
   complete-case May/June/July rows. Only that comparison supports the
   incremental-depth conclusion above.
2. **Target and quote timing:** shorthand could be read as placing the target
   wholly after the decision or applying a score within footprint *i*. The
   corrected wording states that returns begin at `close[i]` and end strictly
   later at `close[i+h]`, while the frozen score can change only quotes after
   *i* and the fill proxy examines only *i+1*.
3. **Censoring scopes:** an initial aggregate mixed completed folds with
   cap-rejected prefixes. The correction reports full-fold deltas only where
   both variants complete the same asset/month fold, separates rejected-prefix
   activity, and leaves all BTC gate comparisons null. The valid paired scope
   is HYPE June and July only.

### Artifacts and reproduction

From `/home/dev/dev/lab/pair`:

```bash
/home/dev/.venvs/dev/bin/python flow_speed_depth_behavior.py \
  --footprint-cache /home/dev/.cache/momentum_portfolio/btc_hype_footprint300_v3.npz \
  --depth-cache /home/dev/.cache/momentum_portfolio/btc_hype_band_depth.npz \
  --manifest-fingerprint a48580ae89300086a429dbaf8fdaad25fa9f71f111202edfa3e485c382f52021 \
  --depth-source-fingerprint 413efdeaec18a542bc5da9767e92c8df75cbb7c4c54f79823f359d483274537f \
  --output-dir .
/home/dev/.venvs/dev/bin/python footprint_direction.py \
  --footprint-cache /home/dev/.cache/momentum_portfolio/btc_hype_footprint300_v3.npz \
  --depth-cache /home/dev/.cache/momentum_portfolio/btc_hype_band_depth.npz \
  --output-json footprint_direction_study.json \
  --output-markdown FOOTPRINT_DIRECTION_STUDY.md
/home/dev/.venvs/dev/bin/python directional_pingpong_study.py \
  --footprint-cache-path /home/dev/.cache/momentum_portfolio/btc_hype_footprint300_v3.npz \
  --depth-cache-path /home/dev/.cache/momentum_portfolio/btc_hype_band_depth.npz \
  --footprint-manifest-fingerprint a48580ae89300086a429dbaf8fdaad25fa9f71f111202edfa3e485c382f52021 \
  --depth-source-fingerprint 413efdeaec18a542bc5da9767e92c8df75cbb7c4c54f79823f359d483274537f \
  --output-dir .
```

Authoritative outputs are `flow_speed_depth_behavior.json` and
`FLOW_SPEED_DEPTH_BEHAVIOR.md`; `footprint_direction_study.json` and
`FOOTPRINT_DIRECTION_STUDY.md`; `directional_pingpong_study.json` and
`DIRECTIONAL_PINGPONG_STUDY.md`; and the consolidated
`FLOW_SPEED_DEPTH_DIRECTION_RESEARCH.md`.