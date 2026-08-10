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
