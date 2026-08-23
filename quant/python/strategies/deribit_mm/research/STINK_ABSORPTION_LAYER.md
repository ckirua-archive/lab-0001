# Deribit stink / absorption layer

**Verdict: FAIL.** Keep `deribit-mm-paper-stink` **disabled and inactive**. Deribit LIVE
remains OFF; Kraken LIVE and ETH Kraken work were not touched.

## Evidence

Native ClickHouse `deribit_btc` data (no MCP), `future:BTC-PERPETUAL`:

- 907,968 ten-level book snapshots at 250 ms and 120,538 tick trades.
- Full available period: 2026-08-06 10:32:28 UTC → 2026-08-11 09:00:21 UTC.
- Chronological, non-overlapping walk-forward:
  - train: Aug 6 10:32 → Aug 9 09:33, 1,738 events (534 stress)
  - validation: Aug 9 09:33 → Aug 10 09:14, 637 events (89 stress)
  - untouched holdout: Aug 10 09:14 → Aug 11 08:54, 1,032 events (229 stress)

An event is a same-sign aggressive cluster completed within 1.5 s, at least $250
of Deribit USD contracts, reaching displayed L2 and trading at least 10% of the
displayed consumed depth. Absorption is confirmed **two seconds later**, using only
then-known replenishment persistence, continuation, imbalance/OFI, spread, 60 s RV,
and five-second trade-sign concentration. Forward outcomes start at confirmation.

Deribit inverse-future `trades.size` is already USD contract notional. The previous
implementation incorrectly multiplied it by price.

## Event study

Positive return means reversion against the sweep.

| population | n | 1 s | 5 s | 15 s | 60 s | 60 s rebound | MFE / MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| all sweeps | 3,407 | -0.05 | -0.13 | -0.17 | -0.25 | 42.3% | +2.17 / -2.54 bps |
| persistence ≥ 0.50 | 1,112 | -0.01 | -0.02 | -0.06 | -0.11 | 44.0% | +2.27 / -2.43 bps |
| stress | 852 | -0.03 | +0.02 | +0.14 | +0.06 | 51.9% | +3.98 / -3.91 bps |
| normal | 2,555 | -0.06 | -0.18 | -0.27 | -0.35 | 39.1% | +1.56 / -2.09 bps |

Bootstrap 95% CIs are in `stink_absorption_summary.json`. The all-event 60 s CI is
[-0.39, -0.09] bps; absorption [-0.38, +0.16]; stress [-0.39, +0.51]. Absorption
reduces continuation toxicity but does not establish a fee-sized reversal edge.

## Learned rule (least bad, not deployable)

Training inferred a reachable band of **1–3 bps**, not 25–120 bps. The
validation-selected candidate used:

- sweep ≥ $60,837.50, at least three displayed levels
- replenishment persistence ≥ 0.75 and same-sign share ≥ 0.55
- continuation ≤ 1.0 × causal 60 s RV
- recent wick anchor, clamped to 1–3 bps
- pull an unfilled quote when continuation exceeds 1.25 × RV
- 60 s maximum dwell and 4 bps maker rebound target
- quality-scaled size, capped by portfolio delta room; reduce-only closes preserved

This is the least-negative candidate, not a robust optimum. No positive stable
train/validation neighborhood appeared. The strategy implementation exposes the
causal gate, adaptive clamps, continuation cancellation, and portfolio-aware sizing,
but LIVE remains default OFF and the failed candidate is not enabled.

## Conservative holdout

Orders become active after 150 ms. A touch is **not** a fill: displayed queue at the
price (or median top-five queue when absent) plus the $10 order must be consumed by
eligible aggressor trades. Rebound exits also require queue consumption. Unresolved
positions are marked at 60 s with maker entry plus taker exit fees.

| arm | coverage | fills / rate | fee-adjusted USD | mean net | 5 s / 15 s markout | max DD | normal / stress USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| no outer | 0% | 0 | 0.000 | n/a | n/a | 0.000 | 0 / 0 |
| existing 25–120 composite | 18.5% | 0 / 0% | 0.000 | n/a | n/a | 0.000 | 0 / 0 |
| simple sweep boundary | 57.7% | 210 / 35.3% | -1.519 | -7.23 bps | -0.73 / -1.48 | -1.519 | -1.018 / -0.501 |
| tuned sweep/absorption | 7.9% | 21 / 25.6% | -0.160 | -7.64 bps | -1.22 / -1.48 | -0.160 | -0.134 / -0.026 |

The tuned layer had one maker-TP exit and 17 pre-fill continuation cancellations.
Its one-clip maximum inventory was about 0.000157 BTC and positions were closed by
the simulation horizon. Fees alone are 3 bps for maker/maker or 5 bps for the
conservative maker/taker fallback; observed reversion is far smaller.

## Leakage and limitations

- Thresholds, distance quantiles, anchor, and cancellation rule use train only;
  validation chooses a candidate; holdout is evaluated once.
- Event features use timestamps strictly before confirmation. Tests poison future
  observations to verify they cannot change the gate.
- Available history is only 4.9 days. It includes 852 high-RV events but not multiple
  independent market cycles. That limits regime-level confidence and strengthens,
  rather than weakens, the FAIL decision.
- The queue model is conservative but still cannot recover private order priority or
  hidden liquidity.

## Reproduce

```bash
cd /home/dev/dev/lab/deribit
/home/dev/.venvs/dev/bin/python research/run_stink_absorption_sim.py
PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \
  /home/dev/.venvs/dev/bin/python -m pytest tests/test_stink_absorption.py -q
```

Artifacts:

- `research/stink_absorption_summary.json`
- `research/stink_absorption_events.csv`
- `research/stink_absorption_event_study.png`
- `research/stink_absorption_equity.png`
- `notebooks/stink_absorption_layer.ipynb`
