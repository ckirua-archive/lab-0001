# HYPEUSDT Market-Making Research Program

## Decision status

**No deployable market-making strategy is supported by these artifacts.** Every configuration in the five-fold aggregate-band filter study is explicitly rejected. The only positive aggregate outcomes elsewhere are exploratory sensitivity observations under the same fill assumption; they are tentative leads, not acceptance evidence.

Most importantly, this work **MUST NOT be interpreted as a queue-accurate HFT replay**. It is an aggregate-band, snapshot-cadence approximation. It cannot establish executable fill probability, latency competitiveness, or queue priority.

## Market data: available schema and hard limits

Binance Vision USD-M Futures daily `bookDepth` archives were confirmed for BTCUSDT and HYPEUSDT. The HYPEUSDT rows use:

```text
timestamp,percentage,depth,notional
2026-03-31 00:00:08,-0.20,14479.83000000,532991.06551000
2026-03-31 00:00:08, 0.20,14432.91000000,532358.69170000
```

The cited HYPE day has 2,617 snapshots and twelve percentage bands per snapshot: bid-side -5, -4, -3, -2, -1, and -0.2%; ask-side +0.2, +1, +2, +3, +4, and +5%. This supports a low-frequency approximation: infer a reference from symmetric near bands, quote at supported bands, cap size by contemporaneous aggregate depth, and measure later markouts and inventory at snapshot cadence.

It does **not** contain exact price levels, order IDs, queue ordering, incremental book sequence IDs, adds/cancels, or the exact book state between snapshots. Consequently, the data cannot determine whether a posted order was ahead of, behind, or displaced by other resting orders. Any reported fill is a **band-depth proxy**, not an exchange-execution result.

## Common proxy and risk contract

The filter study uses a ±20 bp quote. At quote time, it uses the current `bookDepth` snapshot; trailing aggressive flow includes only `aggTrades` strictly before the quote timestamp; and volatility uses returns through that timestamp. Only `aggTrades` in the following snapshot interval can test the already-posted quote. A bid or ask proxy fill occurs only when post-quote aggressive trades through that band clear 0.1% (`0.001`) of displayed ±20 bp depth. The proxy charges a 1 bp maker fee. Remaining inventory is marked at the final fold mid; it is not assumed to have an unobserved terminal liquidation.

The five-fold study contract starts each disjoint UTC day flat with $100 equity, a 2x leverage / $200 gross-notional cap, volatility/risk-budget sizing, and a $3 daily equity stop. The sensitivity artifact also fixes $100 equity, 20 bp quotes, 0.001 queue fraction, and 1 bp maker fee. The 30-day risk artifact records $100 equity, 2x leverage, risk sizing, and a $3 daily-loss setting. These are modeled constraints and assumptions, not evidence of live exchange risk control.

The 30-day risk artifact reports a total of -$41.1578, 11 positive days out of 30, maximum drawdown -$45.0494, and ending equity $58.8422. Its individual rows include losses below -$3 (for example, -$7.7783 on 2026-03-02); therefore the artifact's recorded $3 setting must not be represented as an observed hard daily-loss bound without further implementation evidence.

## Causal five-fold filter experiment

Folds are 2026-03-27 through 2026-03-31. The acceptance screen is positive aggregate PnL **and** at least four positive independent daily folds after modeled fees. It is only a rejection/triage screen for the aggregate-band proxy; passing it would still not establish L3-executable profitability.

| Configuration | Rule added to the proxy | Aggregate PnL | Positive folds | Worst fold | Aggregate chronological drawdown | Fills | Status |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | None | -$5.0026 | 2/5 | -$3.0436 | -$5.5291 | 393 | **REJECT** |
| `depth_imbalance_20pct` | Suppress bids at <= -20% ±20 bp depth imbalance; asks at >= +20% | -$12.9398 | 0/5 | -$3.3207 | -$12.9398 | 160 | **REJECT** |
| `flow_30s_35pct` | Use prior-only 30 s signed aggressive-quantity share; suppress bids <= -35%, asks >= +35% | -$6.6624 | 1/5 | -$3.1316 | -$6.6624 | 227 | **REJECT** |
| `volatility_30snap_25bps` | Suppress both sides when trailing 30-snapshot realized log-return volatility >= 25 bp | +$2.4506 | 3/5 | -$3.0250 | -$3.0250 | 48 | **REJECT** |
| `combined_depth_flow_vol` | Apply all three fixed suppressions | -$2.7548 | 1/5 | -$2.2192 | -$3.3862 | 23 | **REJECT** |

### Fold-level results

Values are PnL in USDT; parenthetical values are maximum drawdown in USDT. Fill counts follow each PnL/drawdown pair.

| Configuration | 2026-03-27 | 2026-03-28 | 2026-03-29 | 2026-03-30 | 2026-03-31 |
|---|---:|---:|---:|---:|---:|
| baseline | -3.0334 (-3.3179); 53 | -2.3141 (-2.5486); 68 | +2.8621 (-0.9277); 66 | -3.0436 (-3.3600); 24 | +0.5264 (-2.8875); 182 |
| `depth_imbalance_20pct` | -3.1743 (-3.3471); 31 | -0.2221 (-3.1685); 48 | -3.3207 (-4.0914); 27 | -3.1575 (-3.4415); 17 | -3.0653 (-4.4330); 37 |
| `flow_30s_35pct` | -1.2545 (-2.6167); 84 | -0.5760 (-1.1055); 42 | +1.3423 (-0.9658); 52 | -3.0426 (-3.2008); 13 | -3.1316 (-3.3420); 36 |
| `volatility_30snap_25bps` | -0.5045 (-0.9886); 7 | +0.0737 (-2.3596); 17 | +1.5578 (-0.8623); 8 | +4.3486 (-2.7042); 12 | -3.0250 (-3.9760); 4 |
| `combined_depth_flow_vol` | -0.2896 (-1.5005); 1 | -0.8773 (-2.3389); 10 | -2.2192 (-2.5706); 4 | +0.7171 (-0.7535); 5 | -0.0857 (-3.3825); 3 |

The volatility-only configuration is the closest result by aggregate PnL, but it fails the required four-positive-fold criterion (3/5) and produces only 48 proxy fills. It remains **rejected**, not a candidate for deployment. Combining filters lowers the loss relative to the baseline but still fails the screen and leaves only 23 proxy fills.

## Additional model and parameter evidence

### Inventory-limit sensitivity: tentative only

The seven-day sensitivity run covers 2026-03-25 through 2026-03-31 and labels the tested inventory limits 1.0, 2.0, 4.0, and 5.0. Its queue fraction is explicitly an execution assumption rather than an optimized parameter.

| Inventory limit | Total PnL | Mean daily PnL | Positive days | Proxy fills | Interpretation |
|---:|---:|---:|---:|---:|---|
| 1.0 | -$0.9004 | -$0.1286 | 3/7 | 611 | Unpromising in this window |
| 2.0 | -$3.9746 | -$0.5678 | 2/7 | 722 | Unpromising in this window |
| 4.0 | +$7.0689 | +$1.0098 | 4/7 | 829 | Tentative sensitivity lead only |
| 5.0 | +$13.6822 | +$1.9546 | 5/7 | 859 | Tentative sensitivity lead only |

The positive 4.0 and 5.0 outcomes are neither an independent held-out validation nor queue-accurate execution evidence. They conflict with the broader negative artifacts sufficiently that they must not be upgraded to an accepted configuration.

### Autoresearch: all tested train/holdout pairs are negative

The autoresearch artifact evaluates eight combinations of a daily-loss setting (2.0 or 3.0 USDC) and imbalance filter (0, 0.05, 0.1, or 0.2). It uses 15 train days (2026-03-02 to 2026-03-16) and 15 holdout days (2026-03-17 to 2026-03-31), with equity 100, leverage 2, and queue fraction 0.001 fixed.

| Daily-loss setting | Imbalance filter | Train total (positive days) | Holdout total (positive days) | Result |
|---:|---:|---:|---:|---|
| 2.0 | 0.00 | -$8.7393 (5/15) | -$13.8507 (4/15) | Rejected by negative train and holdout |
| 2.0 | 0.05 | -$4.0336 (7/15) | -$18.6546 (3/15) | Selected by the artifact, but rejected by negative holdout |
| 2.0 | 0.10 | -$4.8809 (7/15) | -$18.3964 (2/15) | Rejected |
| 2.0 | 0.20 | -$13.9875 (5/15) | -$19.2748 (1/15) | Rejected |
| 3.0 | 0.00 | -$11.2738 (5/15) | -$15.3526 (5/15) | Rejected |
| 3.0 | 0.05 | -$12.4975 (7/15) | -$25.1631 (3/15) | Rejected |
| 3.0 | 0.10 | -$10.5822 (8/15) | -$23.5446 (3/15) | Rejected |
| 3.0 | 0.20 | -$15.1579 (6/15) | -$28.7661 (1/15) | Rejected |

The artifact identifies daily-loss setting 2.0 and imbalance filter 0.05 as its selected configuration because it has the least-negative training total. Its holdout is -$18.6546 with only 3/15 positive days. Selection is therefore not validation.

## Reproducibility and audit boundary

The following commands reproduce inspection of the exact evidence artifacts used here; they do **not** rerun an exchange simulation:

```bash
cd /home/dev/dev/lab
sed -n '1,220p' pair/MARKET_MAKING_DATA_REQUIREMENTS.md
sed -n '1,260p' pair/DEPTH_FILTER_STUDY.md
python3 -m json.tool pair/depth_filter_study.json
python3 -m json.tool pair/hype_band_mm_sensitivity.json
python3 -m json.tool pair/hype_band_mm_risk_month.json
python3 -m json.tool pair/hype_mm_autoresearch.json
```

No study-runner command, raw archive checksum, or event-level L2/L3 input is identified in the supplied artifacts. It would be unsupported to invent a command that claims to reproduce their PnL. Reproduction of the *reported conclusions* is limited to auditing the supplied Markdown and JSON; reproduction of the *experiments* requires the missing runner and raw inputs.

## Next evidence-required experiment

Run one pre-registered, strictly out-of-sample experiment with the $100 starting equity, 2x/$200 gross-notional cap, explicitly implemented daily-loss behavior, fee schedule, and terminal inventory treatment recorded before execution. To test execution rather than only a proxy, collect a sequence-complete incremental L2/L3 feed (including exact prices, sizes, adds, cancels, sequence IDs, and timestamps) together with submitted quote timestamps, exchange acknowledgements, cancellations, fills, and aggressor trades.

Use that evidence to replay each actual quote with measured latency and queue position, then compare observed fills and markouts against the 0.1%-of-band-depth proxy by side, band, and volatility/flow regime. Report fill calibration, realized fees/rebates, inventory, markouts, realized and marked PnL, drawdown, and all risk-stop events on a locked holdout. Until this evidence exists, the aggregate-band replay remains a research triage tool and **not** an executable or queue-accurate HFT result.
