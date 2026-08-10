# HYPEUSDT Aggregate-Band Depth Filter Study

## Scope and execution proxy

This is **not L3**. Binance Vision `bookDepth` reports aggregate depth at percentage bands, so the study cannot observe order priority, cancellations, queue position, or exact book state. It uses the existing aggregate-band proxy: at each depth snapshot, a ±20 bp quote can fill only if subsequent `aggTrades` through that band clear 0.1% of the displayed ±20 bp depth. A fill pays 1 bp maker fee. The fold ends with remaining inventory marked at the final mid (no invented terminal liquidation); that mark is a proxy assumption.

Each of five chronological, disjoint UTC daily folds starts flat with $100, a 2x ($200) gross-notional cap, volatility/risk-budget sizing from `mm_inventory.plan`, and a $3 daily equity stop. A quote at timestamp `t` uses the current depth snapshot, aggTrades strictly before `t` for flow, and returns through `t` for volatility. Trades in `[t, next_snapshot]` are used only to test the already-posted quote's fill proxy.

## Fixed configurations

- **baseline** — No additional quote suppression.
- **depth_imbalance_20pct** — Suppress bids when displayed -20 bp/+20 bp depth imbalance is <= -20%; suppress asks at >= +20%.
- **flow_30s_35pct** — Use only aggTrades strictly before the snapshot: suppress bids when trailing 30 s signed aggressive quantity share is <= -35%; suppress asks at >= +35%.
- **volatility_30snap_25bps** — Suppress both sides when trailing 30-snapshot realized log-return volatility is >= 25 bp.
- **combined_depth_flow_vol** — Apply all three fixed suppressions: 20% depth imbalance, 30 s 35% signed flow, and 30-snapshot 25 bp volatility.

## Results

### baseline — **REJECT**

| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 2026-03-27 | -3.0334 | -3.033% | -3.3179 (-3.318%) | 53 | 0 | 0 |
| 2026-03-28 | -2.3141 | -2.314% | -2.5486 (-2.549%) | 68 | 0 | 0 |
| 2026-03-29 | 2.8621 | 2.862% | -0.9277 (-0.928%) | 66 | 0 | 0 |
| 2026-03-30 | -3.0436 | -3.044% | -3.3600 (-3.360%) | 24 | 0 | 0 |
| 2026-03-31 | 0.5264 | 0.526% | -2.8875 (-2.887%) | 182 | 0 | 0 |

Total PnL: **-5.0026 USDT**; positive folds: **2/5**; worst fold: **-3.0436 USDT**; aggregate chronological-fold drawdown: **-5.5291 USDT**; fills: **393**; ending equity: **94.9974 USDT**.

### depth_imbalance_20pct — **REJECT**

| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 2026-03-27 | -3.1743 | -3.174% | -3.3471 (-3.347%) | 31 | 13 | 821 |
| 2026-03-28 | -0.2221 | -0.222% | -3.1685 (-3.169%) | 48 | 36 | 1696 |
| 2026-03-29 | -3.3207 | -3.321% | -4.0914 (-4.091%) | 27 | 22 | 1694 |
| 2026-03-30 | -3.1575 | -3.157% | -3.4415 (-3.441%) | 17 | 2 | 40 |
| 2026-03-31 | -3.0653 | -3.065% | -4.4330 (-4.433%) | 37 | 4 | 729 |

Total PnL: **-12.9398 USDT**; positive folds: **0/5**; worst fold: **-3.3207 USDT**; aggregate chronological-fold drawdown: **-12.9398 USDT**; fills: **160**; ending equity: **87.0602 USDT**.

### flow_30s_35pct — **REJECT**

| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 2026-03-27 | -1.2545 | -1.254% | -2.6167 (-2.617%) | 84 | 732 | 794 |
| 2026-03-28 | -0.5760 | -0.576% | -1.1055 (-1.106%) | 42 | 699 | 820 |
| 2026-03-29 | 1.3423 | 1.342% | -0.9658 (-0.966%) | 52 | 884 | 666 |
| 2026-03-30 | -3.0426 | -3.043% | -3.2008 (-3.201%) | 13 | 14 | 18 |
| 2026-03-31 | -3.1316 | -3.132% | -3.3420 (-3.342%) | 36 | 293 | 276 |

Total PnL: **-6.6624 USDT**; positive folds: **1/5**; worst fold: **-3.1316 USDT**; aggregate chronological-fold drawdown: **-6.6624 USDT**; fills: **227**; ending equity: **93.3376 USDT**.

### volatility_30snap_25bps — **REJECT**

| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 2026-03-27 | -0.5045 | -0.505% | -0.9886 (-0.989%) | 7 | 2061 | 2061 |
| 2026-03-28 | 0.0737 | 0.074% | -2.3596 (-2.360%) | 17 | 1555 | 1555 |
| 2026-03-29 | 1.5578 | 1.558% | -0.8623 (-0.862%) | 8 | 1410 | 1410 |
| 2026-03-30 | 4.3486 | 4.349% | -2.7042 (-2.704%) | 12 | 2376 | 2376 |
| 2026-03-31 | -3.0250 | -3.025% | -3.9760 (-3.976%) | 4 | 1074 | 1074 |

Total PnL: **2.4506 USDT**; positive folds: **3/5**; worst fold: **-3.0250 USDT**; aggregate chronological-fold drawdown: **-3.0250 USDT**; fills: **48**; ending equity: **102.4506 USDT**.

### combined_depth_flow_vol — **REJECT**

| Fold (UTC) | PnL (USDT) | Return | Max drawdown | Fills | Bid suppressed | Ask suppressed |
|---|---:|---:|---:|---:|---:|---:|
| 2026-03-27 | -0.2896 | -0.290% | -1.5005 (-1.501%) | 1 | 2860 | 4531 |
| 2026-03-28 | -0.8773 | -0.877% | -2.3389 (-2.339%) | 10 | 2290 | 4071 |
| 2026-03-29 | -2.2192 | -2.219% | -2.5706 (-2.571%) | 4 | 2317 | 3839 |
| 2026-03-30 | 0.7171 | 0.717% | -0.7535 (-0.753%) | 5 | 3164 | 4499 |
| 2026-03-31 | -0.0857 | -0.086% | -3.3825 (-3.383%) | 3 | 2958 | 4786 |

Total PnL: **-2.7548 USDT**; positive folds: **1/5**; worst fold: **-2.2192 USDT**; aggregate chronological-fold drawdown: **-3.3862 USDT**; fills: **23**; ending equity: **97.2452 USDT**.

## Conclusion

The stated ACCEPT screen requires positive aggregate PnL and at least four positive daily folds after the modeled fee. This is only a rejection/triage screen for an aggregate-band approximation; even an ACCEPT is not evidence of executable L3 market-making profitability.
