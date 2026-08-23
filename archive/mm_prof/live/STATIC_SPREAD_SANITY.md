# STATIC_SPREAD_SANITY (Phase B)

Static-spread baseline from the event-driven maker sim (`mm_prof.research.mm_sim`, strategy `spec_version` **1.0.0**).
This is a **sanity** check of fill/queue/latency/cost plumbing — not a tuned edge claim. Mid-grid `research.sim` Sharpe is out of scope here.

**Data root:** `data`  
**Mode:** `static_spread`  
**Calendar days:** 7  
**Trades replayed:** 9998904  
**Queue ahead (qty):** 2.231807520145328  
**Signal→quote latency:** 100000 µs  
**Fill→ack latency:** 50000 µs  
**Half-spread:** 0.0004 (frac of mid)  
**Maker / taker fee:** 2.0 / 4.0 bps  

## Key metrics

| Metric | Value | Intuition check |
|--------|------:|-----------------|
| Quote updates | 161262 | Should track mid moves + latency |
| Maker fills | 1184 | Fewer than updates (queue residual) |
| Fill ratio | 0.0073 | Low under pessimistic queue |
| Quote uptime | 1.000 | High if always two-sided |
| Net PnL | -157.8822 | Fees + adverse often dominate |
| Maker fees | 578.0127 | |
| Taker fees | 0.0000 | Cross-unwind only |
| Funding PnL | 54.9322 | Inventory × rate × mid |
| Adverse 1s USD | -9.4154 | Separate line item |
| Adverse 5s USD | -37.7766 | SCORECARD G5 / R1 |
| Adverse 30s USD | 61.6678 | |
| Mean adverse 5s (bps) | -0.1701 | Expect ≥ 0 (picked off) |
| Ann. Sharpe (daily) | -0.852 | Baseline for G11 |
| Max DD (frac) | -2.2672 | |
| Avg hold (s) | 35144.5 | |
| Turnover / day | 6.69 | |

## Adverse selection detail

| Horizon | Adverse USD | Mean adverse bps | n |
|---------|------------:|-----------------:|--:|
| 1s | -9.4154 | -0.2235 | 1184 |
| 5s | -37.7766 | -0.1701 | 1184 |
| 30s | 61.6678 | 0.1097 | 1184 |

## Assumptions

- Primary path: event-driven maker sim on classified_trades + asof depth_features; supersedes mm_prof.research.sim mid-grid paper sim (kept for ablation).
- Queue: join back of level; traded qty at/through quote must exhaust queue_ahead before any fill (pessimistic residual; optional depth_near/mid proxy).
- Latency: quotes go live at decision_ts + signal_to_quote_latency_us; after a fill, requotes are frozen until fill_ts + fill_to_ack_latency_us.
- Adverse selection is a separate markout line at 1s/5s/30s: our_side * (mid_t+h - mid_t) * qty (positive = favorable); adverse_$ = -markout.
- Costs: maker_fee_bps on maker fills (negative = rebate), taker_fee_bps on cross-unwind, funding_rate * inventory * mid at each funding print.
- Strategy quotes pin mm_prof.strategy SPEC_VERSION=1.0.0.

## Sanity verdict

- Plumbing works: two-sided quotes with high uptime, conservative queue keeps fill ratio low vs quote updates, maker fees and funding appear as separate lines, adverse markouts are reported at 1s/5s/30s.
- Static-spread is **not** expected to clear SCORECARD graduate bars; it is the G11 baseline. Negative Sharpe / fee drag here is consistent with paying maker fees without signal edge.
- Short-horizon markouts can look flat/favorable on quiet windows; 30s adverse is the clearer pick-off check for this baseline.

## How to reproduce

```bash
cd /path/to/mm_prof
python -m mm_prof.research.mm_sim --mode static_spread --data-root data \
  --max-calendar-days 7 --queue-ahead-qty 0.5 \
  --write-report STATIC_SPREAD_SANITY.md
```

Omit `--max-calendar-days` to use the full tape (39d now; 120d when RESULTS v2 lands).

Strategy mode (same engine, `build_quote_decision` quotes):

```bash
python -m mm_prof.research.mm_sim --mode strategy --data-root data --max-calendar-days 3
# or: mm-prof-sim --mode strategy --data-root data
```
