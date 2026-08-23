# Tick MM Kraken PF — paper canary + promotion scorecard

**Strategy pin:** [`mm_prof/STRATEGY_SPEC.md`](../../mm_prof/STRATEGY_SPEC.md) `spec_version` **1.1.0**  
**Scorecard pin:** [`mm_prof/SCORECARD.md`](../../mm_prof/SCORECARD.md) `scorecard_version` **1.0.0**  
**Unit:** `deploy/stink-quoter-tick-mm.service` — **paper default** (`STINK_TICK_MM_LIVE_ORDERS=0`)

## Architecture

| Feed | Role |
|------|------|
| Kraken PF ticker/book (`FuturesWsMarketFeed`) | Execution mid + quote wake |
| Binance UM trade + depth (`BinanceUmFeed`) | Profile VWAP/POC, H11 absorption proxy |
| mm_prof `build_quote_decision` | FV / skew / spread / inventory (spec 1.1.0) |
| `SmartOrderRouter` | Shared flex + pair lock with inventory-mm / stink |

Default pairs: `STINK_TICK_MM_PAIRS=PF_XBTUSD` (subset; expand after paper soak).

## E2E latency bench (B4)

Run isolated dry-run path timing (no REST submit ack):

```bash
PYTHONPATH=/home/dev/dev/lab/stink-quoter:/home/dev/dev/lab/mm_prof \
  python research/bench_tick_mm_latency.py --bursts 100
```

**Initial SLO (local path, ex-REST):**

| Stage | Target |
|-------|--------|
| Binance ingest → `build_quote_decision` | p99 < 5 ms |
| Decision → dry_run reconcile | p99 < 10 ms |
| Ticker wake → resting intent | p99 < 50 ms |

Structured logs on `tick_mm requote` lines include `submit_us` (router/gateway local only in paper).

Compare against inventory-mm Tier A baseline in [`INVENTORY_MM_KRAKEN.md`](INVENTORY_MM_KRAKEN.md).

## Paper canary scorecard (7d alongside inventory-mm)

Adapt mm_prof SCORECARD graduate/review/kill rows for live Kraken PF_ paper mode.
Fill the mode template each week; **do not enable live orders** until G-rows pass on paper logs.

| ID | Metric (live paper) | Operator | Threshold | Notes |
|----|---------------------|----------|-----------|-------|
| G5 | Adverse 5s (bps eq.) | ≤ | **0.50** | Markout vs Kraken mid after synthetic/paper fills |
| G6 | Fill ratio | ≥ | **0.05** | Resting quotes that would fill in shadow |
| G7 | Quote uptime | ≥ | **0.85** | Both sides posted per session |
| G8 | Inv. turnover / day | ∈ | **[2, 80]** | From gateway notify + local ledger |
| R1 | Adverse 5s | > | **0.35** | Freeze tune; investigate |
| R3 | tick-mm vs inventory-mm fill rate | diverge > **25%** rel. | Document; no live |
| K5 | Quote uptime | < | **0.50** for 2 sessions | Halt unit (`STINK_TICK_MM_KILL=1`) |

**Promotion gate (B4):**

1. 7d paper canary with `stink-quoter-tick-mm` + parallel `inventory-mm` — compare fill rate vs adverse selection.
2. E2E bench SLO pass on prod-class host (see above).
3. SCORECARD G1–G11 on shadow/paper exports (Sharpe rows still sim-held-out; ops rows from live logs).
4. Explicit ops sign-off before `STINK_TICK_MM_LIVE_ORDERS=1` (not enabled in this deliverable).

## Rollback

```bash
systemctl --user stop stink-quoter-tick-mm
# or
export STINK_TICK_MM_KILL=1
```

Pair overlap with inventory-mm: first claimant wins per minute bar via `PairLock`; prefer disjoint `STINK_TICK_MM_PAIRS` during canary.
