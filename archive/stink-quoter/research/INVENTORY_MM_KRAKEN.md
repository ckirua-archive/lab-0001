# Inventory MM Kraken PF — research scorecard

Generated: `2026-08-19T17:48:33.264837+00:00` · elapsed 47.5s

## MVP symbols

`PF_XBTUSD, PF_ETHUSD, PF_HYPEUSD` — Binance UM signals, Kraken PF execution sim.

## Windows

- Train: `2026-01-01` → `2026-02-15`
- Holdout: `2026-02-15` → `2026-04-01`

## Results (holdout)

| pair | cal net / dd | ll net / dd | dual_pass |
|------|--------------|-------------|-----------|
| PF_XBTUSD | -3.52 / 3.57 | -3.05 / 3.10 | False |

## Phase 4 — live10 expansion

After MVP shadow + paper soak passes, expand signals and sim to:

`PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD`

Steps:
1. Add pair to ``STINK_MM_PAIRS`` env and shadow runner.
2. Re-run this harness with ``--symbols`` full live10; LOO drop-one on holdout.
3. Retune ``max_inventory`` / ``quote_size`` per PF meta and flex headroom.
4. Enable UM ``!forceOrder@arr`` collector (see force_order_collector.py).

## Liquidation / forceOrder ingest (cheapest path)

Vision UM ``liquidationSnapshot`` returns 404 for 2026 train/holdout — do not rely on it.

**Cheapest live ingest:** subscribe Binance UM ``!forceOrder@arr`` (read-only public WS),
append JSONL or ClickHouse via ``stink_quoter/futures/inventory_mm/force_order_collector.py``.
Use events as reversal/accel overlay on OFIF magnets (not a replacement for tape OFIF).

Historical CM ``liquidationSnapshot`` exists through ~2024-10 only — mirror to mercat S3
if backtesting pre-2025 liq cascades; blocked for this window.

## Promotion gate

Dual-pass holdout: calibrated **and** live_like net ≥ 0 vs cash baseline, fills ≥ 20.
Shadow ≥30d or ≥500 scored bars before paper live orders.

### Research gate status — **NOT PASSED** (retune pending shadow history)

Holdout dual-pass must pass on all MVP pairs before live orders.
**Do not enable `STINK_MM_LIVE_ORDERS=1`** until research passes or documented override.

**Daily ops:** `deploy/mm_shadow_daily_check.sh` — JSONL line count, target stability, basis bps drift.

## Tier 1 latency + cadence (2026-08-19)

- **Gateway submit RTT:** `submit.futures.send_order` p50 ≈ **669 ms** (`http_backend=iouring`, count from live MM). p99 histogram saturated by one bad TSC sample — treat **~670 ms Kraken REST** as the ceiling; local unix RPC + WS-cached reads are µs–ms.
- **SHM audit (inventory-mm hot path):** `STINK_GATEWAY_SHM=1` — `open_orders` / `fills_since` via SHM (MM tracks resting locally + `PositionLedger` from fills_since on fill wake). `open_positions` REST reconcile every `STINK_MM_POSITION_RECONCILE_MIN` s (default 300). Router `flex_margin` TTL cache `STINK_PORTFOLIO_FLEX_CACHE_MS=1500`. Static lint: `pytest tests/test_mm_shm_hot_path.py`.
- **Tick-to-trade bench:** `python3 research/bench_mm_latency.py` — synthetic ticker burst; logs `drift_bps`, `coalesce_ms`, `submit_us`, `reconcile_us` on `mm requote` lines. Local SLO: wake→reconcile p99 < 5 ms (ex-REST).
- **Poll → event loop:** `--max-idle 5` heartbeat (replaces `--poll 1` bar-gated poll). Ticker/fill/bar events wake quoting; signals stay **1m bar** cadence.
- **Event-driven knobs:** `STINK_MM_EVENT_DRIVEN=1` (default); `STINK_MM_REQUOTE_MIN_MS=750` (≥ submit p50); `STINK_MM_MID_DRIFT_BPS=5`; `STINK_MM_MAX_IDLE_S=5`; `STINK_GATEWAY_SHM_NOTIFY=1` for fill wake. Logs emit `reason=ticker|bar|fill|idle`.
- **Live retune:** `basis15_tight` via drop-in `basis15-tight.conf`: `STINK_MM_BASIS_SKIP_BPS=15`, `STINK_MM_TIGHT_INVENTORY=1` (XBT/ETH 0.08, HYPE 0.04). `STINK_MM_LIVE_ORDERS=1` unchanged; shadow unit not touched.

### Event-driven rollout / rollback

1. Deploy code; smoke with `STINK_MM_EVENT_DRIVEN=0` (legacy bar+poll loop) if needed.
2. Flip `STINK_MM_EVENT_DRIVEN=1`, restart `stink-quoter-inventory-mm`.
3. Monitor `journalctl -u stink-quoter-inventory-mm -f` for `reason=ticker|bar|fill|idle` and requote rate ≤ `1000/REQUOTE_MIN_MS` per pair.
4. **Rollback:** set `STINK_MM_EVENT_DRIVEN=0`, restore `--poll` / `--max-idle` as desired, restart unit.

## Tier A+B ULL (2026-08-19)

### A1 — Gateway MD + resolve_mid

- `stink_quoter/futures/inventory_mm/mid_source.py`: `resolve_mid()` — gateway shm when `STINK_MD_VIA_GATEWAY=1`, picows fallback via `STINK_MD_FALLBACK_PICOWS=1` (default on).
- Drop-ins: `deploy/stink-quoter-gateway-cpp.service.d/md-via-gateway.conf`, `deploy/stink-quoter-inventory-mm.service.d/md-via-gateway.conf`.
- Soak gate: `deploy/md_shadow_1h.sh` — mid bps p99 **< 50** per pair.

### A2 — Hot-path RPC reduction

- Local position ledger in `inventory_mm/broker.py` (`apply_fill_wake` + `sync_positions_on_wake`).
- Router flex TTL cache: `STINK_PORTFOLIO_FLEX_CACHE_MS` (default 1500 ms) in `portfolio/risk.py`.
- SHM audit: `tests/test_mm_shm_audit.py`.

### A3 — Tick-to-trade instrumentation

- Bench: `gateway-cpp/bench/bench_mm_tick_to_trade.py`, `research/bench_mm_latency.py`.
- Structured logs: `mm requote … drift_bps= coalesce_ms= submit_us=`; Grafana notes in `research/GATEWAY_OPS.md`.

### B3 — Tick MM paper bot

- Package: `stink_quoter/futures/tick_mm/` (runner, engine, broker, event_loop, profile_bridge).
- Unit: `deploy/stink-quoter-tick-mm.service` — **`STINK_TICK_MM_LIVE_ORDERS=0`**.
- mm_prof pin: `STRATEGY_SPEC.md` `spec_version=1.1.0`.

### B4 — E2E bench + scorecard

- E2E hook: `bench_mm_tick_to_trade.py --mode tick_mm`.
- Live canary scorecard: adapt [`mm_prof/SCORECARD.md`](../../mm_prof/SCORECARD.md) graduate rows (G5 adverse ≤ 0.50 bps, G6 fill ≥ 0.05) for 7d paper alongside inventory-mm; document divergence before live orders.

**Prod flags (must stay off):** `STINK_FUTURES_WS_TRADING`, `STINK_TICK_MM_LIVE_ORDERS`.

## Tier B — tick MM bot (2026-08-19)

- **Package:** `stink_quoter/futures/tick_mm/` — runner, event loop, engine, broker wired to mm_prof `build_quote_decision` (`spec_version` **1.1.0**).
- **Unit:** `deploy/stink-quoter-tick-mm.service` — **paper only** (`STINK_TICK_MM_LIVE_ORDERS=0`, `STINK_TICK_MM_LIVE=0`).
- **E2E bench:** `research/bench_tick_mm_latency.py` — ticker/book update → dry_run reconcile; target e2e p99 **< 50 ms** ex-REST.
- **Promotion scorecard:** [`research/TICK_MM_KRAKEN.md`](TICK_MM_KRAKEN.md) — mm_prof SCORECARD thresholds adapted for 7d paper canary vs inventory-mm.

