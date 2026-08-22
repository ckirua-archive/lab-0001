# Feed requirements — Binance mid + Deribit tape (align to distributed stack)

**Date:** 2026-08-20  
**LIVE unchanged.** Coordinate with tape agent — do not fork a second gateway architecture.

## Already landed (tape agent)

| Piece | Path |
|-------|------|
| Tape service | `deribit_mm/tape/` (`ws` → buffer → unix JSON-RPC bus) |
| Default sock | `unix:///tmp/deribit-mm-tape.sock` (`DERIBIT_MM_TAPE_URL`) |
| Unit | `deploy/deribit-mm-tape.service` |
| Runner attach | `TapeClient` when `DERIBIT_MM_TAPE=1` / URL set |
| Print model | `tape.models.PrintEvent` ≡ toxicity `TradePrint` fields |

Cartea paper already consumes `recent_prints` (cursor drain). Toxicity paper should use **`recent_window`** (full TTL) — runner does this when `DERIBIT_MM_TOXICITY=1`.

## Status (2026-08-21)

**Shipped:** Binance USDM mid on tape bus (`recent_binance_mid`) + `fills_markouts` logger.

## Previously needed (archive)

### 1. Markout logger (toxicity + Cartea promote)

| Item | Spec |
|------|------|
| Table | e.g. `deribit_mm.fill_markouts` |
| Keys | `trade_id` / `(instrument, ts, side)` join to clean maker fills |
| Columns | mid_at_fill, mid_1s, mid_5s, mid_30s, signed_markout_bps, fee_bps |
| Optional | `tox_pred`, `tox_no_trade_side`, `mo_alpha`, `widen_bps` at quote time |

Until this exists: paper-toxicity may soak for smoke, but **cannot** promote vs Cartea.

### 2. Binance USDM mid for basis — **SHIPPED**

Engine accepts `binance_mid=` when `DERIBIT_MM_BASIS_FEATURES=1`.

**Implemented:**

1. `deribit-mm-tape` embeds Binance USDM `bookTicker` WS (BTCUSDT).
2. Bus RPC `recent_binance_mid` returns `{symbol, ts, mid, bid, ask, bid_sz, ask_sz, …}`.
3. Runner (paper-basis) reads latest mid and passes kwargs — **no Binance WS inside LIVE runner**.

**Research fallback (already used in sims):** ClickHouse `binance.book_snapshots` BTCUSDT mid.

**Do not:** flip LIVE `BASIS_FEATURES`; open Binance sockets inside `deribit-mm.service`.

### 3. Mid samples for toxicity `ret_1`

Today engine falls back to a single `MidSample` from local BBO when `recent_mids` is empty (jump≈0 unless prints alone fire). Optional tape extension: publish mid ticks on the bus; runner passes `recent_mids=`.

## Paper units (scaffolded, not installed by this work)

| Unit | Flag | Feed dependency |
|------|------|-----------------|
| `deribit-mm-paper-toxicity` | `TOXICITY=1` + `TAPE=1` | Tape service **required**; markout for promote |
| `deribit-mm-paper-basis` | `BASIS_FEATURES=1` α=0.5 skew=0.05 | Binance mid on tape bus (**wired**) |

## TODOs left

1. ~~Binance mid bus RPC~~ done (`recent_binance_mid`).
2. ~~Markout async logger → CH~~ done (`fills_markouts`).
3. Optional: Deribit mid ticks on bus for toxicity `ret_1`.
4. Accumulate markout rows → re-run `run_toxicity_calibrate.py` before enabling paper-toxicity.
