# HIP-3 × Kraken TradFi — MM book + risk-free-only crosses

**LIVE untouched.** Research + paper replay only. Do not enable gateway
strategy units or `HIP3_KRAKEN_ARB_LIVE_ORDERS`.

## Operating frame (decision)

1. **Live-intended book:** long-timeframe **portfolio MM** across exchanges —
   seek passive fills at better prices.
2. **Arb legs:** only when **risk-free / locked** — displayed cross clears
   conservative RT costs with fresh quotes **and** verified contract identity.
3. **Statistical basis / CarryMM fade** of lagged-median dislocation remains
   **research-only** — not a live strategy book.

Call opportunistic displayed-cross “pseudo-arb” until identity + continuous
tape + OOS fill counts clear. Prior bakeoff: **neither Cross nor CarryMM
clears costs** on Tardis first-of-month samples.

## Gates progress

See [`PRE_OE_GATES.md`](PRE_OE_GATES.md) for done / blocked / next command.
Checklist identity table: [`contract_identity.md`](contract_identity.md).

| Gate | Intent |
|------|--------|
| Tape | Continuous paired WAL with **local receive** timestamps |
| Fees | Real account tiers / HIP-3 growth flags — do not assume discounts in OOS |
| Identity | Index, corp actions, hours, halts, funding period/units |
| OOS fills | Hundreds of fills under pessimistic queue/latency/fees on continuous tape |

## OOS bakeoff results (Tardis — Phase 1)

Harness: `research/run_oos_bakeoff.py`  
Latest: `research/out/oos_bakeoff_latest.json`

| Mode | Days OK | Fills | Fees USD | Mean final equity | Mean PnL |
|------|--------:|------:|---------:|------------------:|---------:|
| Cross | 12 | 4262 | ~661 | $9906.56 | −$93.44 |
| CarryMM | 12 | 4358 | ~672 | $9905.17 | −$94.83 |

**Verdict:** neither mode clears costs OOS on public first-of-month samples.
WAL continuous-tape path: `research/run_wal_bakeoff.py` (blocked until
derived BBO exists under `RWA_DERIVED_DIR`).

## Mapping

| Underlying | Kraken Futures | HIP-3 |
|------------|----------------|-------|
| AAPL … TSLA, NVDA, … | `PF_<TICKER>XUSD` | `xyz:<TICKER>` |
| EUR / GBP | `PF_EURUSD` / `PF_GBPUSD` | `xyz:EUR` / `xyz:GBP` |

Shared ticker ≠ proven legal identity. Kraken ISINs are typically MTF
wrappers (often ≠ listed equity ISIN).

## Execution sketch

| Mode | Rule | Book role |
|------|------|-----------|
| Cross | Two-leg taker only when **displayed** BBO gross ≥ RT cost (~15 bps), fresh quotes | Only arb path that can graduate to live |
| CarryMM / stat basis | Maker-HIP-3 / taker-Kraken on lagged-fair score | Research-only |

Stale opposite quote ⇒ no trade.

## Data caveats

- Synthetic equity is a pipeline check, not a backtest.
- Tardis public samples are first calendar days only (exchange timestamps).
- Prefer RWA WAL receive timestamps for latency-aware replay.
- Funding: live snapshot rates exist; **periods/units not normalized**.
- ClickHouse `kraken_eu` has **no** `PF_*XUSD` TradFi books.

## Explicit non-goals

- Enabling gateway / `HIP3_KRAKEN_ARB_LIVE_ORDERS`
- Force-green PnL via fee discounts or param hunting
- Treating smoke WAL segments as OOS evidence
