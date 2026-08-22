# data/clickhouse

Notes / schemas for strategy telemetry. Live writers live with
[`python/strategies/deribit_mm`](../../python/strategies/deribit_mm).

Do not put credentials here — use operator env / systemd `EnvironmentFile`.

## `fills` / `fills_markouts` deduplication

Both venues' fill sinks used to duplicate heavily. The tables were already
`ReplacingMergeTree`, but the sort key included `ts`, and `ts` was wall-clock at
insert time rather than the venue's trade timestamp — so every re-insert of the
same logical fill landed under a fresh key and survived the merge. Combined with
polling the same window on every tick and replaying it after a restart, this
produced large over-counts across every `src`.

One number from the original post-mortem needs correcting. It reported "3,666
`src=flatten` rows for 13 actual trades (~282x)". The 13 was `uniqExact(trade_id)`,
but a flatten `trade_id` is the label `flatten:<reason>:<instrument>` — 2 reasons
x 7 instruments = 13 possible labels no matter how many placements occurred. That
key under-counted as badly as the row count over-counted. Keying on content gives
**271** distinct flatten placements from 3,675 raw rows: a **13.6x** over-count,
not 282x.

The fix has three parts:

- **`dedupe_key` column.** `fill_dedupe_key()` in each venue's `clickhouse.py`
  derives a stable key: `trade_id + side` for real venue fills, and a content
  hash for synthetic rows (`flatten`, `size_delta`) where `trade_id` is a label
  rather than an identifier. The flatten label's *reason* is stripped before
  hashing, because one placement is sometimes reported under two reasons
  (`discrete_soft_pt` then `max_net_delta`) a few hundred ms apart.
- **Sort key.** `fills` orders by `(instrument, dedupe_key)` and
  `fills_markouts` by `(instrument, src, dedupe_key)`. `src` is deliberately
  *out* of the `fills` key so that a Kraken fill reported under both `taker` and
  `takerAfterEdit` collapses; it is *in* the markouts key so backfilled rows stay
  distinguishable from live-logged ones.
- **Watermark.** `FillWatermark` persists the high-water timestamp and recently
  seen keys to disk, so a restart does not replay its window. This makes the
  insert path idempotent before the rows ever reach ClickHouse.

`dedupe_key` carries a ClickHouse-side `DEFAULT` expression so a runner that
predates the change keeps inserting successfully; the server computes the key.
That matters because trading runners are not restarted for telemetry changes.

Read the tables with `FINAL` in analysis queries — `ReplacingMergeTree` only
guarantees dedupe after a merge.

### Migration

`tools/migrate_fills_dedupe.py` (`--apply` to write, `--table` to scope) creates
the new table, deduplicates history into it keeping the earliest `ts` per key,
and swaps names atomically. The original is retained as `*_raw_dupes` for audit
rather than dropped.

Regression coverage lives in
`python/strategies/kraken_mm/tests/test_clickhouse_dedupe.py` and
`lab/deribit/tests/test_clickhouse.py` (the latter needs
`PYTHONPATH=python/strategies`, since `lab/deribit` shadows the `deribit_mm`
package name).

## `kraken_mm.fills_markouts` wiring

This table was empty because nothing ever wrote to it — the earlier format-string
bug was genuinely fixed, but Kraken had no markout producer at all (no
`markout.py`, no `emit_markouts` call in the runner), unlike Deribit.

`kraken_mm/markout.py` provides the live logger. The runner wires it in
`MarketMakerRunner.run` / `_emit_fills_ch` (same pattern as Deribit): on each
new fill it schedules mid samples at 1/5/30s and inserts into
`kraken_mm.fills_markouts` with `live=1` when `KRAKEN_MM_LIVE_ORDERS=1`.
Enable/disable with `KRAKEN_MM_MARKOUT_LOG` (defaults on when ClickHouse is
configured). Offline recomputes still go through `tools/backfill_markouts.py`
and tag `src='backfill:*'`.
