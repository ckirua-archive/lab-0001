"""Fill-sink idempotency: a re-inserted fill must not produce a second row.

Covers both halves of the fix — the deterministic ``dedupe_key`` that the
ReplacingMergeTree now sorts on, and the on-disk watermark that stops a restart
replaying the window the gateway hands back.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm import clickhouse as kch
from deribit_mm import clickhouse as dch

MODULES = pytest.mark.parametrize("mod", [kch, dch], ids=["kraken", "deribit"])

VENUE_FILL = {
    "instrument": "PF_XBTUSD",
    "side": "buy",
    "price": 73_383.0,
    "amount": 10.0,
    "amount_btc": 0.000136,
    "order_id": "o-1",
    "trade_id": "53857cf5-d7f9-4e5a-bac4-8488864facf2",
    "src": "maker",
}


class FakeClient:
    """Stands in for clickhouse_driver.Client, collecting inserted tuples."""

    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []

    def execute(self, query: str, params: Any = None, settings: Any = None) -> list[Any]:
        if query.strip().upper().startswith("INSERT") and params:
            self.rows.extend(params)
        return []

    def disconnect(self) -> None:
        pass


def _emitter(mod: Any, tmp_path: Path) -> tuple[Any, FakeClient]:
    sink = mod.KrakenMmClickHouse() if mod is kch else mod.DeribitMmClickHouse()
    sink.host = "127.0.0.1"
    sink._schema_ok = True
    sink._watermark = mod.FillWatermark(path=tmp_path / "watermark.json")
    fake = FakeClient()
    sink._client = fake
    return sink, fake


def _replaced_rows(mod: Any, rows: list[tuple[Any, ...]]) -> set[tuple[Any, ...]]:
    """Rows that survive the ReplacingMergeTree, i.e. distinct sort keys."""
    cols = mod.FILL_INSERT_COLUMNS
    key_cols = [c.strip() for c in mod.FILLS_SORT_KEY.split(",")]
    idx = [cols.index(c) for c in key_cols]
    return {tuple(r[i] for i in idx) for r in rows}


@MODULES
def test_double_insert_of_same_fill_survives_as_one_row(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("KRAKEN_MM_CLICKHOUSE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    sink, fake = _emitter(mod, tmp_path)

    first = sink.insert_fills([dict(VENUE_FILL, ts=1_787_000_000.0)])
    # Same trade, replayed later — the poll that re-reads it stamps a fresh ts.
    second = sink.insert_fills([dict(VENUE_FILL, ts=1_787_044_670.0)])

    assert first == 1
    assert second == 0, "replayed fill must not be inserted again"
    assert len(fake.rows) == 1
    assert len(_replaced_rows(mod, fake.rows)) == 1


@MODULES
def test_duplicates_within_one_batch_collapse(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("KRAKEN_MM_CLICKHOUSE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    sink, fake = _emitter(mod, tmp_path)

    n = sink.insert_fills(
        [
            dict(VENUE_FILL, ts=1_787_000_000.0),
            dict(VENUE_FILL, ts=1_787_000_003.0),
            dict(VENUE_FILL, ts=1_787_000_009.0),
        ]
    )
    assert n == 1
    assert len(fake.rows) == 1


@MODULES
def test_watermark_survives_process_restart(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("KRAKEN_MM_CLICKHOUSE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    path = tmp_path / "watermark.json"

    sink, fake = _emitter(mod, tmp_path)
    sink._watermark = mod.FillWatermark(path=path)
    assert sink.insert_fills([dict(VENUE_FILL, ts=1_787_000_000.0)]) == 1

    # New process: fresh sink, fresh in-memory state, same state file on disk.
    restarted, fake2 = _emitter(mod, tmp_path)
    restarted._watermark = mod.FillWatermark(path=path)
    assert restarted.insert_fills([dict(VENUE_FILL, ts=1_787_044_670.0)]) == 0
    assert fake2.rows == []


@MODULES
def test_distinct_fills_are_kept(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("KRAKEN_MM_CLICKHOUSE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    sink, fake = _emitter(mod, tmp_path)

    n = sink.insert_fills(
        [
            dict(VENUE_FILL, ts=1_787_000_000.0, trade_id="tid-a"),
            dict(VENUE_FILL, ts=1_787_000_001.0, trade_id="tid-b"),
            dict(VENUE_FILL, ts=1_787_000_002.0, trade_id="tid-c"),
        ]
    )
    assert n == 3
    assert len(_replaced_rows(mod, fake.rows)) == 3


@MODULES
def test_venue_trade_id_keys_ignore_timestamp(mod: Any) -> None:
    early = mod.fill_dedupe_key(dict(VENUE_FILL, ts=1.0))
    late = mod.fill_dedupe_key(dict(VENUE_FILL, ts=99_999.0))
    assert early == late == "tid:53857cf5-d7f9-4e5a-bac4-8488864facf2|buy"


@MODULES
def test_synthetic_rows_key_on_content_not_label(mod: Any) -> None:
    """`flatten:` trade_ids are reason labels shared by every retry, not ids."""
    base = {
        "instrument": "BTC-25DEC26",
        "side": "buy",
        "price": 73_275.75,
        "amount": 10.0,
        "amount_btc": 1.2029999999999788e-05,
        "trade_id": "flatten:discrete_soft_pt:BTC-25DEC26",
        "src": "flatten",
    }
    repeat = mod.fill_dedupe_key(dict(base, ts=5.0))
    assert mod.fill_dedupe_key(dict(base, ts=900.0)) == repeat
    assert repeat.startswith("syn:")
    # A genuinely different flatten slice under the same label stays separate.
    assert mod.fill_dedupe_key(dict(base, amount_btc=9.9e-05)) != repeat


@MODULES
def test_size_delta_hint_is_not_treated_as_a_trade_id(mod: Any) -> None:
    """The notify hint is reused across instruments, so it cannot be the key."""
    a = mod.fill_dedupe_key(
        {"src": "size_delta", "instrument": "BTC-PERPETUAL", "side": "buy",
         "trade_id": "hint1", "amount_btc": 0.001}
    )
    b = mod.fill_dedupe_key(
        {"src": "size_delta", "instrument": "BTC-25DEC26", "side": "buy",
         "trade_id": "hint1", "amount_btc": 0.001}
    )
    assert a != b


@MODULES
def test_same_fill_under_two_fill_types_collapses(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kraken reports one fill as both `taker` and `takerAfterEdit`."""
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("KRAKEN_MM_CLICKHOUSE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    sink, fake = _emitter(mod, tmp_path)

    sink.insert_fills([dict(VENUE_FILL, ts=1_787_000_000.0, src="taker")])
    sink.insert_fills([dict(VENUE_FILL, ts=1_787_000_000.0, src="takerAfterEdit")])
    assert len(_replaced_rows(mod, fake.rows)) == 1


@MODULES
def test_flatten_reason_does_not_split_one_trade(mod: Any) -> None:
    """One flatten reported under two reasons ~200ms apart is still one trade."""
    base = {
        "src": "flatten",
        "instrument": "BTC-PERPETUAL",
        "side": "buy",
        "price": 73275.75,
        "amount": 20.0,
        "amount_btc": 0.000272854,
    }
    soft = mod.fill_dedupe_key(
        dict(base, trade_id="flatten:discrete_soft_pt:BTC-PERPETUAL")
    )
    hard = mod.fill_dedupe_key(
        dict(base, trade_id="flatten:max_net_delta:BTC-PERPETUAL")
    )
    assert soft == hard

    # Reason is the only thing ignored; instrument and size still separate events.
    other_inst = mod.fill_dedupe_key(
        dict(base, instrument="BTC-25DEC26",
             trade_id="flatten:max_net_delta:BTC-25DEC26")
    )
    resized = mod.fill_dedupe_key(
        dict(base, amount=40.0, trade_id="flatten:max_net_delta:BTC-PERPETUAL")
    )
    assert other_inst != soft
    assert resized != soft


def test_kraken_fill_ts_uses_venue_fill_time() -> None:
    """Kraken sends ISO `fillTime`; falling back to now() is what let ts wander."""
    row = kch.enrich_fill_row({**VENUE_FILL, "fillTime": "2026-08-20T23:37:50.873Z"})
    assert abs(float(row["ts"]) - 1_787_269_070.873) < 1e-3
    tup = kch.fill_to_tuple(row)
    assert tup is not None
    assert tup[0].year == 2026
