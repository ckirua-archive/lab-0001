from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from edge_res.ingest import main


UTC = timezone.utc


def _trades() -> pl.DataFrame:
    return pl.DataFrame({"symbol": ["BTCUSDT"], "trade_id": [1]})


def test_main_fetches_explicit_utc_range_writes_and_reports_summary(capsys) -> None:
    captured: dict[str, object] = {}
    trades = _trades()

    def fetcher(symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
        captured["symbol"] = symbol
        captured["start"] = start
        captured["end"] = end
        return trades

    def writer(output: Path, downloaded: pl.DataFrame) -> dict[str, int]:
        captured["output"] = output
        captured["trades"] = downloaded
        return {"inserted_rows": 1, "duplicate_rows": 0}

    status = main(
        [
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-01T02:00:00+02:00",
            "--end",
            "2026-01-01T01:30:00Z",
            "--output",
            "raw-trades",
        ],
        fetcher=fetcher,
        writer=writer,
    )

    assert status == 0
    assert captured["symbol"] == "BTCUSDT"
    assert captured["start"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert captured["end"] == datetime(2026, 1, 1, 1, 30, tzinfo=UTC)
    assert captured["output"] == Path("raw-trades")
    assert captured["trades"] is trades
    assert capsys.readouterr().out == '{"duplicate_rows":0,"inserted_rows":1}\n'


def test_main_rejects_unaware_or_non_increasing_range(capsys) -> None:
    calls: list[object] = []

    def fetcher(*_args: object) -> pl.DataFrame:
        calls.append("fetch")
        return _trades()

    status = main(
        [
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-01T00:00:00",
            "--end",
            "2026-01-01T01:00:00Z",
            "--output",
            "raw-trades",
        ],
        fetcher=fetcher,
    )

    assert status == 2
    assert calls == []
    assert "must include a timezone offset or Z suffix" in capsys.readouterr().err

    status = main(
        [
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-01T01:00:00Z",
            "--end",
            "2026-01-01T01:00:00Z",
            "--output",
            "raw-trades",
        ],
        fetcher=fetcher,
    )

    assert status == 2
    assert calls == []
    assert "--start must be earlier than --end" in capsys.readouterr().err


def test_main_reports_download_and_storage_failures(capsys) -> None:
    def failing_fetcher(*_args: object) -> pl.DataFrame:
        raise RuntimeError("network unavailable")

    status = main(
        [
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-01T00:00:00Z",
            "--end",
            "2026-01-01T01:00:00Z",
            "--output",
            "raw-trades",
        ],
        fetcher=failing_fetcher,
    )

    assert status == 1
    assert "download failed: network unavailable" in capsys.readouterr().err

    def failing_writer(*_args: object) -> dict[str, int]:
        raise OSError("disk full")

    status = main(
        [
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-01T00:00:00Z",
            "--end",
            "2026-01-01T01:00:00Z",
            "--output",
            "raw-trades",
        ],
        fetcher=lambda *_args: _trades(),
        writer=failing_writer,
    )

    assert status == 1
    assert "storage failed: disk full" in capsys.readouterr().err
