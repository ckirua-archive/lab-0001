from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pytest

from edge_res.um_range_ingest import ingest_um_range, iter_utc_days, main


SYMBOL = "BTCUSDT"
OUTPUT = Path("um-data")


def _report(day: date, *, missing: str | None = None) -> dict[str, object]:
    return {
        "symbol": SYMBOL,
        "day": day.isoformat(),
        "datasets": {
            dataset: {"status": "missing" if dataset == missing else "available"}
            for dataset in ("aggTrades", "bookDepth", "liquidationSnapshot")
        },
    }


def _argv(start_day: str, end_day: str) -> list[str]:
    return [
        "--symbol",
        SYMBOL,
        "--start-day",
        start_day,
        "--end-day",
        end_day,
        "--output",
        str(OUTPUT),
    ]


def test_iter_utc_days_includes_both_range_bounds() -> None:
    assert list(iter_utc_days(date(2024, 3, 9), date(2024, 3, 11))) == [
        date(2024, 3, 9),
        date(2024, 3, 10),
        date(2024, 3, 11),
    ]

    with pytest.raises(ValueError, match="start-day"):
        list(iter_utc_days(date(2024, 3, 11), date(2024, 3, 9)))


def test_ingest_um_range_calls_each_day_in_chronological_order() -> None:
    called_days: list[date] = []

    def ingest_day(symbol: str, day: date, output: Path) -> tuple[dict[str, object], bool]:
        assert symbol == SYMBOL
        assert output == OUTPUT
        called_days.append(day)
        return _report(day), False

    reports, failed = ingest_um_range(
        SYMBOL,
        date(2024, 3, 9),
        date(2024, 3, 11),
        OUTPUT,
        ingest_day=ingest_day,
    )

    assert called_days == [date(2024, 3, 9), date(2024, 3, 10), date(2024, 3, 11)]
    assert [report["day"] for report in reports] == [day.isoformat() for day in called_days]
    assert failed is False


def test_main_continues_when_liquidation_archive_is_missing(capsys) -> None:
    called_days: list[date] = []

    def ingest_day(_symbol: str, day: date, _output: Path) -> tuple[dict[str, object], bool]:
        called_days.append(day)
        return _report(day, missing="liquidationSnapshot"), False

    status = main(_argv("2024-03-09", "2024-03-10"), ingest_day=ingest_day)

    assert status == 0
    assert called_days == [date(2024, 3, 9), date(2024, 3, 10)]
    reports = json.loads(capsys.readouterr().out)
    assert [report["datasets"]["liquidationSnapshot"]["status"] for report in reports] == [
        "missing",
        "missing",
    ]


def test_main_fails_when_required_archive_is_missing(capsys) -> None:
    def ingest_day(_symbol: str, day: date, _output: Path) -> tuple[dict[str, object], bool]:
        return _report(day, missing="bookDepth"), False

    status = main(_argv("2024-03-09", "2024-03-09"), ingest_day=ingest_day)

    assert status == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["datasets"]["bookDepth"]["status"] == "missing"
    assert "required archive data" in captured.err
