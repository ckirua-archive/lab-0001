from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import polars as pl

from edge_res.um_ingest import main
from edge_res.um_parsers import (
    parse_um_aggregate_trades,
    parse_um_book_depth,
    parse_um_liquidation_snapshot,
)
from edge_res.um_vision import UmVisionArchive, UmVisionArchiveStatus


DAY = date(2024, 3, 9)
SYMBOL = "BTCUSDT"
DATASETS = ("aggTrades", "bookDepth", "liquidationSnapshot")
PAYLOADS = {
    "aggTrades": b"1,68000.25,0.125,1,1,1710000000123,False\n",
    "bookDepth": b"2024-03-09 16:00:01,-1,2.5,170000\n",
    "liquidationSnapshot": b"1710000000123,SELL,LIMIT,IOC,0.25,68000.5,67999.9,FILLED,0.25,0.25\n",
}
PARSERS = {
    "aggTrades": parse_um_aggregate_trades,
    "bookDepth": parse_um_book_depth,
    "liquidationSnapshot": parse_um_liquidation_snapshot,
}


def _available(dataset: str) -> UmVisionArchive:
    return UmVisionArchive(
        url=f"https://example.test/{dataset}.zip",
        symbol=SYMBOL,
        day=DAY,
        dataset=dataset,  # type: ignore[arg-type]
        status=UmVisionArchiveStatus.AVAILABLE,
        csv_bytes=PAYLOADS[dataset],
        member_name=f"{dataset}.csv",
    )


def _missing_liquidations() -> UmVisionArchive:
    return UmVisionArchive(
        url="https://example.test/liquidationSnapshot.zip",
        symbol=SYMBOL,
        day=DAY,
        dataset="liquidationSnapshot",
        status=UmVisionArchiveStatus.MISSING,
        csv_bytes=None,
        member_name=None,
    )


def _argv() -> list[str]:
    return ["--symbol", SYMBOL, "--day", DAY.isoformat(), "--output", "um-data"]


def test_main_ingests_all_available_archives_and_reports_each_dataset(capsys) -> None:
    fetched: list[str] = []
    written: dict[str, pl.DataFrame] = {}

    def fetcher(symbol: str, day: date, dataset: str) -> UmVisionArchive:
        assert (symbol, day) == (SYMBOL, DAY)
        fetched.append(dataset)
        return _available(dataset)

    def writer_for(dataset: str):
        def writer(output: Path, frame: pl.DataFrame) -> dict[str, int]:
            assert output == Path("um-data")
            written[dataset] = frame
            return {"rows_written": frame.height}

        return writer

    status = main(
        _argv(),
        fetcher=fetcher,
        parsers=PARSERS,
        writers={dataset: writer_for(dataset) for dataset in DATASETS},
    )

    assert status == 0
    assert fetched == list(DATASETS)
    assert set(written) == set(DATASETS)
    report = json.loads(capsys.readouterr().out)
    assert report["symbol"] == SYMBOL
    assert report["day"] == DAY.isoformat()
    for dataset in DATASETS:
        dataset_report = report["datasets"][dataset]
        assert dataset_report == {
            "status": "available",
            "rows_parsed": 1,
            "rows_written": 1,
            "url": f"https://example.test/{dataset}.zip",
        }


def test_main_reports_missing_liquidations_without_parsing_or_writing_them(capsys) -> None:
    parsed: list[str] = []
    written: list[str] = []

    def fetcher(_symbol: str, _day: date, dataset: str) -> UmVisionArchive:
        return _missing_liquidations() if dataset == "liquidationSnapshot" else _available(dataset)

    def parser_for(dataset: str):
        def parser(payload: bytes | str, symbol: str) -> pl.DataFrame:
            parsed.append(dataset)
            return PARSERS[dataset](payload, symbol)

        return parser

    def writer_for(dataset: str):
        def writer(_output: Path, frame: pl.DataFrame) -> dict[str, int]:
            written.append(dataset)
            return {"rows_written": frame.height}

        return writer

    status = main(
        _argv(),
        fetcher=fetcher,
        parsers={dataset: parser_for(dataset) for dataset in DATASETS},
        writers={dataset: writer_for(dataset) for dataset in DATASETS},
    )

    assert status == 0
    assert parsed == ["aggTrades", "bookDepth"]
    assert written == ["aggTrades", "bookDepth"]
    liquidation = json.loads(capsys.readouterr().out)["datasets"]["liquidationSnapshot"]
    assert liquidation == {
        "status": "missing",
        "rows_parsed": 0,
        "rows_written": 0,
        "url": "https://example.test/liquidationSnapshot.zip",
    }


def test_main_reports_parser_failure_and_continues_other_archives(capsys) -> None:
    fetched: list[str] = []
    written: list[str] = []

    def fetcher(_symbol: str, _day: date, dataset: str) -> UmVisionArchive:
        fetched.append(dataset)
        return _available(dataset)

    def broken_depth_parser(_payload: bytes | str, _symbol: str) -> pl.DataFrame:
        raise ValueError("unsupported depth CSV")

    def writer_for(dataset: str):
        def writer(_output: Path, frame: pl.DataFrame) -> dict[str, int]:
            written.append(dataset)
            return {"rows_written": frame.height}

        return writer

    status = main(
        _argv(),
        fetcher=fetcher,
        parsers={**PARSERS, "bookDepth": broken_depth_parser},
        writers={dataset: writer_for(dataset) for dataset in DATASETS},
    )

    assert status == 1
    assert fetched == list(DATASETS)
    assert written == ["aggTrades", "liquidationSnapshot"]
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    depth = report["datasets"]["bookDepth"]
    assert depth["status"] == "available"
    assert depth["rows_parsed"] == 0
    assert depth["rows_written"] == 0
    assert depth["error"] == "parser: unsupported depth CSV"
    assert "UM ingestion failed for bookDepth" in captured.err
