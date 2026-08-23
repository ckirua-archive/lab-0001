"""Markout computation + pending completion."""

from __future__ import annotations

import time

import pytest

from deribit_mm.markout import MarkoutLogger, signed_markout_bps


def test_signed_markout_sides() -> None:
    assert signed_markout_bps(side="buy", mid_at_fill=200.0, mid_later=200.2) == pytest.approx(10.0)
    assert signed_markout_bps(side="sell", mid_at_fill=200.0, mid_later=199.8) == pytest.approx(10.0)


def test_markout_logger_completes(monkeypatch) -> None:
    monkeypatch.setenv("DERIBIT_MM_MARKOUT_LOG", "1")
    monkeypatch.setenv("DERIBIT_MM_CLICKHOUSE", "0")  # still schedule locally
    # Force enable via explicit MARKOUT_LOG=1 even if CH off — schedule_fills checks markout_log_enabled
    mids = {"BTC-PERPETUAL": 50000.0}
    emitted: list[dict] = []

    def mid_provider(name: str):
        return mids.get(name)

    logger = MarkoutLogger(
        mid_provider=mid_provider,
        horizons_s=(0.05, 0.1),
        poll_s=0.02,
    )

    def fake_emit(rows):
        emitted.extend(rows)

    monkeypatch.setattr(logger, "_emit", fake_emit)
    # Bypass CH gate for unit test
    monkeypatch.setattr(
        "deribit_mm.markout.markout_log_enabled", lambda: True
    )
    n = logger.schedule_fills(
        [
            {
                "ts": time.time() - 0.2,
                "instrument": "BTC-PERPETUAL",
                "side": "buy",
                "trade_id": "t-mark-1",
                "price": 49990.0,
                "amount": 10.0,
                "amount_btc": 0.0002,
                "fee_est_btc": 0.0,
                "src": "paper",
            }
        ],
        mids_by_instrument=mids,
        live=False,
    )
    assert n == 1
    # Advance mids and tick until complete
    mids["BTC-PERPETUAL"] = 50010.0
    for _ in range(50):
        logger._tick()
        if emitted:
            break
        time.sleep(0.02)
    assert emitted, "expected completed markout row"
    row = emitted[0]
    assert row["instrument"] == "BTC-PERPETUAL"
    assert row["live"] == 0
    assert row["mid_at_fill"] == pytest.approx(50000.0)
    assert row["markout_1s_bps"] is None or isinstance(row.get("markout_1s_bps"), (float, type(None)))
