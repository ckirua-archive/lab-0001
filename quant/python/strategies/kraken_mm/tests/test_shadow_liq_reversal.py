from __future__ import annotations

from pathlib import Path

import pytest

from kraken_mm.shadow_liq_reversal import MUTATING_RPC_METHODS, ShadowLiqWorker
from kraken_mm.strategy.liq_reversal import LiqReversalConfig


def _worker(tmp_path: Path, **kwargs) -> ShadowLiqWorker:
    cfg = LiqReversalConfig(
        enabled=True,
        window_s=10.0,
        min_count=1,
        min_notional_btc_usd=1.0,
        min_notional_eth_usd=1.0,
    )
    return ShadowLiqWorker(
        output=tmp_path / "liq.jsonl",
        cfg=cfg,
        md=object(),
        **kwargs,
    )


def test_shadow_has_no_order_capability(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    worker = _worker(tmp_path)
    try:
        assert MUTATING_RPC_METHODS == ()
        assert not hasattr(worker, "gateway")
        for method in ("send_order", "edit_order", "cancel_order", "cancel_all_orders"):
            assert not hasattr(worker.md, method)
    finally:
        worker.sink.close()


def test_shadow_refuses_live_order_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    with pytest.raises(RuntimeError, match="LIVE"):
        _worker(tmp_path)


def test_ingest_um_force_order_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    worker = _worker(tmp_path)
    try:
        n = worker.ingest_ws_payload(
            {
                "e": "forceOrder",
                "o": {
                    "s": "BTCUSDT",
                    "S": "SELL",
                    "ap": "100",
                    "z": "20",
                    "T": 1_700_000_000_000,
                },
            },
            source="um",
        )
        assert n == 1
        decisions = worker.evaluate_all(now=1_700_000_000.0)
        assert decisions["XBT"]["armed"]
        assert decisions["XBT"]["regime"] == "cascade"
        assert decisions["XBT"]["withdraw_bid"]
    finally:
        worker.sink.close()


def test_cpp_jsonl_path_and_tail_knob(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kraken_mm.shadow_liq_reversal import _env_truthy, cpp_force_order_jsonl_path

    monkeypatch.delenv("BINANCE_MD_JSONL", raising=False)
    monkeypatch.delenv("BINANCE_MD_JSONL_PATH", raising=False)
    default = cpp_force_order_jsonl_path()
    assert default is not None
    assert default.name == "binance_md_force_orders.jsonl"

    monkeypatch.setenv("BINANCE_MD_JSONL", "off")
    assert cpp_force_order_jsonl_path() is None

    custom = tmp_path / "fo.jsonl"
    monkeypatch.setenv("BINANCE_MD_JSONL", str(custom))
    assert cpp_force_order_jsonl_path() == custom

    monkeypatch.delenv("BINANCE_MD_JSONL_TAIL", raising=False)
    assert _env_truthy("BINANCE_MD_JSONL_TAIL", False) is False
    monkeypatch.setenv("BINANCE_MD_JSONL_TAIL", "1")
    assert _env_truthy("BINANCE_MD_JSONL_TAIL", False) is True
