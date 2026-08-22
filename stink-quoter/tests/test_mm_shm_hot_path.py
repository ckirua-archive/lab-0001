"""SHM hot-path audit — inventory MM must not JSON-RPC ring methods on fill wake."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MM_PKG = ROOT / "stink_quoter" / "futures" / "inventory_mm"

SHM_RING_RPC_METHODS = frozenset(
    {
        "futures.open_orders",
        "futures.fills_since",
        "spot.open_orders",
        "spot.fills_since",
    }
)


def _literal_strings_in_file(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
    return out


def test_mm_package_has_no_shm_ring_rpc_literals() -> None:
    """Static lint: inventory_mm must not embed JSON-RPC method names for SHM rings."""
    hits: list[tuple[str, str]] = []
    for py in sorted(MM_PKG.glob("*.py")):
        for s in _literal_strings_in_file(py):
            if s in SHM_RING_RPC_METHODS:
                hits.append((str(py.relative_to(ROOT)), s))
    assert hits == [], f"forbidden RPC literals in inventory_mm: {hits}"


def test_fill_wake_uses_fills_since_not_open_positions() -> None:
    """Runtime audit: fill wake drains fills_since; open_positions gated by reconcile interval."""
    from unittest import mock

    from stink_quoter.futures.inventory_mm.broker import InventoryMmBroker
    from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
    from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
    from stink_quoter.futures.rest import FutInstrumentMeta

    class AuditedClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
            self.calls.append("fills_since")
            return {"cursor": 1, "fills": []}

        def open_positions(self) -> list[dict[str, Any]]:
            self.calls.append("open_positions")
            return []

    meta = {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    sig = InventorySignalEngine(pairs=["PF_XBTUSD"])
    engine = InventoryMmEngine(["PF_XBTUSD"], meta, signal_engine=sig, pair_cap_usd=10.0)
    router = mock.Mock()
    client = AuditedClient()
    broker = InventoryMmBroker(
        client=client,
        engine=engine,
        router=router,
        dry_run=True,
        position_reconcile_min_s=300.0,
    )
    import time

    broker._ledger.last_reconcile_mono = time.monotonic()
    broker.sync_positions_on_wake("fill")
    assert "fills_since" in client.calls
    assert "open_positions" not in client.calls
