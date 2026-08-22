"""Static audit: inventory MM hot path prefers SHM for OO/fills."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BROKER = REPO / "stink_quoter/futures/inventory_mm/broker.py"
CLIENT = REPO / "stink_quoter/gateway/client.py"

# Methods with SHM fast paths — MM must not call JSON-RPC directly for these.
SHM_HOT_METHODS = frozenset({"open_orders", "fills_since", "open_positions"})


def _direct_rpc_calls(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    calls: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute):
            if func.value.attr == "client" and func.attr in SHM_HOT_METHODS:
                calls.add(func.attr)
        elif isinstance(func, ast.Attribute) and func.attr in SHM_HOT_METHODS:
            if isinstance(func.value, ast.Name) and func.value.id == "self":
                calls.add(func.attr)
    return calls


def test_broker_uses_fills_since_not_open_orders_hot_path() -> None:
    """Broker fill wake drains fills_since; resting map is local."""
    calls = _direct_rpc_calls(BROKER)
    assert "fills_since" not in calls or "open_orders" not in calls
    src = BROKER.read_text()
    assert "apply_fill_wake" in src
    assert "fills_since" in src


def test_gateway_client_shm_paths_exist() -> None:
    src = CLIENT.read_text()
    for fn in ("futures_open_orders", "futures_fills_since"):
        assert fn in src


def test_mm_broker_no_direct_open_orders() -> None:
    src = BROKER.read_text()
    assert "open_orders(" not in src
