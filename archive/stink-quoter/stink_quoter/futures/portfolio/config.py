"""Portfolio router env + cross-process stink occupancy."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .router import StinkStateFn

_DEFAULT_STATE = Path(__file__).resolve().parents[3] / "logs" / "stink_futures_live_state.json"


def portfolio_router_enabled() -> bool:
    """Return True when futures orders should route through SmartOrderRouter.

    Kill-switch: ``STINK_PORTFOLIO_ROUTER=0`` forces off; ``=1`` forces on.
    When unset, defaults **on** if ``STINK_MM_LIVE=1`` (MM unit co-running pattern),
    else **off** for safe rollout on stink-only hosts.
    """
    raw = os.environ.get("STINK_PORTFOLIO_ROUTER", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return os.environ.get("STINK_MM_LIVE", "").strip() == "1"


def _rearm_gap_s() -> float:
    raw = os.environ.get("STINK_FUTURES_MIN_REARM_GAP_S", "600").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 600.0


def _trail_rearm_cooldown_s() -> float:
    raw = os.environ.get("STINK_FUTURES_REARM_COOLDOWN_S", "120").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 120.0


def _same_side_rearm_s() -> float:
    raw = os.environ.get("STINK_FUTURES_SAME_SIDE_REARM_S", "900").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 900.0


def _flat_confirm_grace_s() -> float:
    raw = os.environ.get("STINK_FUTURES_FLAT_CONFIRM_GRACE_S", "20").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 20.0


def stink_state_from_file(path: Path | None = None) -> StinkStateFn:
    """Read stink occupancy from persisted futures-live state (MM pair-lock input)."""

    state_path = Path(path or os.environ.get("STINK_FUTURES_LIVE_STATE") or _DEFAULT_STATE)

    def _fn(pair: str) -> tuple[bool, bool]:
        if not state_path.is_file():
            return False, False
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, False
        has_pos = any(
            str(row.get("pair") or "") == pair for row in (raw.get("open_positions") or [])
        )
        has_rest = any(
            str(row.get("pair") or "") == pair for row in (raw.get("open_entries") or [])
        )
        if has_pos or has_rest:
            return has_pos, has_rest
        now = time.time()
        flat_ts = (raw.get("awaiting_flat_confirm") or {}).get(pair)
        if flat_ts is not None:
            try:
                if (now - float(flat_ts)) < _flat_confirm_grace_s():
                    return True, False
            except (TypeError, ValueError):
                pass
        last_exit = (raw.get("last_exit_ts") or {}).get(pair)
        if last_exit is not None:
            try:
                if (now - float(last_exit)) < _rearm_gap_s():
                    return True, False
            except (TypeError, ValueError):
                pass
        last_trail = (raw.get("last_trail_exit_ts") or {}).get(pair)
        if last_trail is not None:
            try:
                trail_block = max(_trail_rearm_cooldown_s(), _same_side_rearm_s())
                if (now - float(last_trail)) < trail_block:
                    return True, False
            except (TypeError, ValueError):
                pass
        return False, False

    return _fn
