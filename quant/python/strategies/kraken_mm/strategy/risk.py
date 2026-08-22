"""Risk guards: flatten config, kill switch, mid-jump gap kill, hedge clips."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path


DEFAULT_KILL_FILE = "~/.local/state/kraken-mm/KILL"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def kill_switch_path() -> Path:
    """Operator panic file (touch → kill, rm → clear). Overridable via env."""
    raw = os.environ.get("KRAKEN_MM_KILL_FILE", "").strip() or DEFAULT_KILL_FILE
    return Path(os.path.expanduser(raw))


def kill_switch_active() -> bool:
    """True when env KRAKEN_MM_KILL is on or the KILL file exists."""
    if _env_bool("KRAKEN_MM_KILL", False):
        return True
    try:
        return kill_switch_path().is_file()
    except OSError:
        return False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class FlattenConfig:
    """Auto reduce-only flatten when hard net-delta fuse trips (sim-stubbable).

    Safe defaults after the Sept FF_ETHUSD_260925 incident: maker/post-only
    limits, clip-sized steps (loop via cooldown), never taker ``mkt`` unless
    ``KRAKEN_MM_FLATTEN_MKT=1`` is explicitly set.
    """

    enabled: bool = True
    cooldown_s: float = 5.0
    timeout_s: float = 30.0
    poll_s: float = 0.25
    # Consecutive venue rejects of the *same* attempt before the breaker trips
    # and the runner stops resending (2026-08-20 invalidSize retry storm).
    max_rejects: int = 3
    # Rate limit for the loud breaker log so a stuck book cannot flood journald.
    breaker_log_every_s: float = 30.0
    # Emergency taker flatten — default OFF. Maker/post-only is the real path.
    use_mkt: bool = False
    # Max coins reduced per cooldown cycle = clip_coin * clip_mult (not soft*0.5).
    clip_mult: float = 1.0

    @classmethod
    def from_env(cls) -> FlattenConfig:
        return cls(
            enabled=_env_bool("KRAKEN_MM_AUTO_FLATTEN", True),
            cooldown_s=max(0.0, _env_float("KRAKEN_MM_FLATTEN_COOLDOWN_S", 5.0)),
            timeout_s=max(0.5, _env_float("KRAKEN_MM_FLATTEN_TIMEOUT_S", 30.0)),
            poll_s=max(0.05, _env_float("KRAKEN_MM_FLATTEN_POLL_S", 0.25)),
            max_rejects=max(1, _env_int("KRAKEN_MM_FLATTEN_MAX_REJECTS", 3)),
            breaker_log_every_s=max(
                1.0, _env_float("KRAKEN_MM_FLATTEN_BREAKER_LOG_S", 30.0)
            ),
            use_mkt=_env_bool("KRAKEN_MM_FLATTEN_MKT", False),
            clip_mult=max(0.25, _env_float("KRAKEN_MM_FLATTEN_CLIP_MULT", 1.0)),
        )


@dataclass(frozen=True)
class GapKillConfig:
    """Mid-jump panic: cancel_all + flatten + quote latch."""

    enabled: bool = True
    gap_bps: float = 150.0
    window_s: float = 5.0
    latch_s: float = 30.0

    @classmethod
    def from_env(cls) -> GapKillConfig:
        return cls(
            enabled=_env_bool("KRAKEN_MM_GAP_KILL", True),
            gap_bps=max(1.0, _env_float("KRAKEN_MM_GAP_BPS", 150.0)),
            window_s=max(0.1, _env_float("KRAKEN_MM_GAP_WINDOW_S", 5.0)),
            latch_s=max(1.0, _env_float("KRAKEN_MM_GAP_LATCH_S", 30.0)),
        )


class MidJumpDetector:
    """Trip when |Δmid|/mid ≥ gap_bps within window_s (per symbol)."""

    def __init__(self, cfg: GapKillConfig | None = None) -> None:
        self.cfg = cfg or GapKillConfig.from_env()
        self._last: dict[str, tuple[float, float]] = {}

    def observe(
        self,
        symbol: str,
        mid: float,
        *,
        now_mono: float | None = None,
    ) -> float | None:
        """Return gap bps on trip; always refresh last mid/ts."""
        if not self.cfg.enabled or float(mid) <= 0.0:
            return None
        now = time.monotonic() if now_mono is None else float(now_mono)
        sym = str(symbol)
        prev = self._last.get(sym)
        self._last[sym] = (float(mid), now)
        if prev is None:
            return None
        prev_mid, prev_ts = prev
        if prev_mid <= 0.0:
            return None
        dt = now - prev_ts
        if dt < 0.0 or dt > self.cfg.window_s:
            return None
        gap_bps = abs(float(mid) - prev_mid) / prev_mid * 10_000.0
        if gap_bps >= self.cfg.gap_bps:
            return gap_bps
        return None


def reserve_hedge_side_clips(
    bid_clips: int,
    ask_clips: int,
    net_delta: float,
) -> tuple[int, int]:
    """Always reserve ≥1 clip for the correcting side when ``|net| > 0``."""
    bid = max(0, int(bid_clips))
    ask = max(0, int(ask_clips))
    net = float(net_delta)
    if net > 0.0 and ask < 1:
        ask = 1
    elif net < 0.0 and bid < 1:
        bid = 1
    return bid, ask
