"""Wave 3 — publish MM control params into C++ hot-requote SHM.

Python keeps risk/α; C++ applies half-spread/clips on MD wakes.
Default: publish for dry compare only (gateway HOT_REQUOTE_LIVE stays off).
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

log = logging.getLogger("deribit_mm.hot_control")

_MAGIC = 0x44425448  # HDBT LE
_SCHEMA = 1
_MAX_INST = 16
_NAME_BYTES = 48

# Match C++ packed HotCtrlHeaderRaw / HotCtrlInstRaw.
_HEADER_STRUCT = struct.Struct("<IHHQQBBBBff40s")
assert _HEADER_STRUCT.size == 76, _HEADER_STRUCT.size
_INST_STRUCT = struct.Struct("<48sBBBBddddd")
assert _INST_STRUCT.size == 92, _INST_STRUCT.size
_SHM_BYTES = _HEADER_STRUCT.size + _MAX_INST * _INST_STRUCT.size


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def shm_name() -> str:
    return (
        os.environ.get("DERIBIT_MM_HOT_CTRL_SHM", "deribit_mm_hot_ctrl").strip()
        or "deribit_mm_hot_ctrl"
    )


def publish_enabled() -> bool:
    """Publish when hot-requote path is armed (dry or live)."""
    return _env_bool("DERIBIT_MM_HOT_CTRL_PUBLISH", False) or _env_bool(
        "DERIBIT_GATEWAY_HOT_REQUOTE", False
    )


@dataclass
class InstrumentControl:
    instrument: str
    enabled: bool = True
    half_spread_bps: float = 0.0
    reservation_bps: float = 0.0
    layer_step_bps: float = 0.0
    clip_amount: float = 0.0
    tick_size: float = 0.5
    n_bid_layers: int = 1
    n_ask_layers: int = 1


@dataclass
class ControlSnapshot:
    master_enabled: bool = True
    pause: bool = False
    post_only: bool = True
    requote_min_ms: float = 400.0
    tick_eps: float = 1.0
    instruments: list[InstrumentControl] = field(default_factory=list)
    seq: int = 0
    ts_ns: int = 0


class HotControlPublisher:
    """POSIX shm writer matching C++ HotControlWriter layout."""

    def __init__(self, name: str | None = None) -> None:
        self.name = name or shm_name()
        self._fd = -1
        self._mm: mmap.mmap | None = None
        self._seq = 0
        self._published = 0

    def open(self, create: bool = True) -> bool:
        if self._mm is not None:
            return True
        libc = ctypes.CDLL(None, use_errno=True)
        libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        libc.shm_open.restype = ctypes.c_int
        flags = os.O_RDWR
        if create:
            flags |= os.O_CREAT
        fd = libc.shm_open(self.name.encode(), flags, 0o660)
        if fd < 0:
            log.warning(
                "hot_ctrl shm_open(%s) failed errno=%s", self.name, ctypes.get_errno()
            )
            return False
        try:
            os.ftruncate(fd, _SHM_BYTES)
            self._mm = mmap.mmap(fd, _SHM_BYTES)
        except OSError as e:
            log.warning("hot_ctrl map failed: %s", e)
            os.close(fd)
            return False
        self._fd = fd
        log.info("hot_ctrl publisher open name=%s bytes=%d", self.name, _SHM_BYTES)
        return True

    def close(self, unlink: bool = False) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if unlink:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.shm_unlink.argtypes = [ctypes.c_char_p]
            libc.shm_unlink.restype = ctypes.c_int
            libc.shm_unlink(self.name.encode())

    def publish(self, snap: ControlSnapshot) -> bool:
        if self._mm is None and not self.open(True):
            return False
        assert self._mm is not None
        self._seq = int(snap.seq) if snap.seq else self._seq + 1
        ts_ns = int(snap.ts_ns) if snap.ts_ns else time.time_ns()
        insts = list(snap.instruments)[:_MAX_INST]
        body = bytearray(_SHM_BYTES)
        reserved = b"\x00" * 40
        _HEADER_STRUCT.pack_into(
            body,
            0,
            _MAGIC,
            _SCHEMA,
            0,
            self._seq,
            ts_ns,
            1 if snap.master_enabled else 0,
            1 if snap.pause else 0,
            1 if snap.post_only else 0,
            len(insts),
            float(snap.requote_min_ms),
            float(snap.tick_eps),
            reserved,
        )
        off = _HEADER_STRUCT.size
        for ip in insts:
            name = ip.instrument.encode("utf-8")[: _NAME_BYTES - 1]
            name_b = name + b"\x00" * (_NAME_BYTES - len(name))
            _INST_STRUCT.pack_into(
                body,
                off,
                name_b,
                1 if ip.enabled else 0,
                max(1, min(4, int(ip.n_bid_layers))),
                max(1, min(4, int(ip.n_ask_layers))),
                0,
                float(ip.half_spread_bps),
                float(ip.reservation_bps),
                float(ip.layer_step_bps),
                float(ip.clip_amount),
                float(ip.tick_size or 0.5),
            )
            off += _INST_STRUCT.size
        self._mm.seek(0)
        self._mm.write(bytes(body))
        self._published += 1
        return True

    @property
    def published(self) -> int:
        return self._published

    @property
    def seq(self) -> int:
        return self._seq


_publisher: HotControlPublisher | None = None


def open_publisher() -> HotControlPublisher | None:
    global _publisher
    if not publish_enabled():
        return None
    if _publisher is not None:
        return _publisher
    pub = HotControlPublisher()
    if not pub.open(True):
        return None
    _publisher = pub
    return _publisher


def close_publisher() -> None:
    global _publisher
    if _publisher is not None:
        _publisher.close(unlink=False)
        _publisher = None


def publish_from_intents(
    intents: Sequence[Any],
    *,
    pause: bool = False,
    requote_min_ms: float | None = None,
    tick_eps: float | None = None,
    post_only: bool = True,
    tick_by_instrument: dict[str, float] | None = None,
) -> bool:
    """Build control snapshot from QuoteIntent-like objects and publish."""
    pub = open_publisher()
    if pub is None:
        return False
    try:
        rq = float(
            requote_min_ms
            if requote_min_ms is not None
            else (os.environ.get("DERIBIT_MM_REQUOTE_MIN_MS", "400") or 400)
        )
    except ValueError:
        rq = 400.0
    try:
        te = float(
            tick_eps
            if tick_eps is not None
            else (os.environ.get("DERIBIT_MM_REQUOTE_TICK_EPS", "1.0") or 1.0)
        )
    except ValueError:
        te = 1.0

    ticks = tick_by_instrument or {}
    instruments: list[InstrumentControl] = []
    for intent in intents:
        name = str(getattr(intent, "instrument_name", "") or "")
        if not name:
            continue
        if getattr(intent, "no_trade", False) or getattr(intent, "cancel_all", False):
            instruments.append(
                InstrumentControl(instrument=name, enabled=False, clip_amount=0.0)
            )
            continue
        bids = list(getattr(intent, "bids", None) or [])
        asks = list(getattr(intent, "asks", None) or [])
        mid = getattr(intent, "mid", None)
        half_bps = 0.0
        clip = 0.0
        if mid and mid > 0 and bids:
            best_bid = float(bids[0].price)
            half_bps = max(half_bps, (float(mid) - best_bid) / float(mid) * 10_000.0)
            clip = float(bids[0].amount)
        if mid and mid > 0 and asks:
            best_ask = float(asks[0].price)
            half_bps = max(half_bps, (best_ask - float(mid)) / float(mid) * 10_000.0)
            clip = max(clip, float(asks[0].amount))
        step = 0.0
        if mid and mid > 0 and len(bids) >= 2:
            step = abs(float(bids[0].price) - float(bids[1].price)) / float(mid) * 10_000.0
        elif mid and mid > 0 and len(asks) >= 2:
            step = abs(float(asks[1].price) - float(asks[0].price)) / float(mid) * 10_000.0
        instruments.append(
            InstrumentControl(
                instrument=name,
                enabled=bool(bids or asks),
                half_spread_bps=half_bps,
                reservation_bps=0.0,
                layer_step_bps=step,
                clip_amount=clip,
                tick_size=float(ticks.get(name, 0.5) or 0.5),
                n_bid_layers=max(1, len(bids)) if bids else 1,
                n_ask_layers=max(1, len(asks)) if asks else 1,
            )
        )

    snap = ControlSnapshot(
        master_enabled=True,
        pause=pause,
        post_only=post_only,
        requote_min_ms=rq,
        tick_eps=te,
        instruments=instruments,
    )
    ok = pub.publish(snap)
    if ok and _env_bool("DERIBIT_MM_HOT_CTRL_SHADOW_LOG", False):
        log.info(
            "hot_ctrl publish seq=%d n=%d pause=%s half=[%s]",
            pub.seq,
            len(instruments),
            pause,
            ",".join(f"{i.instrument}:{i.half_spread_bps:.2f}" for i in instruments[:4]),
        )
    return ok


__all__ = [
    "ControlSnapshot",
    "HotControlPublisher",
    "InstrumentControl",
    "close_publisher",
    "open_publisher",
    "publish_enabled",
    "publish_from_intents",
    "shm_name",
]
