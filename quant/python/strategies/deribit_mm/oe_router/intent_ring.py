"""POSIX SHM SPSC ring for OE quote intents / wake (strategy → router).

Mirrors ull/deribit MD notify patterns (create/attach, slots, seq) in pure
Python so the OE router does not depend on a new C++ binder. Unix JSON-RPC
remains the authoritative OE path; this ring carries intent hints for wake,
coalesce, and observability.

Layout (little-endian):
  header: magic u32, schema u16, version u16, slot_count u32, slot_size u32,
          header_bytes u32, write_seq u32, read_seq u32
  slots:  [length u32 | reserved u32 | payload...]
"""

from __future__ import annotations

import ctypes
import json
import logging
import mmap
import os
import struct
import threading
import time
from typing import Any

log = logging.getLogger("deribit_mm.oe_router.intent_ring")

MAGIC = 0x4F454952  # "OEIR"
SCHEMA_ID = 1
VERSION = 1
DEFAULT_NAME = "deribit_oe_intent"
DEFAULT_SLOTS = 256
DEFAULT_SLOT_SIZE = 512

_HEADER_FMT = "<IHHIIIII"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 32
_SLOT_HDR_FMT = "<II"
_SLOT_HDR_SIZE = struct.calcsize(_SLOT_HDR_FMT)  # 8


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def shm_enabled() -> bool:
    """OE intent SHM — default on (best-effort attach/publish)."""
    return _env_bool("DERIBIT_OE_SHM", True)


def intent_ring_name() -> str:
    return (
        os.environ.get("DERIBIT_OE_SHM_INTENT_NAME")
        or os.environ.get("DERIBIT_OE_INTENT_RING")
        or DEFAULT_NAME
    ).strip() or DEFAULT_NAME


def _posix_name(name: str) -> str:
    n = (name or DEFAULT_NAME).strip()
    return n if n.startswith("/") else f"/{n}"


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL("librt.so.1", use_errno=True)
    libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
    libc.shm_open.restype = ctypes.c_int
    libc.shm_unlink.argtypes = [ctypes.c_char_p]
    libc.shm_unlink.restype = ctypes.c_int
    return libc


class OeIntentRing:
    """Single-producer / single-consumer JSON intent ring over POSIX shm."""

    def __init__(
        self,
        *,
        name: str | None = None,
        slot_count: int | None = None,
        slot_size: int | None = None,
        create: bool = False,
    ) -> None:
        self.name = _posix_name(name or intent_ring_name())
        self.slot_count = max(2, int(slot_count or _env_int("DERIBIT_OE_SHM_SLOTS", DEFAULT_SLOTS)))
        self.slot_size = max(64, int(slot_size or _env_int("DERIBIT_OE_SHM_SLOT_SIZE", DEFAULT_SLOT_SIZE)))
        self._create = bool(create)
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._lock = threading.Lock()
        self._published = 0
        self._consumed = 0
        self._drops = 0
        self._open()

    @property
    def region_size(self) -> int:
        return _HEADER_SIZE + self.slot_count * self.slot_size

    def _open(self) -> None:
        libc = _libc()
        flags = os.O_RDWR
        if self._create:
            flags |= os.O_CREAT
        fd = libc.shm_open(self.name.encode(), flags, 0o660)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"shm_open({self.name})")
        try:
            if self._create:
                os.ftruncate(fd, self.region_size)
            else:
                st = os.fstat(fd)
                if st.st_size < _HEADER_SIZE:
                    raise OSError(f"shm {self.name} too small")
            mm = mmap.mmap(fd, 0 if not self._create else self.region_size, mmap.MAP_SHARED)
            if self._create:
                mm[:_HEADER_SIZE] = struct.pack(
                    _HEADER_FMT,
                    MAGIC,
                    SCHEMA_ID,
                    VERSION,
                    self.slot_count,
                    self.slot_size,
                    _HEADER_SIZE,
                    0,
                    0,
                )
                # zero slots
                mm[_HEADER_SIZE : self.region_size] = b"\x00" * (self.region_size - _HEADER_SIZE)
            else:
                magic, schema, version, sc, ss, hb, _w, _r = struct.unpack(
                    _HEADER_FMT, mm[:_HEADER_SIZE]
                )
                if magic != MAGIC or schema != SCHEMA_ID:
                    raise OSError(
                        f"shm {self.name} schema mismatch magic={magic:#x} schema={schema}"
                    )
                self.slot_count = int(sc)
                self.slot_size = int(ss)
                if int(hb) != _HEADER_SIZE:
                    raise OSError(f"shm {self.name} bad header_bytes={hb}")
            self._fd = fd
            self._mm = mm
            log.info(
                "oe intent ring %s name=%s slots=%d slot_size=%d",
                "created" if self._create else "attached",
                self.name,
                self.slot_count,
                self.slot_size,
            )
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def close(self, *, unlink: bool = False) -> None:
        with self._lock:
            if self._mm is not None:
                try:
                    self._mm.close()
                except BufferError:
                    pass
                self._mm = None
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            if unlink and self._create:
                try:
                    _libc().shm_unlink(self.name.encode())
                except Exception:
                    pass

    def _seqs(self) -> tuple[int, int]:
        assert self._mm is not None
        _m, _s, _v, _sc, _ss, _hb, w, r = struct.unpack(_HEADER_FMT, self._mm[:_HEADER_SIZE])
        return int(w), int(r)

    def _set_seqs(self, write_seq: int, read_seq: int) -> None:
        assert self._mm is not None
        magic, schema, version, sc, ss, hb, _, _ = struct.unpack(
            _HEADER_FMT, self._mm[:_HEADER_SIZE]
        )
        self._mm[:_HEADER_SIZE] = struct.pack(
            _HEADER_FMT, magic, schema, version, sc, ss, hb, write_seq & 0xFFFFFFFF, read_seq & 0xFFFFFFFF
        )

    def _slot_offset(self, index: int) -> int:
        return _HEADER_SIZE + (index % self.slot_count) * self.slot_size

    def try_publish(self, intent: dict[str, Any]) -> bool:
        """Producer: push one JSON intent. Returns False if ring full."""
        payload = json.dumps(intent, separators=(",", ":"), default=str).encode("utf-8")
        max_payload = self.slot_size - _SLOT_HDR_SIZE
        if len(payload) > max_payload:
            payload = payload[: max_payload - 3] + b"..."
            # ensure valid-ish truncation
        with self._lock:
            if self._mm is None:
                return False
            w, r = self._seqs()
            if (w - r) >= self.slot_count:
                self._drops += 1
                return False
            idx = w % self.slot_count
            off = self._slot_offset(idx)
            self._mm[off : off + _SLOT_HDR_SIZE] = struct.pack(_SLOT_HDR_FMT, len(payload), 0)
            self._mm[off + _SLOT_HDR_SIZE : off + _SLOT_HDR_SIZE + len(payload)] = payload
            self._set_seqs(w + 1, r)
            self._published += 1
            return True

    def try_consume(self) -> dict[str, Any] | None:
        """Consumer: pop one intent or None if empty."""
        with self._lock:
            if self._mm is None:
                return None
            w, r = self._seqs()
            if r >= w:
                return None
            idx = r % self.slot_count
            off = self._slot_offset(idx)
            length, _ = struct.unpack(_SLOT_HDR_FMT, self._mm[off : off + _SLOT_HDR_SIZE])
            length = min(int(length), self.slot_size - _SLOT_HDR_SIZE)
            raw = bytes(self._mm[off + _SLOT_HDR_SIZE : off + _SLOT_HDR_SIZE + length])
            self._set_seqs(w, r + 1)
            self._consumed += 1
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {"raw": obj}
        except Exception:
            return {"parse_error": True, "bytes": len(raw)}

    def poll(self, *, max_n: int = 64) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(max(1, int(max_n))):
            item = self.try_consume()
            if item is None:
                break
            out.append(item)
        return out

    def snapshot(self) -> dict[str, Any]:
        w, r = (0, 0)
        try:
            if self._mm is not None:
                w, r = self._seqs()
        except Exception:
            pass
        return {
            "name": self.name,
            "slot_count": self.slot_count,
            "slot_size": self.slot_size,
            "write_seq": w,
            "read_seq": r,
            "depth": max(0, w - r),
            "published": self._published,
            "consumed": self._consumed,
            "drops": self._drops,
            "create": self._create,
        }


# Process-level helpers (strategy publish / router consumer)
_publisher: OeIntentRing | None = None
_consumer: OeIntentRing | None = None
_pub_lock = threading.Lock()
_con_lock = threading.Lock()


def open_publisher() -> OeIntentRing | None:
    """Strategy-side attach (does not create). Best-effort."""
    global _publisher
    if not shm_enabled():
        return None
    with _pub_lock:
        if _publisher is not None:
            return _publisher
        try:
            _publisher = OeIntentRing(create=False)
            return _publisher
        except Exception:
            log.debug("oe intent ring publisher attach failed", exc_info=True)
            _publisher = None
            return None


def open_consumer(*, create: bool = True) -> OeIntentRing | None:
    """Router-side create/attach consumer. Best-effort."""
    global _consumer
    if not shm_enabled():
        return None
    with _con_lock:
        if _consumer is not None:
            return _consumer
        try:
            _consumer = OeIntentRing(create=create)
            return _consumer
        except Exception:
            log.warning("oe intent ring consumer open failed", exc_info=True)
            _consumer = None
            return None


def close_publisher() -> None:
    global _publisher
    with _pub_lock:
        if _publisher is not None:
            _publisher.close(unlink=False)
            _publisher = None


def close_consumer(*, unlink: bool = False) -> None:
    global _consumer
    with _con_lock:
        if _consumer is not None:
            _consumer.close(unlink=unlink)
            _consumer = None


def publish_intent(intent: dict[str, Any]) -> bool:
    """Best-effort publish from strategy. False if disabled/full/unattached."""
    if not shm_enabled():
        return False
    ring = open_publisher()
    if ring is None:
        return False
    try:
        body = dict(intent)
        body.setdefault("ts_ns", time.time_ns())
        return bool(ring.try_publish(body))
    except Exception:
        log.debug("oe intent publish failed", exc_info=True)
        return False


def poll_intents(*, max_n: int = 64) -> list[dict[str, Any]]:
    ring = _consumer
    if ring is None:
        return []
    return ring.poll(max_n=max_n)


def ring_snapshot() -> dict[str, Any] | None:
    ring = _consumer or _publisher
    if ring is None:
        return None
    return ring.snapshot()


__all__ = [
    "OeIntentRing",
    "close_consumer",
    "close_publisher",
    "intent_ring_name",
    "open_consumer",
    "open_publisher",
    "poll_intents",
    "publish_intent",
    "ring_snapshot",
    "shm_enabled",
]
