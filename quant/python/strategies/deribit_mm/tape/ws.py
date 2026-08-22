"""Public trades WebSocket feeder → PrintBuffer (no auth required)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Callable, Sequence

from deribit_mm.tape.buffer import PrintBuffer
from deribit_mm.tape.models import PrintEvent, normalize_aggressor_side
from deribit_mm.ws_client import (
    auth_grant_from_env,
    build_auth_params,
    build_signature_auth_params,
    credentials_from_env,
    filter_btc_futures,
    parse_subscribe_result,
    resolve_ws_url,
    subscription_channel,
    subscription_data,
)

log = logging.getLogger("deribit_mm.tape.ws")

# Prefer raw when authorized; 100ms aggregated works without private scope.
DEFAULT_KIND_CHANNEL_RAW = "trades.future.BTC.raw"
DEFAULT_KIND_CHANNEL_AGG = "trades.future.BTC.100ms"


def _env_channels() -> list[str]:
    raw = os.environ.get("DERIBIT_MM_TAPE_CHANNELS", "").strip()
    if not raw:
        # Try raw first when creds exist; feeder falls back to 100ms on error 13778.
        return [DEFAULT_KIND_CHANNEL_RAW]
    return [c.strip() for c in raw.split(",") if c.strip()]


def _fallback_channels(channels: list[str]) -> list[str]:
    """Map *.raw trade channels to 100ms when venue rejects unauthorized raw."""
    out: list[str] = []
    for c in channels:
        if c.endswith(".raw") and c.startswith("trades."):
            out.append(c[: -len(".raw")] + ".100ms")
        else:
            out.append(c)
    # Dedup
    seen: set[str] = set()
    uniq: list[str] = []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq or [DEFAULT_KIND_CHANNEL_AGG]


def parse_public_trade(row: dict[str, Any]) -> PrintEvent | None:
    """Map a Deribit public trade object to ``PrintEvent``."""
    if not isinstance(row, dict):
        return None
    side = normalize_aggressor_side(
        str(row.get("direction") or row.get("side") or "")
    )
    if side is None:
        return None
    try:
        px = float(row["price"])
        amt = float(row.get("amount") or row.get("size") or 1.0)
        ts_raw = row.get("timestamp") or row.get("ts")
        if ts_raw is None:
            ts = time.time()
        else:
            ts = float(ts_raw)
            if ts > 1e12:
                ts /= 1000.0
        name = str(row.get("instrument_name") or row.get("instrument") or "")
        tid = str(row.get("trade_id") or row.get("tradeId") or "")
        if not name or not (px > 0):
            return None
        return PrintEvent(
            ts=ts,
            price=px,
            size=abs(amt),
            side=side,
            instrument=name,
            trade_id=tid,
        )
    except (KeyError, TypeError, ValueError):
        return None


class PublicTradesFeeder:
    """Async Deribit public trades → buffer. Runs in a dedicated thread/loop."""

    def __init__(
        self,
        buffer: PrintBuffer,
        *,
        channels: Sequence[str] | None = None,
        ws_url: str | None = None,
        on_print: Callable[[PrintEvent], None] | None = None,
    ) -> None:
        self.buffer = buffer
        self.channels = list(channels or _env_channels())
        self.ws_url = ws_url or resolve_ws_url()
        self.on_print = on_print
        self._stop = asyncio.Event()
        self._connected = False
        self._n_msgs = 0
        self._last_print_mono = 0.0
        self._instruments: list[str] = []

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def msg_count(self) -> int:
        return self._n_msgs

    def meta(self) -> dict[str, Any]:
        return {
            "ws_connected": self._connected,
            "ws_url": self.ws_url,
            "channels": list(self.channels),
            "ws_msgs": self._n_msgs,
            "last_print_age_s": (
                (time.monotonic() - self._last_print_mono)
                if self._last_print_mono > 0
                else None
            ),
            "discover_instruments": list(self._instruments),
        }

    def request_stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError(
                "websockets package required: pip install websockets"
            ) from exc

        backoff = 1.0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    max_queue=1024,
                ) as ws:
                    self._connected = True
                    backoff = 1.0
                    log.info("tape WS connected %s", self.ws_url)
                    await self._bootstrap(ws)
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        await self._on_raw(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._connected = False
                if self._stop.is_set():
                    break
                log.warning("tape WS reconnect in %.1fs: %s", backoff, exc)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(30.0, backoff * 1.7)
        self._connected = False

    async def _authenticate(self, ws: Any) -> bool:
        """Best-effort public/auth so raw trade channels are allowed."""
        client_id, client_secret = credentials_from_env()
        if not client_id or not client_secret:
            log.info("tape WS: no API creds — will use aggregated trade channels if needed")
            return False
        grant = auth_grant_from_env()
        if grant == "client_signature":
            params = build_signature_auth_params(client_id, client_secret)
        else:
            params = build_auth_params(client_id, client_secret)
        try:
            await self._rpc(ws, "public/auth", params)
            log.info("tape WS authenticated grant=%s", grant)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("tape WS auth failed (%s) — continuing public-only", exc)
            return False

    async def _bootstrap(self, ws: Any) -> None:
        authed = await self._authenticate(ws)
        try:
            inst = await self._rpc(
                ws,
                "public/get_instruments",
                {"currency": "BTC", "kind": "future", "expired": False},
            )
            if isinstance(inst, list):
                self._instruments = filter_btc_futures(inst)
                log.info(
                    "tape discovered %d BTC futures (feed uses channels=%s)",
                    len(self._instruments),
                    self.channels,
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("instrument discover failed: %s", exc)

        channels = list(self.channels)
        extra = os.environ.get("DERIBIT_MM_TAPE_INSTRUMENTS", "").strip()
        if extra:
            for name in extra.split(","):
                name = name.strip()
                if name:
                    suffix = "raw" if authed else "100ms"
                    channels.append(f"trades.{name}.{suffix}")
        seen: set[str] = set()
        uniq: list[str] = []
        for c in channels:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        try:
            result = await self._rpc(ws, "public/subscribe", {"channels": uniq})
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "13778" in msg or "raw_subscriptions" in msg or "unauthorized" in msg.lower():
                uniq = _fallback_channels(uniq)
                log.warning(
                    "raw trades rejected (%s) — falling back to %s",
                    msg,
                    uniq,
                )
                result = await self._rpc(ws, "public/subscribe", {"channels": uniq})
            else:
                raise
        subscribed = parse_subscribe_result(result)
        self.channels = list(subscribed) if subscribed else uniq
        log.info("tape subscribed %d channels: %s", len(subscribed), subscribed[:8])

    async def _rpc(self, ws: Any, method: str, params: dict[str, Any]) -> Any:
        req_id = int(time.time() * 1000) % 1_000_000_000
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        await ws.send(json.dumps(payload))
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            raw = await asyncio.wait_for(
                ws.recv(), timeout=max(0.1, deadline - time.monotonic())
            )
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                continue
            if msg.get("method") == "subscription":
                self._handle_subscription(msg)
                continue
            if msg.get("id") == req_id:
                if msg.get("error"):
                    raise RuntimeError(str(msg["error"]))
                return msg.get("result")
        raise TimeoutError(f"tape RPC timeout method={method}")

    async def _on_raw(self, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            return
        self._n_msgs += 1
        if msg.get("method") == "subscription":
            self._handle_subscription(msg)

    def _handle_subscription(self, msg: dict[str, Any]) -> None:
        channel = subscription_channel(msg)
        if not channel.startswith("trades."):
            return
        data = subscription_data(msg)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = [data]
        else:
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            ev = parse_public_trade(row)
            if ev is None:
                continue
            stored = self.buffer.push(ev)
            if stored is None:
                continue
            self._last_print_mono = time.monotonic()
            if self.on_print is not None:
                try:
                    self.on_print(stored)
                except Exception:  # noqa: BLE001
                    log.exception("on_print failed")
