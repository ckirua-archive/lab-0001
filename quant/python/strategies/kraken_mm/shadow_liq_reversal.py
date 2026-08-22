#!/usr/bin/env python3
"""Read-only Binance UM forceOrder cluster collector (optional Kraken tags).

No gateway, no order client. Refuses ``KRAKEN_MM_LIVE*``. Writes JSONL
decisions for BTC/ETH underlyings so ``join_as`` can later consume fade/cascade
without shrinking the fee floor.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from kraken_mm.config import live_enabled
from kraken_mm.sim.public_md import PublicFuturesMd
from kraken_mm.strategy.instruments import parse_underlying
from kraken_mm.strategy.liq_reversal import (
    LiqPrint,
    LiqReversalConfig,
    LiqReversalTracker,
    parse_binance_force_order,
    parse_kraken_liq_trade,
    um_symbol_for_kraken,
)

log = logging.getLogger("kraken_mm.shadow_liq_reversal")

DEFAULT_UM_WS = "wss://fstream.binance.com/ws/!forceOrder@arr"
DEFAULT_CM_WS = "wss://dstream.binance.com/ws/!forceOrder@arr"
DEFAULT_KRAKEN_SYMBOLS = ("PF_XBTUSD", "PF_ETHUSD")
MUTATING_RPC_METHODS: tuple[str, ...] = ()


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", buffering=1)

    def emit(self, event: str, ts: float, **fields: Any) -> None:
        row = {
            "ts": _iso(ts),
            "ts_epoch": round(ts, 6),
            "event": event,
            "shadow": 1,
            "src": "liq_reversal",
            **fields,
        }
        line = json.dumps(row, separators=(",", ":"), allow_nan=False)
        self._fh.write(line + "\n")

    def close(self) -> None:
        self._fh.close()


class ShadowLiqWorker:
    def __init__(
        self,
        *,
        output: Path,
        cfg: LiqReversalConfig | None = None,
        underlyings: tuple[str, ...] = ("XBT", "ETH"),
        kraken_symbols: tuple[str, ...] = DEFAULT_KRAKEN_SYMBOLS,
        um_ws: str = DEFAULT_UM_WS,
        cm_ws: str = DEFAULT_CM_WS,
        kraken_poll_s: float = 2.0,
        snapshot_s: float = 15.0,
        md: PublicFuturesMd | None = None,
        heartbeat_mids: Mapping[str, float] | None = None,
    ) -> None:
        if live_enabled():
            raise RuntimeError("liq reversal collector refuses KRAKEN_MM_LIVE* flags")
        if os.environ.get("KRAKEN_MM_LIVE_ORDERS", "0").lower() not in (
            "",
            "0",
            "false",
            "no",
            "off",
        ):
            raise RuntimeError("refusing to start: KRAKEN_MM_LIVE_ORDERS must be 0")
        raw = cfg or LiqReversalConfig.from_env()
        self.cfg = replace(raw, enabled=True, apply_paper=False)
        self.underlyings = tuple(underlyings)
        self.kraken_symbols = tuple(kraken_symbols)
        self.um_ws = um_ws
        self.cm_ws = cm_ws
        self.kraken_poll_s = max(0.5, float(kraken_poll_s))
        self.snapshot_s = max(1.0, float(snapshot_s))
        self.md = md
        self._mids = dict(heartbeat_mids or {})
        self.tracker = LiqReversalTracker(self.cfg)
        self.sink = JsonlSink(output)
        self.running = True
        self.um_msgs = 0
        self.cm_msgs = 0
        self.accepted = 0
        self._um_symbols = {s.upper() for s in self.cfg.um_symbols}

    def stop(self, *_: Any) -> None:
        self.running = False

    def ingest(self, prints: Iterable[LiqPrint]) -> int:
        n = self.tracker.push_many(prints)
        self.accepted += n
        return n

    def ingest_ws_payload(self, payload: object, *, source: str) -> int:
        if not isinstance(payload, (dict, list)):
            return 0
        prints = parse_binance_force_order(payload, source=source)
        if self._um_symbols and source == "um":
            prints = tuple(p for p in prints if p.symbol in self._um_symbols)
        return self.ingest(prints)

    def evaluate_all(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        out: dict[str, Any] = {}
        for und in self.underlyings:
            decision = self.tracker.evaluate(und, now=ts, mid=self._mids.get(und))
            out[und] = decision.as_dict()
        return out

    def emit_snapshot(self, *, now: float | None = None, reason: str = "snapshot") -> None:
        ts = time.time() if now is None else float(now)
        payload = self.evaluate_all(now=ts)
        self.sink.emit(
            reason,
            ts,
            um_msgs=self.um_msgs,
            cm_msgs=self.cm_msgs,
            accepted=self.accepted,
            window_s=self.cfg.window_s,
            decisions=payload,
        )


async def _ws_loop(
    worker: ShadowLiqWorker,
    url: str,
    *,
    source: str,
    stop: asyncio.Event,
) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError("websockets package required: pip install websockets") from exc

    backoff = 1.0
    while worker.running and not stop.is_set():
        try:
            async with websockets.connect(
                url, ping_interval=20, ping_timeout=20, max_queue=2048
            ) as ws:
                backoff = 1.0
                log.info("connected source=%s url=%s", source, url)
                worker.sink.emit("ws_connected", time.time(), source=source, url=url)
                while worker.running and not stop.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    except asyncio.TimeoutError:
                        continue
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if source == "um":
                        worker.um_msgs += 1
                    else:
                        worker.cm_msgs += 1
                    n = worker.ingest_ws_payload(msg, source=source)
                    if n:
                        worker.emit_snapshot(reason="liq")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if not worker.running or stop.is_set():
                break
            log.warning("reconnect source=%s in %.1fs: %s", source, backoff, exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(30.0, backoff * 1.5)




async def _shm_um_loop(worker: ShadowLiqWorker, stop: asyncio.Event) -> None:
    """Prefer C++ binance-md-cpp SHM forceOrder when available."""
    try:
        from kraken_mm.binance_force_order_shm import (
            available,
            close_client,
            drain,
            events_to_liq_prints,
            shm_enabled,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("SHM consumer import failed; using WSS: %s", exc)
        await _ws_loop(worker, worker.um_ws, source="um", stop=stop)
        return

    if not shm_enabled() or not available():
        log.info("BINANCE_MD SHM unavailable; UM via WSS %s", worker.um_ws)
        await _ws_loop(worker, worker.um_ws, source="um", stop=stop)
        return

    log.info("UM forceOrder via binance-md-cpp SHM")
    worker.sink.emit("shm_connected", time.time(), source="um", ring="binance_force_order")
    try:
        while worker.running and not stop.is_set():
            rows = await asyncio.to_thread(drain, 500, 64)
            if not rows:
                continue
            worker.um_msgs += len(rows)
            prints = events_to_liq_prints(rows)
            n = worker.ingest(prints)
            if n:
                worker.emit_snapshot(reason="liq_shm")
    finally:
        close_client()


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("0", "false", "no", "off", "none", "disabled"):
        return False
    return True


def cpp_force_order_jsonl_path() -> Path | None:
    """Resolve C++ ``BINANCE_MD_JSONL`` path (None = disabled / do not tail)."""
    default = (
        Path(__file__).resolve().parent
        / "research"
        / "out"
        / "binance_md_force_orders.jsonl"
    )
    raw = (
        os.environ.get("BINANCE_MD_JSONL", "").strip()
        or os.environ.get("BINANCE_MD_JSONL_PATH", "").strip()
    )
    if not raw:
        return default
    low = raw.lower()
    if low in ("0", "false", "no", "off", "none", "disabled"):
        return None
    if low in ("1", "true", "yes", "on", "default"):
        return default
    return Path(raw).expanduser()


async def _jsonl_um_loop(
    worker: ShadowLiqWorker, path: Path, stop: asyncio.Event
) -> None:
    """Tail C++ binance-md-cpp JSONL (in addition to SHM). Deduped by event_id."""
    log.info("UM forceOrder JSONL tail path=%s", path)
    worker.sink.emit("jsonl_tail", time.time(), source="um", path=str(path))
    offset = 0
    if path.is_file():
        offset = path.stat().st_size
    buf = ""
    while worker.running and not stop.is_set():
        try:
            if not path.is_file():
                await asyncio.wait_for(stop.wait(), timeout=0.5)
                continue
            size = path.stat().st_size
            if size < offset:
                offset = 0
                buf = ""
            if size == offset:
                await asyncio.wait_for(stop.wait(), timeout=0.25)
                continue
            with path.open("r", encoding="utf-8") as fh:
                fh.seek(offset)
                chunk = fh.read()
                offset = fh.tell()
            if not chunk:
                continue
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = row.get("event") if isinstance(row, dict) else row
                if not isinstance(event, (dict, list)):
                    continue
                worker.um_msgs += 1
                n = worker.ingest_ws_payload(event, source="um")
                if n:
                    worker.emit_snapshot(reason="liq_jsonl")
        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if not worker.running or stop.is_set():
                break
            log.debug("jsonl tail: %s", exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass


async def _kraken_poll(worker: ShadowLiqWorker, stop: asyncio.Event) -> None:
    if worker.md is None:
        return
    seen: set[str] = set()
    while worker.running and not stop.is_set():
        try:
            for symbol in worker.kraken_symbols:
                um = um_symbol_for_kraken(symbol)
                if um is None:
                    continue
                trades = await asyncio.to_thread(worker.md.recent_trades, symbol)
                added = 0
                mids: dict[str, float] = {}
                for trade in trades:
                    row = {
                        "product_id": trade.symbol,
                        "side": trade.side,
                        "price": trade.price,
                        "qty": trade.size,
                        "time": trade.ts,
                        "type": getattr(trade, "kind", "") or "",
                    }
                    parsed = parse_kraken_liq_trade(row, symbol=symbol)
                    if parsed is None or parsed.event_id in seen:
                        continue
                    seen.add(parsed.event_id)
                    added += worker.ingest((parsed,))
                    if trade.price > 0:
                        mids[parsed.underlying] = trade.price
                worker._mids.update(mids)
                if added:
                    worker.emit_snapshot(reason="kraken_liq")
            tickers = await asyncio.to_thread(
                worker.md.tickers, list(worker.kraken_symbols)
            )
            for t in tickers.values():
                und = parse_underlying(t.symbol)
                if und and t.mid > 0:
                    worker._mids[und] = t.mid
        except Exception as exc:  # noqa: BLE001
            log.debug("kraken poll failed: %s", exc)
        try:
            await asyncio.wait_for(stop.wait(), timeout=worker.kraken_poll_s)
        except asyncio.TimeoutError:
            pass


async def _snapshot_loop(worker: ShadowLiqWorker, stop: asyncio.Event) -> None:
    while worker.running and not stop.is_set():
        worker.emit_snapshot(reason="heartbeat")
        try:
            await asyncio.wait_for(stop.wait(), timeout=worker.snapshot_s)
        except asyncio.TimeoutError:
            pass


async def run_shadow(worker: ShadowLiqWorker, *, duration_s: float = 0.0) -> None:
    stop = asyncio.Event()

    def _stop(*_: Any) -> None:
        worker.stop()
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _stop)
        except NotImplementedError:
            pass
    use_shm = os.environ.get("BINANCE_MD_SHM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    um_coro = (
        _shm_um_loop(worker, stop)
        if use_shm
        else _ws_loop(worker, worker.um_ws, source="um", stop=stop)
    )
    tasks = [
        asyncio.create_task(um_coro, name="um"),
        asyncio.create_task(_snapshot_loop(worker, stop), name="hb"),
        asyncio.create_task(_kraken_poll(worker, stop), name="kraken"),
    ]
    # Optional: also tail C++ JSONL (BINANCE_MD_JSONL_TAIL=1). Deduped vs SHM.
    if _env_truthy("BINANCE_MD_JSONL_TAIL", False):
        jsonl_path = cpp_force_order_jsonl_path()
        if jsonl_path is not None:
            tasks.append(
                asyncio.create_task(
                    _jsonl_um_loop(worker, jsonl_path, stop), name="um_jsonl"
                )
            )
        else:
            log.info("BINANCE_MD_JSONL_TAIL set but JSONL path disabled")
    if worker.cfg.include_cm:
        tasks.append(
            asyncio.create_task(
                _ws_loop(worker, worker.cm_ws, source="cm", stop=stop), name="cm"
            )
        )
    if duration_s > 0:
        async def _timer() -> None:
            await asyncio.sleep(duration_s)
            _stop()

        tasks.append(asyncio.create_task(_timer(), name="timer"))
    try:
        await asyncio.gather(*tasks)
    finally:
        worker.sink.emit("stop", time.time(), accepted=worker.accepted)
        worker.sink.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shadow Binance UM liquidation clusters")
    parser.add_argument(
        "--output",
        default=_env_str(
            "KRAKEN_MM_LIQ_OUTPUT",
            "research/out/kraken_liq_reversal_shadow.jsonl",
        ),
    )
    parser.add_argument("--duration-s", type=float, default=0.0)
    parser.add_argument(
        "--kraken-poll-s",
        type=float,
        default=_env_float("KRAKEN_MM_LIQ_KRAKEN_POLL_S", 2.0),
    )
    parser.add_argument(
        "--snapshot-s",
        type=float,
        default=_env_float("KRAKEN_MM_LIQ_SNAPSHOT_S", 15.0),
    )
    parser.add_argument(
        "--um-ws",
        default=_env_str("KRAKEN_MM_LIQ_UM_WS", DEFAULT_UM_WS),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    if live_enabled():
        raise RuntimeError("liq reversal collector refuses KRAKEN_MM_LIVE* flags")
    cfg = LiqReversalConfig.from_env()
    worker = ShadowLiqWorker(
        output=Path(args.output),
        cfg=cfg,
        um_ws=args.um_ws,
        kraken_poll_s=args.kraken_poll_s,
        snapshot_s=args.snapshot_s,
        md=PublicFuturesMd(),
    )
    asyncio.run(run_shadow(worker, duration_s=max(0.0, args.duration_s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
