"""Kraken Futures recovery / readiness probe (no trading, no unit starts).

Checks public REST/WS reachability and optional private REST health.
Never calls sendorder / cancel / deadman. Never starts systemd units.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.futures.shadow.kraken_probe")

UA = "stink-quoter-shadow-probe/0.1"
PUBLIC = "https://futures.kraken.com/derivatives/api/v3"
WS_URL = "wss://futures.kraken.com/ws/v1"


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
    except OSError:
        pass


def _http_get(url: str, *, timeout: float = 10.0) -> tuple[bool, float, str, Any]:
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            ms = (time.time() - t0) * 1000.0
            try:
                payload = json.loads(body.decode())
            except json.JSONDecodeError:
                return True, ms, "non_json", body[:120].decode("utf-8", "replace")
            return True, ms, "ok", payload
    except Exception as exc:
        ms = (time.time() - t0) * 1000.0
        return False, ms, f"{type(exc).__name__}: {exc}", None


def probe_public_rest() -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True, "endpoints": {}}
    for path in ("tickers", "instruments", "history?symbol=PF_XBTUSD"):
        url = f"{PUBLIC}/{path}"
        ok, ms, status, payload = _http_get(url)
        entry: dict[str, Any] = {"ok": ok, "latency_ms": round(ms, 1), "status": status}
        if ok and isinstance(payload, dict):
            entry["result"] = payload.get("result")
            if path.startswith("tickers"):
                ticks = payload.get("tickers") or []
                pf = [t for t in ticks if str(t.get("symbol", "")).startswith("PF_")]
                entry["n_tickers"] = len(ticks)
                entry["n_pf"] = len(pf)
            if path.startswith("instruments"):
                inst = payload.get("instruments") or []
                pf = [i for i in inst if str(i.get("symbol", "")).startswith("PF_")]
                entry["n_instruments"] = len(inst)
                entry["n_pf"] = len(pf)
        out["endpoints"][path.split("?")[0]] = entry
        out["ok"] = out["ok"] and ok
    return out


def probe_public_ws(*, timeout_s: float = 8.0) -> dict[str, Any]:
    """Brief public WS connect + ticker subscribe for PF_XBTUSD."""
    import asyncio
    import ssl

    from picows import WSListener, WSMsgType, WSTransport, ws_connect

    result: dict[str, Any] = {
        "ok": False,
        "connected": False,
        "subscribed": False,
        "ticker_seen": False,
        "latency_to_first_msg_ms": None,
        "error": "",
    }

    async def _run() -> None:
        t0 = time.time()
        state = {"got": False}

        class Listener(WSListener):
            def on_ws_connected(self, transport: WSTransport) -> None:
                result["connected"] = True
                payload = {
                    "event": "subscribe",
                    "feed": "ticker",
                    "product_ids": ["PF_XBTUSD"],
                }
                transport.send(WSMsgType.TEXT, json.dumps(payload).encode())

            def on_ws_frame(self, transport: WSTransport, frame) -> None:  # noqa: ANN001
                del transport
                if frame.msg_type != WSMsgType.TEXT:
                    return
                try:
                    msg = json.loads(frame.get_payload_as_utf8_text())
                except Exception:
                    return
                if result["latency_to_first_msg_ms"] is None:
                    result["latency_to_first_msg_ms"] = round((time.time() - t0) * 1000, 1)
                if msg.get("event") == "subscribed":
                    result["subscribed"] = True
                feed = str(msg.get("feed") or "")
                if feed == "ticker" or (msg.get("product_id") == "PF_XBTUSD" and "bid" in msg):
                    result["ticker_seen"] = True
                    state["got"] = True

            def on_ws_disconnected(self, transport: WSTransport) -> None:
                del transport

        ctx = ssl.create_default_context()
        transport, _ = await ws_connect(
            Listener,
            WS_URL,
            ssl_context=ctx,
            enable_auto_ping=True,
            auto_ping_idle_timeout=20.0,
            auto_ping_reply_timeout=10.0,
        )
        try:
            deadline = time.time() + timeout_s
            while time.time() < deadline and not state["got"]:
                await asyncio.sleep(0.05)
        finally:
            try:
                transport.disconnect()
            except Exception:
                pass
        result["ok"] = bool(
            result["connected"] and (result["subscribed"] or result["ticker_seen"])
        )

    try:
        asyncio.run(_run())
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["ok"] = False
    return result


def probe_private_rest() -> dict[str, Any]:
    """Read-only private REST (accounts / open positions / open orders)."""
    out: dict[str, Any] = {"ok": False, "skipped": False, "endpoints": {}}
    try:
        from stink_quoter.futures.rest import KrakenFuturesRest, load_futures_credentials

        src = load_futures_credentials()[2]
        client = KrakenFuturesRest()
        out["credential_source"] = src
    except Exception as exc:
        out["skipped"] = True
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    for name, fn in (
        ("accounts", lambda: client.accounts()),
        ("openpositions", lambda: client.open_positions()),
        ("openorders", lambda: client.open_orders()),
    ):
        t0 = time.time()
        try:
            payload = fn()
            ms = (time.time() - t0) * 1000.0
            entry: dict[str, Any] = {"ok": True, "latency_ms": round(ms, 1)}
            if isinstance(payload, list):
                entry["n"] = len(payload)
            elif isinstance(payload, dict):
                entry["keys"] = list(payload.keys())[:12]
                if name == "accounts":
                    flex = (payload.get("accounts") or {}).get("flex") or {}
                    entry["available_margin"] = flex.get("availableMargin")
            out["endpoints"][name] = entry
        except Exception as exc:
            out["endpoints"][name] = {
                "ok": False,
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }
    out["ok"] = all(v.get("ok") for v in out["endpoints"].values()) if out["endpoints"] else False
    return out


def probe_gateway_socket() -> dict[str, Any]:
    sock = os.environ.get(
        "STINK_GATEWAY_URL", f"unix:///run/user/{os.getuid()}/stink-quoter-gateway.sock"
    )
    out: dict[str, Any] = {"url": sock, "present": False, "note": "not started by probe"}
    if sock.startswith("unix://"):
        path = Path(sock.removeprefix("unix://"))
        out["present"] = path.exists()
        out["path"] = str(path)
    return out


def probe_units() -> dict[str, Any]:
    """Report unit active state without starting anything."""
    import subprocess

    units = (
        "stink-quoter-gateway.service",
        "stink-quoter-futures-live.service",
        "stink-quoter-live.service",
        "stink-quoter-shadow.service",
    )
    out: dict[str, Any] = {}
    for u in units:
        try:
            r = subprocess.run(
                ["systemctl", "--user", "is-active", u],
                capture_output=True,
                text=True,
                check=False,
            )
            out[u] = r.stdout.strip() or r.stderr.strip() or "unknown"
        except Exception as exc:
            out[u] = f"error: {exc}"
    return out


def readiness_gates(report: dict[str, Any]) -> dict[str, Any]:
    pub = report.get("public_rest") or {}
    ws = report.get("public_ws") or {}
    priv = report.get("private_rest") or {}
    units = report.get("units") or {}
    gates = {
        "public_rest_ok": bool(pub.get("ok")),
        "public_ws_ok": bool(ws.get("ok")),
        "private_rest_ok": bool(priv.get("ok")),
        "gateway_stopped": units.get("stink-quoter-gateway.service") in ("inactive", "dead", "failed"),
        "futures_live_stopped": units.get("stink-quoter-futures-live.service")
        in ("inactive", "dead", "failed"),
        "shadow_safe_to_run_market_only": bool(pub.get("ok") and ws.get("ok")),
        "full_shadow_needs_user_auth_restart": True,
    }
    gates["summary"] = (
        "market_only_ready"
        if gates["shadow_safe_to_run_market_only"]
        else "waiting_on_public_feeds"
    )
    if gates["private_rest_ok"] and gates["public_rest_ok"] and gates["public_ws_ok"]:
        gates["kraken_api_recovery"] = "healthy"
    elif gates["public_rest_ok"] and gates["public_ws_ok"]:
        gates["kraken_api_recovery"] = "public_ok_private_degraded_or_skipped"
    else:
        gates["kraken_api_recovery"] = "degraded"
    return gates


def run_probe(*, include_private: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {
        "ts": time.time(),
        "public_rest": probe_public_rest(),
        "public_ws": probe_public_ws(),
        "gateway_socket": probe_gateway_socket(),
        "units": probe_units(),
        "note": "Probe only — no trading units started, no orders sent.",
    }
    if include_private:
        report["private_rest"] = probe_private_rest()
    else:
        report["private_rest"] = {"ok": False, "skipped": True, "reason": "--no-private"}
    report["readiness"] = readiness_gates(report)
    return report


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Kraken futures recovery probe (no trading)")
    p.add_argument("--no-private", action="store_true")
    p.add_argument("--out", default=None, help="Write JSON report path")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    report = run_probe(include_private=not args.no_private)
    out_path = Path(
        args.out or (_ROOT / "logs" / "shadow" / "kraken_probe.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["readiness"], indent=2, sort_keys=True))
    print(f"full_report={out_path}")
    return 0 if report["readiness"].get("shadow_safe_to_run_market_only") else 1


if __name__ == "__main__":
    raise SystemExit(main())
