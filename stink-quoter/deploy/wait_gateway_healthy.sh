#!/usr/bin/env bash
# Health-gate for stink-quoter live units: wait until the shared gateway reports
# deadman armed + futures/spot private WS healthy (when those feeds are enabled).
#
# Usage (ExecStartPre):
#   deploy/wait_gateway_healthy.sh
#
# Env:
#   STINK_GATEWAY_URL          unix:///path.sock or tcp://host:port (required)
#   STINK_GATEWAY_HEALTH_TIMEOUT_S   total wait budget (default 90)
#   STINK_GATEWAY_HEALTH_POLL_S      sleep between polls (default 2)
#   STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN   1|0 (default 1)
#   STINK_GATEWAY_HEALTH_ARM_DEADMAN       1|0 (default 0) arm via RPC after gate passes
#   STINK_FUTURES_DEADMAN_S                timeout for arm (default 90)
#   STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS    1|0 (default 1)
#   STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS   1|0 (default 1)
set -euo pipefail

TIMEOUT_S="${STINK_GATEWAY_HEALTH_TIMEOUT_S:-90}"
POLL_S="${STINK_GATEWAY_HEALTH_POLL_S:-2}"
REQUIRE_DM="${STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN:-1}"
REQUIRE_FUT="${STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS:-1}"
REQUIRE_SPOT="${STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS:-1}"
URL="${STINK_GATEWAY_URL:-unix:///run/user/${UID:-1000}/stink-quoter-gateway.sock}"

export STINK_GATEWAY_URL="$URL"
export STINK_GATEWAY_HEALTH_TIMEOUT_S="$TIMEOUT_S"
export STINK_GATEWAY_HEALTH_POLL_S="$POLL_S"
export STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN="$REQUIRE_DM"
export STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS="$REQUIRE_FUT"
export STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS="$REQUIRE_SPOT"

# Prefer repo venv; fall back to python3.
PY="${STINK_GATEWAY_HEALTH_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x /home/dev/.venvs/dev/bin/python ]]; then
    PY=/home/dev/.venvs/dev/bin/python
  else
    PY=python3
  fi
fi

exec "$PY" - "$URL" <<'PY'
from __future__ import annotations

import json
import os
import socket
import sys
import time
import urllib.parse


def parse_url(url: str) -> tuple[str, str | tuple[str, int]]:
    url = (url or "").strip()
    if url.startswith("unix://"):
        return "unix", url[len("unix://") :]
    if url.startswith("tcp://"):
        rest = url[len("tcp://") :]
        host, _, port_s = rest.partition(":")
        return "tcp", (host or "127.0.0.1", int(port_s or "0"))
    if url.startswith("/") or url.startswith("@"):
        return "unix", url
    raise SystemExit(f"unsupported STINK_GATEWAY_URL={url!r}")


def rpc_call(url: str, method: str, params: dict | None = None, timeout_s: float = 5.0) -> dict:
    kind, target = parse_url(url)
    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
        + "\n"
    ).encode()
    if kind == "unix":
        path = target  # type: ignore[assignment]
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect(path)
    else:
        host, port = target  # type: ignore[misc]
        sock = socket.create_connection((host, port), timeout=timeout_s)
        sock.settimeout(timeout_s)
    try:
        sock.sendall(req)
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    finally:
        sock.close()
    if not buf:
        raise RuntimeError(f"empty RPC response for {method}")
    msg = json.loads(buf.split(b"\n", 1)[0].decode())
    if "error" in msg:
        raise RuntimeError(msg["error"])
    return dict(msg.get("result") or {})


def rpc_health(url: str, timeout_s: float = 5.0) -> dict:
    return rpc_call(url, "health", {}, timeout_s=timeout_s)


def truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def check(h: dict) -> tuple[bool, list[str]]:
    problems: list[str] = []
    req_dm = truthy(os.environ.get("STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN", "1"))
    req_fut = truthy(os.environ.get("STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS", "1"))
    req_spot = truthy(os.environ.get("STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS", "1"))

    if not h.get("ok"):
        problems.append("health.ok is false")

    dm = h.get("deadman") or {}
    if req_dm:
        if not isinstance(dm, dict) or not dm.get("armed"):
            problems.append("deadman not armed")

    fut_enabled = h.get("futures_private_ws_enabled", True)
    priv = h.get("private_ws")
    if req_fut and fut_enabled:
        if not isinstance(priv, dict) or not priv.get("healthy"):
            problems.append("futures private WS not healthy")

    spot_enabled = h.get("spot_private_ws_enabled", True)
    spot = h.get("spot_private_ws")
    if req_spot and spot_enabled:
        if not isinstance(spot, dict) or not spot.get("healthy"):
            problems.append("spot private WS not healthy")

    return (not problems), problems


def arm_deadman_if_requested(url: str) -> None:
    if not truthy(os.environ.get("STINK_GATEWAY_HEALTH_ARM_DEADMAN", "0")):
        return
    timeout_s = int(float(os.environ.get("STINK_FUTURES_DEADMAN_S", "90") or 90))
    if timeout_s <= 0:
        raise RuntimeError("STINK_FUTURES_DEADMAN_S must be > 0 when arming deadman")
    result = rpc_call(url, "futures.arm_deadman", {"timeout_s": timeout_s}, timeout_s=20.0)
    armed = bool(result.get("armed"))
    if not armed:
        h = rpc_health(url)
        dm = h.get("deadman") if isinstance(h.get("deadman"), dict) else {}
        armed = bool(dm.get("armed"))
    if not armed:
        raise RuntimeError(f"futures.arm_deadman did not report armed: {result!r}")
    print(
        f"wait_gateway_healthy: deadman armed timeout_s={timeout_s}",
        flush=True,
    )


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STINK_GATEWAY_URL", "")
    if not url:
        print("wait_gateway_healthy: STINK_GATEWAY_URL unset", file=sys.stderr)
        return 1
    timeout_s = float(os.environ.get("STINK_GATEWAY_HEALTH_TIMEOUT_S", "90") or 90)
    poll_s = float(os.environ.get("STINK_GATEWAY_HEALTH_POLL_S", "2") or 2)
    deadline = time.time() + max(1.0, timeout_s)
    last_problems: list[str] = ["not checked yet"]
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            h = rpc_health(url)
            ok, problems = check(h)
            if ok:
                print(
                    f"wait_gateway_healthy: ready after {attempt} poll(s) "
                    f"uptime_s={h.get('uptime_s')} impl={h.get('impl')}",
                    flush=True,
                )
                arm_deadman_if_requested(url)
                return 0
            last_problems = problems
            print(
                f"wait_gateway_healthy: waiting ({'; '.join(problems)})",
                flush=True,
            )
        except Exception as e:
            last_problems = [str(e)]
            print(f"wait_gateway_healthy: gateway not ready ({e})", flush=True)
        time.sleep(max(0.2, poll_s))
    print(
        f"wait_gateway_healthy: timed out after {timeout_s}s — {'; '.join(last_problems)}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
PY
