#!/usr/bin/env bash
# Health-gate for kraken-mm: wait until kraken-gateway-cpp reports ok (+ optional
# futures private WS / deadman). Prefer kraken_mm GatewayClient.
#
# Usage (ExecStartPre):
#   deploy/wait_gateway_healthy.sh
#
# Env:
#   KRAKEN_GATEWAY_URL                 unix:///path.sock (default $XDG_RUNTIME_DIR)
#   KRAKEN_GATEWAY_HEALTH_TIMEOUT_S    total wait (default 90)
#   KRAKEN_GATEWAY_HEALTH_POLL_S       poll interval (default 2)
#   KRAKEN_GATEWAY_HEALTH_REQUIRE_DEADMAN  1|0 (default 0 — chicken/egg on restart)
#   KRAKEN_GATEWAY_HEALTH_REQUIRE_FUT_WS   1|0 (default 1)
#   KRAKEN_GATEWAY_HEALTH_ARM_DEADMAN      1|0 (default 0) arm via RPC after gate
#   KRAKEN_MM_DEADMAN_S / KRAKEN_GATEWAY_FUTURES_DEADMAN_S  arm timeout (default 90)
set -euo pipefail

TIMEOUT_S="${KRAKEN_GATEWAY_HEALTH_TIMEOUT_S:-90}"
POLL_S="${KRAKEN_GATEWAY_HEALTH_POLL_S:-2}"
REQUIRE_DM="${KRAKEN_GATEWAY_HEALTH_REQUIRE_DEADMAN:-0}"
REQUIRE_FUT="${KRAKEN_GATEWAY_HEALTH_REQUIRE_FUT_WS:-1}"
URL="${KRAKEN_GATEWAY_URL:-unix:///run/user/${UID:-1000}/kraken-gateway.sock}"

export KRAKEN_GATEWAY_URL="$URL"
export KRAKEN_GATEWAY_HEALTH_TIMEOUT_S="$TIMEOUT_S"
export KRAKEN_GATEWAY_HEALTH_POLL_S="$POLL_S"
export KRAKEN_GATEWAY_HEALTH_REQUIRE_DEADMAN="$REQUIRE_DM"
export KRAKEN_GATEWAY_HEALTH_REQUIRE_FUT_WS="$REQUIRE_FUT"
export PYTHONPATH="${PYTHONPATH:-/home/dev/dev/lab/quant/python/strategies}"

PY="${KRAKEN_GATEWAY_HEALTH_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x /home/dev/.venvs/dev/bin/python ]]; then
    PY=/home/dev/.venvs/dev/bin/python
  else
    PY=python3
  fi
fi

exec "$PY" - <<'PY'
from __future__ import annotations

import os
import sys
import time

from kraken_mm.gateway.client import GatewayClient
from kraken_mm.gateway.rpc import RpcError


def truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def arm_deadman_if_requested(client: GatewayClient) -> None:
    if not truthy(os.environ.get("KRAKEN_GATEWAY_HEALTH_ARM_DEADMAN", "0")):
        return
    timeout_s = int(
        float(
            os.environ.get("KRAKEN_MM_DEADMAN_S")
            or os.environ.get("KRAKEN_GATEWAY_FUTURES_DEADMAN_S")
            or os.environ.get("STINK_FUTURES_DEADMAN_S")
            or 90
        )
    )
    if timeout_s <= 0:
        raise RuntimeError("deadman timeout must be > 0 when arming")
    result = client.arm_deadman(timeout_s)
    armed = bool(result.get("armed"))
    if not armed:
        h = client.health()
        dm = h.get("deadman") if isinstance(h.get("deadman"), dict) else {}
        armed = bool(dm.get("armed"))
    if not armed:
        raise RuntimeError(f"futures.arm_deadman did not report armed: {result!r}")
    print(f"wait_gateway_healthy: deadman armed timeout_s={timeout_s}", flush=True)


def main() -> int:
    url = os.environ.get("KRAKEN_GATEWAY_URL", "")
    if not url:
        print("wait_gateway_healthy: KRAKEN_GATEWAY_URL unset", file=sys.stderr)
        return 1
    timeout_s = float(os.environ.get("KRAKEN_GATEWAY_HEALTH_TIMEOUT_S", "90") or 90)
    poll_s = float(os.environ.get("KRAKEN_GATEWAY_HEALTH_POLL_S", "2") or 2)
    require_dm = truthy(os.environ.get("KRAKEN_GATEWAY_HEALTH_REQUIRE_DEADMAN", "0"))
    require_fut = truthy(os.environ.get("KRAKEN_GATEWAY_HEALTH_REQUIRE_FUT_WS", "1"))
    deadline = time.time() + max(1.0, timeout_s)
    last = "not checked yet"
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        client: GatewayClient | None = None
        try:
            client = GatewayClient(url=url, timeout=5.0)
            h = client.wait_healthy(
                timeout_s=max(0.5, poll_s),
                poll_s=0.2,
                require_deadman=require_dm,
                require_fut_ws=require_fut,
            )
            print(
                f"wait_gateway_healthy: ready after {attempt} poll(s) "
                f"uptime_s={h.get('uptime_s')} impl={h.get('impl')} "
                f"authed={h.get('authed')}",
                flush=True,
            )
            arm_deadman_if_requested(client)
            return 0
        except (OSError, RpcError, TimeoutError) as e:
            last = str(e)
            print(f"wait_gateway_healthy: gateway not ready ({e})", flush=True)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
        time.sleep(max(0.2, poll_s))
    print(
        f"wait_gateway_healthy: timed out after {timeout_s}s — {last}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
PY
