#!/usr/bin/env bash
# Wait until deribit-gateway health RPC reports connected.
#
# Env:
#   DERIBIT_GATEWAY_URL              unix:///path.sock (default /tmp/deribit-gateway.sock)
#   DERIBIT_GATEWAY_HEALTH_TIMEOUT_S  total wait (default 60)
#   DERIBIT_GATEWAY_HEALTH_POLL_S     poll interval (default 1)
set -euo pipefail

TIMEOUT_S="${DERIBIT_GATEWAY_HEALTH_TIMEOUT_S:-60}"
POLL_S="${DERIBIT_GATEWAY_HEALTH_POLL_S:-1}"
URL="${DERIBIT_GATEWAY_URL:-unix:///tmp/deribit-gateway.sock}"

PY="${DERIBIT_GATEWAY_HEALTH_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x /home/dev/.venvs/dev/bin/python ]]; then
    PY=/home/dev/.venvs/dev/bin/python
  else
    PY=python3
  fi
fi

export DERIBIT_GATEWAY_URL="$URL"
export DERIBIT_GATEWAY_HEALTH_TIMEOUT_S="$TIMEOUT_S"
export DERIBIT_GATEWAY_HEALTH_POLL_S="$POLL_S"

exec "$PY" - <<'PY'
from __future__ import annotations

import os
import sys
import time

from deribit_mm.gateway.client import GatewayClient
from deribit_mm.gateway.rpc import RpcError

url = os.environ["DERIBIT_GATEWAY_URL"]
timeout_s = float(os.environ.get("DERIBIT_GATEWAY_HEALTH_TIMEOUT_S", "60"))
poll_s = float(os.environ.get("DERIBIT_GATEWAY_HEALTH_POLL_S", "1"))
deadline = time.monotonic() + timeout_s
last = "not started"
attempt = 0
while time.monotonic() < deadline:
    attempt += 1
    try:
        client = GatewayClient(url=url, timeout=5.0)
        try:
            h = client.health()
        finally:
            client.close()
        if h.get("ok") or h.get("connected"):
            print(
                f"wait_gateway_healthy: ready after {attempt} poll(s) "
                f"instruments={h.get('instruments')} authed={h.get('authed')}",
                flush=True,
            )
            sys.exit(0)
        last = f"ok={h.get('ok')} connected={h.get('connected')} err={h.get('last_error')}"
        print(f"wait_gateway_healthy: waiting ({last})", flush=True)
    except (OSError, RpcError, TimeoutError) as e:
        last = str(e)
        print(f"wait_gateway_healthy: gateway not ready ({e})", flush=True)
    time.sleep(poll_s)

print(f"wait_gateway_healthy: timed out after {timeout_s}s — {last}", file=sys.stderr)
sys.exit(1)
PY
