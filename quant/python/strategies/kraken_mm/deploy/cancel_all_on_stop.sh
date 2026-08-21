#!/usr/bin/env bash
# Best-effort cancel-all + disarm deadman on kraken-mm stop (gateway RPC only).
set -euo pipefail
export PYTHONPATH=/home/dev/dev/lab/quant/python/strategies
export KRAKEN_GATEWAY_URL="${KRAKEN_GATEWAY_URL:-unix:///run/user/${UID:-1000}/kraken-gateway.sock}"

PY=/home/dev/.venvs/dev/bin/python
if [[ ! -x "$PY" ]]; then
  PY=python3
fi

exec "$PY" - <<'PY'
from __future__ import annotations

import os
import sys
from pathlib import Path

env_path = Path.home() / ".env"
if env_path.is_file():
    for line in env_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))

from kraken_mm.gateway.client import GatewayClient
from kraken_mm.gateway.rpc import RpcError, default_gateway_url

url = os.environ.get("KRAKEN_GATEWAY_URL", "").strip() or default_gateway_url()
try:
    c = GatewayClient(url, timeout=20.0)
    try:
        d = c.disarm_deadman()
        print("Futures deadman disarm on stop:", d, flush=True)
    except Exception as e:
        print("Futures deadman disarm on stop failed:", e, flush=True)
    try:
        r = c.cancel_all_orders()
        print("Futures CancelAll on stop (gateway):", r, flush=True)
    except Exception as e:
        print("Futures CancelAll on stop failed:", e, flush=True)
    c.close()
except (OSError, RpcError) as e:
    print("gateway CancelAll skipped (unreachable):", e, flush=True)
sys.exit(0)
PY
