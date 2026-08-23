#!/usr/bin/env bash
# Best-effort flatten spot orders on service stop (prefer gateway, else direct).
set -euo pipefail
export PYTHONPATH=/home/dev/dev/lab/stink-quoter
exec /home/dev/.venvs/dev/bin/python - <<'PY'
import os, sys
from pathlib import Path

for line in (Path.home() / ".env").read_text().splitlines():
    s = line.strip()
    if not s or s.startswith("#") or "=" not in s:
        continue
    k, v = s.split("=", 1)
    os.environ.setdefault(k.strip(), v.strip().strip("'\""))
sys.path.insert(0, "/home/dev/dev/lab/stink-quoter")

gw = os.environ.get("STINK_GATEWAY_URL", "").strip()
if gw:
    try:
        from stink_quoter.gateway.client import GatewayClient

        c = GatewayClient(gw, timeout=20.0)
        r = c.call("spot.cancel_all")
        print("CancelAll on stop (gateway):", r)
        c.close()
        raise SystemExit(0)
    except Exception as e:
        print("gateway CancelAll failed, falling back to direct:", e)

try:
    from stink_quoter.live.kraken_private import KrakenPrivateClient

    c = KrakenPrivateClient()
    r = c.cancel_all()
    print("CancelAll on stop (direct):", r)
except Exception as e:
    print("CancelAll on stop failed:", e)
    sys.exit(0)
PY
