#!/usr/bin/env bash
# Best-effort flatten futures orders on stop (prefer gateway; does not touch spot).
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
        # Disarm the gateway-owned renew loop before CancelAll.  If Kraken is
        # unavailable, CancelAll can raise; disarming first still prevents the
        # gateway from continuing trading requests after this unit has stopped.
        d = c.call("futures.disarm_deadman")
        print("Futures deadman disarm on stop:", d)
        r = c.call("futures.cancel_all_orders")
        print("Futures CancelAll on stop (gateway):", r.get("cancelStatus") if isinstance(r, dict) else r)
        c.close()
        raise SystemExit(0)
    except Exception as e:
        print("gateway futures CancelAll failed, falling back to direct:", e)

try:
    from stink_quoter.futures.rest import KrakenFuturesRest

    c = KrakenFuturesRest()
    r = c.cancel_all_orders()
    print("Futures CancelAll on stop (direct):", r.get("cancelStatus") or r.get("result"))
    try:
        c.cancel_all_orders_after(0)
    except Exception as e:
        print("disable deadman:", e)
except Exception as e:
    print("Futures CancelAll on stop failed:", e)
    sys.exit(0)
PY
