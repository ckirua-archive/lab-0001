#!/usr/bin/env bash
# Tier B1 — Futures WS order spike: REST vs WS prototype bench (isolated gateway).
#
# Kraken Futures private WS (wss://futures.kraken.com/ws/v1) supports subscription
# feeds only (fills, open_orders, open_positions, account_log). Order entry is REST-only
# (/derivatives/api/v3/sendorder). Benches REST submit+cancel; WS order path is stub/N/A.
#
# Usage:
#   deploy/futures_ws_order_spike.sh                              # dry (default): ping only
#   STINK_FUTURES_WS_SPIKE_DRY=0 deploy/futures_ws_order_spike.sh # live post-only + cancel
#   STINK_FUTURES_WS_SPIKE_ROUNDS=10 STINK_FUTURES_WS_SPIKE_DRY=0 deploy/futures_ws_order_spike.sh
#
# Never enables STINK_FUTURES_WS_TRADING on prod.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UID_NUM="${UID:-$(id -u)}"
RUNTIME="${XDG_RUNTIME_DIR:-/run/user/${UID_NUM}}"
PROD_SOCK="${RUNTIME}/stink-quoter-gateway.sock"
PROD_URL="unix://${PROD_SOCK}"
SOCK="${STINK_FUTURES_WS_SPIKE_SOCK:-${TMPDIR:-/tmp}/stink-fut-ws-spike-${UID_NUM}.sock}"
GW_BIN="${ROOT}/gateway-cpp/build/stink-gateway"
GW_PID=""
DRY="${STINK_FUTURES_WS_SPIKE_DRY:-1}"
ROUNDS="${STINK_FUTURES_WS_SPIKE_ROUNDS:-5}"
SYM="${STINK_FUTURES_WS_SPIKE_SYMBOL:-PF_XBTUSD}"

log() { printf 'fut_ws_spike: %s\n' "$*" >&2; }

has_fut_creds() {
  [[ -n "${KRAKEN_FUTURES_API_KEY:-}" && -n "${KRAKEN_FUTURES_API_SECRET:-}" ]] \
    || [[ -n "${KRAKEN_FUTURES_KEY:-}" && -n "${KRAKEN_FUTURES_SECRET:-}" ]] \
    || [[ -n "${KRAKEN_KEY:-}" && -n "${KRAKEN_SECRET:-}" ]]
}

teardown() {
  if [[ -n "${GW_PID}" ]] && kill -0 "${GW_PID}" 2>/dev/null; then
    log "stopping isolated gateway (pid ${GW_PID})"
    kill "${GW_PID}" 2>/dev/null || true
    wait "${GW_PID}" 2>/dev/null || true
  fi
  rm -f "${SOCK}"
}
trap teardown EXIT INT TERM

if [[ "${STINK_FUTURES_WS_SPIKE_PROD:-0}" == "1" ]]; then
  export STINK_GATEWAY_URL="${STINK_GATEWAY_URL:-${PROD_URL}}"
  log "prod read-only mode url=${STINK_GATEWAY_URL}"
else
  if [[ -n "${STINK_GATEWAY_URL:-}" && "${STINK_GATEWAY_URL}" == "${PROD_URL}" ]]; then
    log "refusing prod socket without STINK_FUTURES_WS_SPIKE_PROD=1"
    exit 2
  fi
  if [[ ! -x "${GW_BIN}" ]]; then
    log "building stink-gateway"
    cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
    cmake --build gateway-cpp/build -j --target stink-gateway
  fi
  FUT_PRIV=0
  if has_fut_creds; then FUT_PRIV=1; else log "no futures creds in env — private WS off"; fi
  rm -f "${SOCK}"
  log "starting isolated gateway unix://${SOCK} dry=${DRY} rounds=${ROUNDS} fut_priv=${FUT_PRIV}"
  STINK_FUTURES_WS_TRADING=0 \
  STINK_FUTURES_PRIVATE_WS="${FUT_PRIV}" \
  STINK_SPOT_PRIVATE_WS=0 \
  STINK_GATEWAY_OWN_DEADMAN=0 \
  STINK_GATEWAY_SHUTDOWN_REST=0 \
  STINK_GATEWAY_METRICS=1 \
  STINK_GATEWAY_HTTP_BACKEND="${STINK_GATEWAY_HTTP_BACKEND:-iouring}" \
    "${GW_BIN}" --url "unix://${SOCK}" \
    --log-file "${TMPDIR:-/tmp}/stink-fut-ws-spike.log" &
  GW_PID=$!
  export STINK_GATEWAY_URL="unix://${SOCK}"
  export STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN=0
  export STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS="${FUT_PRIV}"
  export STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS=0
  "${ROOT}/deploy/wait_gateway_healthy.sh"
fi

log "=== B1 research ==="
log "Futures WS wss://futures.kraken.com/ws/v1: private feeds only (no sendOrder API)."
log "Futures REST POST /derivatives/api/v3/sendorder → gateway futures.send_order."
log "Spot contrast: wss://ws-auth.kraken.com/ v2 add_order (STINK_SPOT_WS_TRADING)."

export STINK_FUTURES_WS_SPIKE_DRY="${DRY}"
export STINK_FUTURES_WS_SPIKE_ROUNDS="${ROUNDS}"
export STINK_FUTURES_WS_SPIKE_SYMBOL="${SYM}"
export STINK_FUTURES_WS_SPIKE_FUT_PRIV="${FUT_PRIV:-0}"

python3 - <<'PY'
import json, os, socket, sys, time, uuid

url = os.environ["STINK_GATEWAY_URL"]
path = url[len("unix://"):]
dry = os.environ.get("STINK_FUTURES_WS_SPIKE_DRY", "1") == "1"
rounds = int(os.environ.get("STINK_FUTURES_WS_SPIKE_ROUNDS", "5"))
sym = os.environ.get("STINK_FUTURES_WS_SPIKE_SYMBOL", "PF_XBTUSD")
fut_priv = os.environ.get("STINK_FUTURES_WS_SPIKE_FUT_PRIV", "0") == "1"


def rpc(method, params=None, timeout=60.0):
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}) + "\n"
    t0 = time.perf_counter()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(path)
    s.sendall(req.encode())
    buf = b""
    while b"\n" not in buf:
        buf += s.recv(65536)
    s.close()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    resp = json.loads(buf.decode().split("\n", 1)[0])
    if "error" in resp:
        raise RuntimeError(f"{method}: {resp['error']}")
    return resp.get("result", {}), dt_ms


health, _ = rpc("health", {})
priv = health.get("private_ws") or {}
print(f"  health ok={health.get('ok')} http_backend={health.get('http_backend')}")
print(f"  fut_private_ws_healthy={priv.get('healthy')}")
print(f"  fut_ws_trading_enabled={health.get('fut_ws_trading_enabled', False)}")
print(f"  fut_ws_trading_ready={health.get('fut_ws_trading_ready', False)}")
print("  WS order path: NOT AVAILABLE (Kraken Futures WS has no order-entry feed)")

send_lat, cancel_lat, round_lat = [], [], []
errors = 0

if dry or not fut_priv:
    ping_lat = []
    for _ in range(max(rounds, 5)):
        _, ms = rpc("ping", {})
        ping_lat.append(ms)
    ping_lat.sort()
    print(f"  dry/ping n={len(ping_lat)} p50={ping_lat[len(ping_lat)//2]:.1f}ms p99={ping_lat[max(0,int(len(ping_lat)*0.99)-1)]:.1f}ms")
    if dry:
        print("  REST order bench skipped (STINK_FUTURES_WS_SPIKE_DRY=1)")
    else:
        print("  REST order bench skipped (no futures creds in env)")
else:
    meta, _ = rpc("futures.instrument_meta", {"symbols": [sym]})
    tick = float((meta.get(sym) or {}).get("tick_size", 0.5) or 0.5)
    size_dec = int((meta.get(sym) or {}).get("size_decimals", 4) or 4)
    min_size = 10 ** (-size_dec)
    tickers, _ = rpc("futures.tickers", {})
    mark = 100000.0
    if isinstance(tickers, list):
        for row in tickers:
            if str(row.get("symbol") or row.get("tag") or "") == sym:
                mark = float(row.get("markPrice") or row.get("last") or row.get("bid") or mark)
                break
    limit_px = round(mark * 0.5 / tick) * tick

    for i in range(rounds):
        cli = f"spk{i:02d}{uuid.uuid4().hex[:6]}"[:16]
        try:
            t0 = time.perf_counter()
            send, send_ms = rpc(
                "futures.send_order",
                {
                    "symbol": sym,
                    "side": "buy",
                    "size": min_size,
                    "orderType": "post",
                    "limitPrice": limit_px,
                    "postOnly": True,
                    "cliOrdId": cli,
                },
            )
            send_lat.append(send_ms)
            oid = str(
                send.get("order_id")
                or send.get("orderId")
                or (send.get("sendStatus") or {}).get("order_id")
                or ""
            )
            if not oid and isinstance(send.get("orderEvents"), list):
                for ev in send["orderEvents"]:
                    oid = str(ev.get("order_id") or ev.get("orderId") or oid)
            if not oid:
                raise RuntimeError(f"no order_id: {send!r}")
            _, cancel_ms = rpc("futures.cancel_order", {"order_id": oid, "cli_ord_id": None})
            cancel_lat.append(cancel_ms)
            round_lat.append((time.perf_counter() - t0) * 1000.0)
        except Exception as e:
            errors += 1
            print(f"  round {i} error: {e}", file=sys.stderr)
    try:
        rpc("futures.cancel_all_orders", {"symbol": sym})
    except Exception:
        pass

    def pct(xs, p):
        if not xs:
            return None
        xs = sorted(xs)
        return xs[max(0, min(len(xs) - 1, int(len(xs) * p) - 1))]

    print(f"  REST send_order n={len(send_lat)} p50={pct(send_lat,0.5):.1f}ms p99={pct(send_lat,0.99):.1f}ms")
    print(f"  REST cancel_order n={len(cancel_lat)} p50={pct(cancel_lat,0.5):.1f}ms p99={pct(cancel_lat,0.99):.1f}ms")
    print(f"  REST round_trip n={len(round_lat)} p50={pct(round_lat,0.5):.1f}ms p99={pct(round_lat,0.99):.1f}ms errors={errors}")

print("  B2 gate: NO-GO — WS cannot beat REST by >30% p50 without Kraken Futures WS order API")
PY

log "spike OK (go/no-go: PHASE_HANDOFF Tier B1)"
