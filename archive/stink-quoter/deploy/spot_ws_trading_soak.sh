#!/usr/bin/env bash
# Shadow soak for spot WS trading (Phase 8 / 11).
# Default: isolated gateway subprocess — never hits prod socket.
#
# Usage:
#   deploy/spot_ws_trading_soak.sh
#   STINK_SPOT_WS_TRADING=1 deploy/spot_ws_trading_soak.sh   # cancel_after probe on isolated gw
#   STINK_SPOT_WS_TRADING_SOAK_PROD=1 deploy/spot_ws_trading_soak.sh   # read-only prod socket
#
# Rollback: unset STINK_SPOT_WS_TRADING and restart gateway.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UID_NUM="${UID:-$(id -u)}"
RUNTIME="${XDG_RUNTIME_DIR:-/run/user/${UID_NUM}}"
PROD_SOCK="${RUNTIME}/stink-quoter-gateway.sock"
PROD_URL="unix://${PROD_SOCK}"
ISOLATED_SOCK="${STINK_SPOT_WS_TRADING_SOAK_SOCK:-${TMPDIR:-/tmp}/stink-spot-ws-trading-soak-${UID_NUM}.sock}"
GW_BIN="${ROOT}/gateway-cpp/build/stink-gateway"
GW_PID=""
MANAGE_GW=0

log() { printf 'spot_ws_soak: %s\n' "$*" >&2; }

teardown() {
  if [[ "${MANAGE_GW}" == "1" && -n "${GW_PID}" ]] && kill -0 "${GW_PID}" 2>/dev/null; then
    log "stopping isolated gateway (pid ${GW_PID})"
    kill "${GW_PID}" 2>/dev/null || true
    wait "${GW_PID}" 2>/dev/null || true
  fi
  if [[ "${MANAGE_GW}" == "1" ]]; then
    rm -f "${ISOLATED_SOCK}"
  fi
}
trap teardown EXIT INT TERM

rpc() {
  python3 - "$@" <<'PY'
import json, os, socket, sys
url = os.environ.get("STINK_GATEWAY_URL", "")
if not url.startswith("unix://"):
    raise SystemExit("only unix gateway URLs supported in soak")
path = url[len("unix://"):]
method, params = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
req = json.dumps({"jsonrpc":"2.0","id":1,"method":method,"params":params}) + "\n"
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(30)
s.connect(path)
s.sendall(req.encode())
buf = b""
while b"\n" not in buf:
    chunk = s.recv(65536)
    if not chunk:
        break
    buf += chunk
s.close()
resp = json.loads(buf.decode().split("\n", 1)[0])
if "error" in resp:
    raise SystemExit(f"RPC error {method}: {resp['error']}")
print(json.dumps(resp.get("result", {})))
PY
}

start_isolated_gateway() {
  if [[ ! -x "${GW_BIN}" ]]; then
    log "building stink-gateway"
    cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
    cmake --build gateway-cpp/build -j --target stink-gateway
  fi
  rm -f "${ISOLATED_SOCK}"
  local spot_ws=0
  if has_spot_creds; then spot_ws=1; else log "no spot creds — STINK_SPOT_PRIVATE_WS=0"; fi
  log "starting isolated gateway url=unix://${ISOLATED_SOCK} spot_ws=${spot_ws} spot_trading=${STINK_SPOT_WS_TRADING:-0}"
  STINK_SPOT_WS_TRADING="${STINK_SPOT_WS_TRADING:-0}" \
  STINK_FUTURES_PRIVATE_WS=0 \
  STINK_SPOT_PRIVATE_WS="${spot_ws}" \
  STINK_GATEWAY_OWN_DEADMAN=0 \
  STINK_GATEWAY_SHUTDOWN_REST=0 \
  STINK_GATEWAY_METRICS=1 \
  STINK_GATEWAY_HTTP_BACKEND="${STINK_GATEWAY_HTTP_BACKEND:-iouring}" \
    "${GW_BIN}" --url "unix://${ISOLATED_SOCK}" \
    --log-file "${TMPDIR:-/tmp}/stink-spot-ws-trading-soak.log" &
  GW_PID=$!
  MANAGE_GW=1
  export STINK_GATEWAY_URL="unix://${ISOLATED_SOCK}"
  export STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN=0
  export STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS=0
  export STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS="${spot_ws}"
  "${ROOT}/deploy/wait_gateway_healthy.sh"
}

has_spot_creds() {
  [[ -n "${KRAKEN_SPOT_KEY:-}" && -n "${KRAKEN_SPOT_SECRET:-}" ]] \
    || [[ -n "${KRAKEN_KEY:-}" && -n "${KRAKEN_SECRET:-}" ]]
}

if [[ "${STINK_SPOT_WS_TRADING_SOAK_PROD:-0}" == "1" ]]; then
  export STINK_GATEWAY_URL="${STINK_GATEWAY_URL:-${PROD_URL}}"
  log "prod mode (STINK_SPOT_WS_TRADING_SOAK_PROD=1) url=${STINK_GATEWAY_URL}"
  case "${STINK_GATEWAY_URL}" in
    "${PROD_URL}"|unix://${PROD_SOCK}) ;;
    *)
      log "prod mode requires prod socket ${PROD_URL} (got ${STINK_GATEWAY_URL})"
      exit 2
      ;;
  esac
else
  if [[ -n "${STINK_GATEWAY_URL:-}" && "${STINK_GATEWAY_URL}" == "${PROD_URL}" ]]; then
    log "refusing prod socket without STINK_SPOT_WS_TRADING_SOAK_PROD=1"
    exit 2
  fi
  if [[ -n "${STINK_GATEWAY_URL:-}" && "${STINK_GATEWAY_URL}" != "unix://${ISOLATED_SOCK}" ]]; then
    log "custom STINK_GATEWAY_URL=${STINK_GATEWAY_URL} (not prod — external gateway)"
  else
    start_isolated_gateway
  fi
fi

log "health (expect spot_ws_trading_enabled=0 on prod unless explicitly enabled)"
health="$(rpc health '{}')"
echo "$health" | python3 -c "import json,sys; h=json.load(sys.stdin); assert h.get('ok'); print('  http_backend=', h.get('http_backend')); print('  spot_ws_trading_enabled=', h.get('spot_ws_trading_enabled')); print('  spot_ws_trading_ready=', h.get('spot_ws_trading_ready'))"

log "ping latency sample (JSON-RPC)"
python3 - <<'PY'
import json, os, socket, time
url = os.environ["STINK_GATEWAY_URL"]
path = url[len("unix://"):]
lat = []
for i in range(20):
    t0 = time.perf_counter()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(path)
    s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}\n')
    buf = b""
    while b"\n" not in buf:
        buf += s.recv(4096)
    s.close()
    lat.append((time.perf_counter() - t0) * 1e6)
lat.sort()
p99 = lat[int(len(lat)*0.99)-1]
print(f"  ping_us p50={lat[len(lat)//2]:.0f} p99={p99:.0f}")
PY

if [[ "${STINK_SPOT_WS_TRADING:-0}" == "1" ]]; then
  log "WS trading flag ON — probing cancel_after (timeout only, no orders)"
  rpc spot.cancel_after '{"timeout": 0}' || log "cancel_after probe skipped (no creds or not ready)"
else
  log "STINK_SPOT_WS_TRADING not set — soak stays read-only"
fi

log "soak OK"
