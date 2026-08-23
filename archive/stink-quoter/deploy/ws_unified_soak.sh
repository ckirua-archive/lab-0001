#!/usr/bin/env bash
# Shadow soak for STINK_GATEWAY_WS_UNIFIED=1 (Phase 11).
# Starts an isolated gateway on an ephemeral Unix socket — never touches prod.
#
# Usage:
#   deploy/ws_unified_soak.sh
#   STINK_WS_UNIFIED_SOAK_PRIVATE_WS=1 deploy/ws_unified_soak.sh   # creds required
#
# Prod flip (still default OFF on systemd unit):
#   mkdir -p ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d
#   printf '[Service]\nEnvironment=STINK_GATEWAY_WS_UNIFIED=1\n' \
#     > ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/ws-unified.conf
#   systemctl --user daemon-reload && systemctl --user restart stink-quoter-gateway-cpp.service
#
# Rollback: remove drop-in / unset STINK_GATEWAY_WS_UNIFIED + restart gateway.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UID_NUM="${UID:-$(id -u)}"
RUNTIME="${XDG_RUNTIME_DIR:-/run/user/${UID_NUM}}"
PROD_SOCK="${RUNTIME}/stink-quoter-gateway.sock"
SOCK="${STINK_WS_UNIFIED_SOAK_SOCK:-${TMPDIR:-/tmp}/stink-ws-unified-soak-${UID_NUM}.sock}"
GW_BIN="${ROOT}/gateway-cpp/build/stink-gateway"
GW_PID=""

log() { printf 'ws_unified_soak: %s\n' "$*" >&2; }

has_spot_creds() {
  [[ -n "${KRAKEN_SPOT_KEY:-}" && -n "${KRAKEN_SPOT_SECRET:-}" ]] \
    || [[ -n "${KRAKEN_KEY:-}" && -n "${KRAKEN_SECRET:-}" ]]
}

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

if [[ -S "${PROD_SOCK}" && "${STINK_WS_UNIFIED_SOAK_ALLOW_PROD:-0}" != "1" ]]; then
  log "prod socket ${PROD_SOCK} exists — soak uses isolated ${SOCK} (set STINK_WS_UNIFIED_SOAK_ALLOW_PROD=1 to override guard only)"
fi

if [[ ! -x "${GW_BIN}" ]]; then
  log "building stink-gateway"
  cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
  cmake --build gateway-cpp/build -j --target stink-gateway
fi

FUT_WS=0
SPOT_WS=0
if [[ "${STINK_WS_UNIFIED_SOAK_PRIVATE_WS:-0}" == "1" ]]; then
  has_fut_creds && FUT_WS=1 || log "no futures creds — STINK_FUTURES_PRIVATE_WS=0"
  has_spot_creds && SPOT_WS=1 || log "no spot creds — STINK_SPOT_PRIVATE_WS=0"
fi

rm -f "${SOCK}"
log "starting isolated gateway ws_unified=1 fut_ws=${FUT_WS} spot_ws=${SPOT_WS} url=unix://${SOCK}"
STINK_GATEWAY_WS_UNIFIED=1 \
STINK_FUTURES_PRIVATE_WS="${FUT_WS}" \
STINK_SPOT_PRIVATE_WS="${SPOT_WS}" \
STINK_GATEWAY_OWN_DEADMAN=0 \
STINK_GATEWAY_SHUTDOWN_REST=0 \
STINK_GATEWAY_METRICS=1 \
STINK_GATEWAY_HTTP_BACKEND="${STINK_GATEWAY_HTTP_BACKEND:-iouring}" \
  "${GW_BIN}" --url "unix://${SOCK}" \
  --log-file "${TMPDIR:-/tmp}/stink-ws-unified-soak.log" &
GW_PID=$!

export STINK_GATEWAY_URL="unix://${SOCK}"
export STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN=0
export STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS="${FUT_WS}"
export STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS="${SPOT_WS}"
"${ROOT}/deploy/wait_gateway_healthy.sh"

rpc() {
  python3 - "$@" <<'PY'
import json, os, socket, sys
url = os.environ["STINK_GATEWAY_URL"]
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

log "health (expect ws_unified=true)"
health="$(rpc health '{}')"
echo "$health" | python3 -c "
import json, sys
h = json.load(sys.stdin)
assert h.get('ok'), h
assert h.get('ws_unified') is True, 'ws_unified not enabled'
print('  ws_unified=', h.get('ws_unified'))
print('  http_backend=', h.get('http_backend'))
print('  fut_ws_enabled=', h.get('futures_private_ws_enabled'))
print('  spot_ws_enabled=', h.get('spot_private_ws_enabled'))
print('  ws_reconnect_total=', h.get('ws_reconnect_total'))
"

reconnect_before="$(echo "$health" | python3 -c "import json,sys; print(int(json.load(sys.stdin).get('ws_reconnect_total') or 0))")"

if [[ "${FUT_WS}" == "1" || "${SPOT_WS}" == "1" ]]; then
  log "reconnect smoke: restart gateway subprocess"
  kill "${GW_PID}" 2>/dev/null || true
  wait "${GW_PID}" 2>/dev/null || true
  GW_PID=""
  sleep 1
  STINK_GATEWAY_WS_UNIFIED=1 \
  STINK_FUTURES_PRIVATE_WS="${FUT_WS}" \
  STINK_SPOT_PRIVATE_WS="${SPOT_WS}" \
  STINK_GATEWAY_OWN_DEADMAN=0 \
  STINK_GATEWAY_SHUTDOWN_REST=0 \
  STINK_GATEWAY_METRICS=1 \
  STINK_GATEWAY_HTTP_BACKEND="${STINK_GATEWAY_HTTP_BACKEND:-iouring}" \
    "${GW_BIN}" --url "unix://${SOCK}" \
    --log-file "${TMPDIR:-/tmp}/stink-ws-unified-soak.log" &
  GW_PID=$!
  "${ROOT}/deploy/wait_gateway_healthy.sh"
  health2="$(rpc health '{}')"
  reconnect_after="$(echo "$health2" | python3 -c "import json,sys; print(int(json.load(sys.stdin).get('ws_reconnect_total') or 0))")"
  log "ws_reconnect_total before=${reconnect_before} after=${reconnect_after} (restart may reset counter in fresh process)"
else
  log "private WS off — reconnect smoke skipped (set STINK_WS_UNIFIED_SOAK_PRIVATE_WS=1 with creds for full path)"
fi

log "ping latency sample"
python3 - <<'PY'
import json, os, socket, time
url = os.environ["STINK_GATEWAY_URL"]
path = url[len("unix://"):]
lat = []
for _ in range(20):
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
p99 = lat[max(0, int(len(lat) * 0.99) - 1)]
print(f"  ping_us p50={lat[len(lat)//2]:.0f} p99={p99:.0f}")
PY

log "soak OK (isolated; prod STINK_GATEWAY_WS_UNIFIED remains default off)"
