#!/usr/bin/env bash
# Build → ctest → restart C++ gateway → wait healthy → start live units.
# Rollback switches Alias/Conflicts back to the Python gateway unit.
#
# Usage:
#   deploy/gateway_roll.sh              # default: roll (cpp cutover)
#   deploy/gateway_roll.sh roll
#   deploy/gateway_roll.sh rollback     # python gateway + restart lives
#   deploy/gateway_roll.sh canary [--promote]  # gateway-only restart + RPC smoke
#
# Env:
#   STINK_GATEWAY_URL                  unix socket URL (default XDG runtime)
#   STINK_GATEWAY_ROLL_SKIP_CTEST=1    skip ctest
#   STINK_GATEWAY_ROLL_SKIP_LIVES=1    do not restart live units after gate
#   STINK_GATEWAY_HEALTH_TIMEOUT_S     passed through to wait_gateway_healthy
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ACTION="${1:-roll}"
UID_NUM="${UID:-$(id -u)}"
RUNTIME="${XDG_RUNTIME_DIR:-/run/user/${UID_NUM}}"
export STINK_GATEWAY_URL="${STINK_GATEWAY_URL:-unix://${RUNTIME}/stink-quoter-gateway.sock}"

CPP_UNIT=stink-quoter-gateway-cpp.service
PY_UNIT=stink-quoter-gateway.service
# When C++ owns Alias=stink-quoter-gateway.service, the Python unit file is kept
# as stink-quoter-gateway-python.service (see gateway-cpp/README.md).
PY_ROLLBACK_UNIT=stink-quoter-gateway-python.service
LIVE_UNITS=(stink-quoter-live.service stink-quoter-futures-live.service)

log() { printf 'gateway_roll: %s\n' "$*" >&2; }

user_systemctl() {
  systemctl --user "$@"
}

build_and_test() {
  log "building gateway-cpp"
  cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
  cmake --build gateway-cpp/build -j
  if [[ "${STINK_GATEWAY_ROLL_SKIP_CTEST:-0}" != "1" ]]; then
    log "running ctest"
    ctest --test-dir gateway-cpp/build --output-on-failure
  else
    log "skipping ctest (STINK_GATEWAY_ROLL_SKIP_CTEST=1)"
  fi
}

install_units_if_present() {
  local dest="${HOME}/.config/systemd/user"
  mkdir -p "$dest"
  for f in deploy/stink-quoter-*.service deploy/stink-quoter-*.timer; do
    [[ -f "$f" ]] || continue
    # Python rollback unit keeps a distinct name so it never overwrites C++ cutover.
    if [[ "$(basename "$f")" == "stink-quoter-gateway.service" ]]; then
      cp -f "$f" "$dest/stink-quoter-gateway-python.service"
      continue
    fi
    cp -f "$f" "$dest/"
  done
  user_systemctl daemon-reload
}

wait_healthy() {
  log "waiting for gateway healthy (${STINK_GATEWAY_URL})"
  "${ROOT}/deploy/wait_gateway_healthy.sh"
}

start_lives() {
  if [[ "${STINK_GATEWAY_ROLL_SKIP_LIVES:-0}" == "1" ]]; then
    log "skipping live restart (STINK_GATEWAY_ROLL_SKIP_LIVES=1)"
    return 0
  fi
  log "restarting live units"
  user_systemctl restart "${LIVE_UNITS[@]}" || true
  user_systemctl --no-pager --full status "${LIVE_UNITS[@]}" || true
}

roll_cpp() {
  build_and_test
  install_units_if_present
  log "stopping live units before gateway restart"
  user_systemctl stop "${LIVE_UNITS[@]}" 2>/dev/null || true

  # Prefer cpp unit; disable plain/python owners of the socket alias.
  if user_systemctl cat "$PY_UNIT" &>/dev/null; then
    user_systemctl disable --now "$PY_UNIT" 2>/dev/null || true
  fi
  if user_systemctl cat "$PY_ROLLBACK_UNIT" &>/dev/null; then
    user_systemctl disable --now "$PY_ROLLBACK_UNIT" 2>/dev/null || true
  fi

  log "enabling/restarting ${CPP_UNIT}"
  user_systemctl enable "$CPP_UNIT"
  user_systemctl restart "$CPP_UNIT"
  wait_healthy
  start_lives
  log "roll complete (cpp gateway)"
  user_systemctl --no-pager --full status "$CPP_UNIT" || true
}

rollback_python() {
  log "rollback → python gateway"
  install_units_if_present
  user_systemctl stop "${LIVE_UNITS[@]}" 2>/dev/null || true
  user_systemctl disable --now "$CPP_UNIT" 2>/dev/null || true

  # Prefer dedicated python unit name if present; else stock PY_UNIT.
  local target="$PY_UNIT"
  if user_systemctl cat "$PY_ROLLBACK_UNIT" &>/dev/null; then
    target="$PY_ROLLBACK_UNIT"
  fi
  log "enabling/restarting ${target}"
  user_systemctl enable "$target"
  user_systemctl restart "$target"
  wait_healthy
  start_lives
  log "rollback complete (python gateway via ${target})"
  user_systemctl --no-pager --full status "$target" || true
}

case "$ACTION" in
  roll|cutover|cpp)
    roll_cpp
    ;;
  rollback|python)
    rollback_python
    ;;
  build-only|build)
    build_and_test
    ;;
  canary)
    build_and_test
    install_units_if_present
    PROMOTE=0
    [[ "${2:-}" == "--promote" ]] && PROMOTE=1
    log "canary: restart ${CPP_UNIT} (lives stopped; use --promote to restart)"
    user_systemctl stop "${LIVE_UNITS[@]}" 2>/dev/null || true
    user_systemctl restart "$CPP_UNIT"
    log "canary: read-only RPC smoke (ping + health; relaxed WS/deadman gate)"
    STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN=0 \
    STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS=0 \
    STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS=0 \
      wait_healthy
    python3 - <<'PY'
import json, os, socket, sys
url = os.environ.get("STINK_GATEWAY_URL", "")
if not url.startswith("unix://"):
    sys.exit("canary requires unix STINK_GATEWAY_URL")
path = url[len("unix://"):]
for method in ("ping", "health"):
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": {}}) + "\n"
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(15)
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
        raise SystemExit(f"canary {method} failed: {resp['error']}")
    if method == "ping" and not resp.get("result", {}).get("ok"):
        raise SystemExit("canary ping not ok")
print("canary smoke ok")
PY
    if [[ "$PROMOTE" == "1" ]]; then
      start_lives
      log "canary --promote: live units restarted"
    else
      log "canary complete (gateway healthy; rerun with --promote to restart lives)"
    fi
    ;;
  -h|--help|help)
    sed -n '1,20p' "$0"
    exit 0
    ;;
  *)
    log "unknown action: $ACTION (expected roll|rollback|build-only|canary)"
    exit 2
    ;;
esac
