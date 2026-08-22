#!/usr/bin/env bash
# Rebuild libstink_gateway_shm.so and restart live strategy units only.
# Does NOT restart the gateway (Wave-2 runs this after gateway_roll canary).
#
# Usage:
#   deploy/reload_lives_shm.sh
#   STINK_RELOAD_LIVES_SKIP_BUILD=1 deploy/reload_lives_shm.sh
#
# Env:
#   STINK_GATEWAY_CXX              compiler (default g++-16)
#   STINK_RELOAD_LIVES_SKIP_BUILD  skip cmake build
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LIVE_UNITS=(stink-quoter-live.service stink-quoter-futures-live.service)
SHM_SO="${ROOT}/gateway-cpp/build/libstink_gateway_shm.so"

log() { printf 'reload_lives_shm: %s\n' "$*" >&2; }

if [[ "${STINK_RELOAD_LIVES_SKIP_BUILD:-0}" != "1" ]]; then
  log "building libstink_gateway_shm.so"
  cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
  cmake --build gateway-cpp/build -j --target stink_gateway_shm
fi

if [[ ! -f "${SHM_SO}" ]]; then
  log "missing ${SHM_SO} after build"
  exit 1
fi
log "shm library ready: ${SHM_SO}"

log "restarting live units: ${LIVE_UNITS[*]}"
systemctl --user restart "${LIVE_UNITS[@]}"
systemctl --user --no-pager --full status "${LIVE_UNITS[@]}" || true
log "reload complete (gateway untouched)"
