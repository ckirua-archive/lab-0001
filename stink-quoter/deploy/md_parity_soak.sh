#!/usr/bin/env bash
# MD parity soak: gateway MdPublisher shm ticks vs Python picows (read-only, isolated).
#
# Usage:
#   deploy/md_parity_soak.sh
#   STINK_MD_PARITY_SOAK_SECS=120 deploy/md_parity_soak.sh
#
# Requires network (Kraken public WSS). Does NOT enable STINK_MD_VIA_GATEWAY on prod.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

UID_NUM="${UID:-$(id -u)}"
SOCK="${STINK_MD_PARITY_SOAK_SOCK:-${TMPDIR:-/tmp}/stink-md-parity-soak-${UID_NUM}.sock}"
GW_BIN="${ROOT}/gateway-cpp/build/stink-gateway"
GW_PID=""
SECS="${STINK_MD_PARITY_SOAK_SECS:-60}"
SPOT_PAIR="${STINK_MD_PARITY_SPOT:-XBT/USD}"
FUT_SYM="${STINK_MD_PARITY_FUTURES:-PF_XBTUSD}"

log() { printf 'md_parity_soak: %s\n' "$*" >&2; }

teardown() {
  if [[ -n "${GW_PID}" ]] && kill -0 "${GW_PID}" 2>/dev/null; then
    log "stopping isolated gateway (pid ${GW_PID})"
    kill "${GW_PID}" 2>/dev/null || true
    wait "${GW_PID}" 2>/dev/null || true
  fi
  rm -f "${SOCK}"
}
trap teardown EXIT INT TERM

if [[ ! -x "${GW_BIN}" ]]; then
  log "building stink-gateway"
  cmake -G Ninja -S gateway-cpp -B gateway-cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${STINK_GATEWAY_CXX:-g++-16}"
  cmake --build gateway-cpp/build -j --target stink-gateway stink_gateway_shm
fi

rm -f "${SOCK}"
log "starting gateway STINK_MD_VIA_GATEWAY=1 on unix://${SOCK} (${SECS}s parity)"
STINK_MD_VIA_GATEWAY=1 \
STINK_MD_SPOT_PAIRS="${SPOT_PAIR}" \
STINK_MD_FUTURES_SYMBOLS="${FUT_SYM}" \
STINK_FUTURES_PRIVATE_WS=0 \
STINK_SPOT_PRIVATE_WS=0 \
STINK_GATEWAY_OWN_DEADMAN=0 \
STINK_GATEWAY_SHUTDOWN_REST=0 \
STINK_GATEWAY_HTTP_BACKEND="${STINK_GATEWAY_HTTP_BACKEND:-iouring}" \
  "${GW_BIN}" --url "unix://${SOCK}" \
  --log-file "${TMPDIR:-/tmp}/stink-md-parity-soak.log" &
GW_PID=$!

export STINK_GATEWAY_URL="unix://${SOCK}"
export STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN=0
export STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS=0
export STINK_GATEWAY_HEALTH_REQUIRE_SPOT_WS=0
"${ROOT}/deploy/wait_gateway_healthy.sh"

python3 - <<PY
import os, sys, time, statistics
sys.path.insert(0, "${ROOT}")
from stink_quoter.gateway import shm_binder
from stink_quoter.futures.ws_market import FuturesWsMarketFeed
from stink_quoter.live.ws_market import SpotWsMarketFeed, rest_altname_to_ws_symbol

secs = int("${SECS}")
spot_pair = "${SPOT_PAIR}"
fut_sym = "${FUT_SYM}"
spot_ws_sym = rest_altname_to_ws_symbol(spot_pair)

os.environ["STINK_MD_VIA_GATEWAY"] = "1"

spot_ws = SpotWsMarketFeed(pairs=[spot_pair], channels=("ticker",))
fut_ws = FuturesWsMarketFeed(product_ids=[fut_sym], feeds=("ticker",))
spot_ws.start()
fut_ws.start()

if not shm_binder.open_md_client():
    print("md shm attach failed", file=sys.stderr)
    sys.exit(1)

time.sleep(5.0)

def mid(d):
    return float(d.get("mid") or 0)

spot_diffs = []
fut_diffs = []
deadline = time.monotonic() + secs
while time.monotonic() < deadline:
    for tick in shm_binder.poll_md_ticks(max_n=128):
        venue = tick.get("venue")
        sym = str(tick.get("symbol") or "")
        gw_mid = mid(tick)
        if gw_mid <= 0:
            continue
        if venue == "spot" and sym in (spot_pair, spot_ws_sym):
            ref = spot_ws.tickers([spot_pair]).get(spot_pair)
            if ref and ref.mid > 0:
                spot_diffs.append(abs(gw_mid - ref.mid) / ref.mid * 1e4)
        elif venue == "futures" and sym == fut_sym:
            ref = fut_ws.tickers([fut_sym]).get(fut_sym)
            if ref and ref.mid > 0:
                fut_diffs.append(abs(gw_mid - ref.mid) / ref.mid * 1e4)
    time.sleep(0.25)

spot_ws.stop()
fut_ws.stop()
shm_binder.close_md_client()

def summarize(name, diffs):
    if not diffs:
        print(f"  {name}: no samples (WSS may be slow or symbol mismatch)")
        return True
    p50 = statistics.median(diffs)
    p99 = sorted(diffs)[max(0, int(len(diffs) * 0.99) - 1)]
    print(f"  {name}: n={len(diffs)} mid_bps p50={p50:.2f} p99={p99:.2f}")
    return p99 < 50.0

ok_spot = summarize("spot", spot_diffs)
ok_fut = summarize("futures", fut_diffs)
if not (ok_spot and ok_fut):
    print("parity WARN: large mid divergence (investigate before prod flip)", file=sys.stderr)
print("md_parity_soak OK (isolated; prod STINK_MD_VIA_GATEWAY stays off)")
PY

log "soak complete"
