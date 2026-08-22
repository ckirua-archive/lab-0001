#!/usr/bin/env bash
# Smoke-collect overlapping HIP-3 × Kraken TradFi books/trades (public MD only).
# No orders. No private credentials. LIVE OE stays off.
#
# Default: 30s AAPL into package research cache (or RWA_RAW_DIR).
# Production durability wants /var/rwa/raw — needs write perms + systemd unit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RWA_COLLECTOR="${RWA_COLLECTOR:-/home/dev/dev/lab/rwa/collector-rs/target/release/rwa-collector}"
UNDERLYING="${1:-AAPL}"
SECONDS_RUN="${2:-30}"
DATA_DIR="${RWA_RAW_DIR:-$ROOT/research/cache/rwa_smoke}"

if [[ ! -x "$RWA_COLLECTOR" ]]; then
  echo "missing collector binary: $RWA_COLLECTOR" >&2
  echo "build: (cd /home/dev/dev/lab/rwa/collector-rs && cargo build --release)" >&2
  exit 1
fi

mkdir -p "$DATA_DIR"
echo "collecting underlying=$UNDERLYING seconds=$SECONDS_RUN data-dir=$DATA_DIR"
exec "$RWA_COLLECTOR" \
  --data-dir "$DATA_DIR" \
  --underlying "$UNDERLYING" \
  --run-for-seconds "$SECONDS_RUN"
