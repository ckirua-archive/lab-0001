#!/usr/bin/env bash
# Post-stop cancel-all verification. Wire as ExecStopPost (never ExecStop, which
# systemd runs BEFORE SIGTERM and which therefore races the runner's own
# shutdown CancelAll):
#
#   [Service]
#   ExecStopPost=/home/dev/dev/lab/quant/deploy/preflight/live_poststop.sh kraken
#
# Hand run (verifies the book right now, exits non-zero if it is not clean):
#
#   deploy/preflight/live_poststop.sh kraken --strict
#
# Always exits 0 without --strict so a noisy stop cannot trip Restart= or block
# the next start; failures are reported as loud ERROR journal lines instead.
set -uo pipefail

SELF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PY="${PREFLIGHT_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x /home/dev/.venvs/dev/bin/python ]]; then
    PY=/home/dev/.venvs/dev/bin/python
  else
    PY=python3
  fi
fi

export PYTHONPATH="${PYTHONPATH:-/home/dev/dev/lab/quant/python/strategies}"

# Dual-live safety: venue-wide cancel_all would wipe ETH quotes if BTC
# (or this hook) runs while kraken-mm-eth is still quoting. Skip cancel_all
# for the duration of a gateway cutover / dual-live window.
if [[ "${1:-}" == "kraken" ]]; then
  if systemctl --user is-active --quiet kraken-mm-eth.service 2>/dev/null; then
    echo "live_poststop: WARN venue=kraken skip cancel_all because kraken-mm-eth is active" >&2
    exit 0
  fi
fi

args=()
if [[ $# -gt 0 && "$1" != -* ]]; then
  args+=(--venue "$1")
  shift
fi
args+=("$@")

exec "$PY" "$SELF_DIR/live_poststop.py" "${args[@]}"
