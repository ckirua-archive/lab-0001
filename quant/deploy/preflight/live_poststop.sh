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

args=()
if [[ $# -gt 0 && "$1" != -* ]]; then
  args+=(--venue "$1")
  shift
fi
args+=("$@")

exec "$PY" "$SELF_DIR/live_poststop.py" "${args[@]}"
