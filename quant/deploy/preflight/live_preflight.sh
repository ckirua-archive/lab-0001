#!/usr/bin/env bash
# Shared LIVE preflight gate. Use as the LAST ExecStartPre of a LIVE unit:
#
#   [Service]
#   ExecStartPre=/home/dev/dev/lab/quant/deploy/preflight/live_preflight.sh %n
#
# Hand run (offline, read-only, no side effects):
#
#   deploy/preflight/live_preflight.sh --unit kraken-mm.service --explain
#   deploy/preflight/live_preflight.sh --unit deribit-mm.service --explain
#
# Exit 0 = safe to start. Non-zero = systemd refuses to start the unit, with the
# reason on the preceding journal FAIL line.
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

# systemd passes %n (the unit name) as the sole positional argument; anything
# starting with "-" is forwarded to the Python CLI untouched.
args=()
if [[ $# -gt 0 && "$1" != -* ]]; then
  args+=(--unit "$1")
  shift
fi
args+=("$@")

# Self-check before handing over: a gate that cannot parse itself fails closed,
# and a bare Python traceback in the journal is not an actionable reason. This
# is the same corruption class the gate exists to catch (an editor writing
# UTF-16/NUL bytes into a .py), so say so plainly.
for src in "$SELF_DIR"/live_preflight.py "$SELF_DIR"/probes.py "$SELF_DIR"/unitfile.py; do
  if [[ ! -f "$src" ]]; then
    printf 'live_preflight: REFUSING LIVE START: gate source %s is missing\n' \
      "$src" >&2
    exit 1
  fi
  if LC_ALL=C grep -qUaP '\x00' "$src" 2>/dev/null; then
    printf 'live_preflight: REFUSING LIVE START: the preflight gate itself is corrupt (NUL bytes in %s, likely a UTF-16 write). Restore the gate before starting LIVE.\n' \
      "$src" >&2
    exit 1
  fi
done

exec "$PY" "$SELF_DIR/live_preflight.py" "${args[@]}"
