#!/usr/bin/env bash
set -euo pipefail
URL="${DERIBIT_MM_TAPE_URL:-unix:///tmp/deribit-mm-tape.sock}"
TRIES="${1:-30}"
export DERIBIT_MM_TAPE_URL="$URL"
export PYTHONPATH="/home/dev/dev/lab/quant/python/strategies${PYTHONPATH:+:$PYTHONPATH}"
for i in $(seq 1 "$TRIES"); do
  if /home/dev/.venvs/dev/bin/python -c 'from deribit_mm.tape import TapeClient; h=TapeClient().health(); raise SystemExit(0 if h.get("ok") else 1)'; then
    echo "tape healthy ($URL)"
    exit 0
  fi
  sleep 1
done
echo "tape not healthy after ${TRIES}s ($URL)" >&2
exit 1
