#!/usr/bin/env bash
# Daily inventory-MM shadow health — JSONL line count, target stability, basis bps.
set -euo pipefail

ROOT="${STINK_ROOT:-/home/dev/dev/lab/stink-quoter}"
LOG_DIR="${STINK_MM_SHADOW_LOG_DIR:-$ROOT/logs/inventory_mm_shadow}"
TARGETS="$LOG_DIR/targets.jsonl"
METRICS="$ROOT/logs/shadow/metrics.json"
PAIRS="${STINK_MM_PAIRS:-PF_XBTUSD,PF_ETHUSD,PF_HYPEUSD}"

echo "=== mm shadow daily check $(date -Is) ==="
if [[ ! -f "$TARGETS" ]]; then
  echo "WARN: missing $TARGETS (shadow service may be down)"
  exit 1
fi

lines=$(wc -l < "$TARGETS")
echo "targets.jsonl lines=$lines"
if [[ "$lines" -lt 10 ]]; then
  echo "WARN: low line count — expect growth when shadow is active"
fi

# Last target per MVP pair (fields: pair, target, basis_bps if present)
for pair in $(echo "$PAIRS" | tr ',' ' '); do
  pair=$(echo "$pair" | tr -d ' ')
  last=$(grep "\"pair\":\"$pair\"" "$TARGETS" 2>/dev/null | tail -1 || true)
  if [[ -z "$last" ]]; then
    echo "WARN: no targets logged for $pair"
    continue
  fi
  target=$(echo "$last" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print(r.get('target','?'))" 2>/dev/null || echo "?")
  basis=$(echo "$last" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print(r.get('basis_bps','-'))" 2>/dev/null || echo "-")
  echo "  $pair target=$target basis_bps=$basis"
done

if [[ -f "$METRICS" ]]; then
  echo "shadow metrics: $(cat "$METRICS")"
fi

echo "OK: shadow check complete"
