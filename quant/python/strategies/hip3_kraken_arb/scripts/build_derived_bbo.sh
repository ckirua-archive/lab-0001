#!/usr/bin/env bash
# Decode finalized WAL → NDJSON → derived BBO (preserves received_time_ns).
set -euo pipefail

RAW_DIR="${1:-${RWA_RAW_DIR:-/var/rwa/raw}}"
DERIVED_DIR="${2:-${RWA_DERIVED_DIR:-/home/dev/var/rwa/derived}}"
LABEL="${3:-all}"
RWA_ROOT="/home/dev/dev/lab/rwa"
TMP_NDJSON="$(mktemp /tmp/rwa_ndjson.XXXXXX.ndjson)"
trap 'rm -f "$TMP_NDJSON"' EXIT

mkdir -p "$DERIVED_DIR"
mapfile -t SEGS < <(find "$RAW_DIR" -type f -name '*.wal.zst' | sort)
if [[ ${#SEGS[@]} -eq 0 ]]; then
  echo "no .wal.zst under $RAW_DIR" >&2
  exit 1
fi

python3 "$RWA_ROOT/analyze_wal.py" "${SEGS[@]}" --ndjson "$TMP_NDJSON"
OUT="$DERIVED_DIR/${LABEL}_bbo.ndjson"
python3 "$RWA_ROOT/build_features.py" "$TMP_NDJSON" --output "$OUT"
echo "wrote $OUT"
