#!/usr/bin/env bash
# Optional Java SBE codegen (Phase 9). Requires java + sbe-all.jar on PATH or SBE_JAR.
# Checked-in generated/sbe/stink_gateway_sbe.hpp wraps hand codecs until Java tool is wired in CI.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XML="${ROOT}/sbe/stink-gateway.xml"
OUT="${ROOT}/generated/sbe"
JAR="${SBE_JAR:-sbe-all.jar}"
if [[ ! -f "$XML" ]]; then
  echo "missing schema: $XML" >&2
  exit 1
fi
if ! command -v java >/dev/null 2>&1 || [[ ! -f "$JAR" ]]; then
  echo "SBE codegen skipped (java or $JAR missing); using checked-in wrapper" >&2
  exit 0
fi
mkdir -p "$OUT"
java -Dsbe.output.dir="$OUT" -jar "$JAR" "$XML"
echo "SBE codegen wrote to $OUT"
