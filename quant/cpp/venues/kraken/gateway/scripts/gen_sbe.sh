#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCHEMA="${ROOT}/sbe/stink-gateway.xml"
OUT="${ROOT}/generated/sbe"
JAR="/tmp/sbe-tool.jar"

mkdir -p "${OUT}"

note_handwritten() {
  cat <<EOF
Note: SBE code generation skipped.
Hand-written flyweights are used instead:
  include/stink_gateway/sbe_ping.hpp
Schema reference: ${SCHEMA}
EOF
}

if [[ -f "${JAR}" ]]; then
  echo "Generating SBE codecs from ${SCHEMA}"
  if java -jar "${JAR}" \
    -Dsbe.output.dir="${OUT}" \
    -Dsbe.target.namespace=stink.gateway.sbe \
    -Dsbe.java.generate.interfaces=true \
    "${SCHEMA}"; then
    echo "Generated SBE headers under ${OUT}"
    exit 0
  fi
  echo "Warning: ${JAR} present but code generation failed." >&2
fi

note_handwritten
