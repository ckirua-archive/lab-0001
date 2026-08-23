#!/usr/bin/env bash
# 1h MD shadow parity soak (isolated gateway + picows reference).
#
# Usage:
#   deploy/md_shadow_1h.sh
#   STINK_MD_SHADOW_SOAK_SECS=300 deploy/md_shadow_1h.sh   # quick sample
#
# Does NOT enable STINK_MD_VIA_GATEWAY on prod.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STINK_MD_PARITY_SOAK_SECS="${STINK_MD_SHADOW_SOAK_SECS:-3600}"
exec "${ROOT}/deploy/md_parity_soak.sh"
