#!/usr/bin/env bash
# Permanently disable local inventory-mm shadow (observe-only runs on another client).
# Safe to re-run; does NOT touch stink-quoter-inventory-mm (live MM).
set -euo pipefail

UNIT=stink-quoter-inventory-mm-shadow.service
USER_UNIT_DIR="${HOME}/.config/systemd/user"

systemctl --user stop "$UNIT" 2>/dev/null || true
systemctl --user disable "$UNIT" 2>/dev/null || true
rm -f "${USER_UNIT_DIR}/default.target.wants/${UNIT}"

if [[ -f "${USER_UNIT_DIR}/${UNIT}" && ! -L "${USER_UNIT_DIR}/${UNIT}" ]]; then
  rm -f "${USER_UNIT_DIR}/${UNIT}"
fi

# Mask blocks future enable/start even if a deploy copy recreates the unit file.
systemctl --user mask "$UNIT" 2>/dev/null || ln -sf /dev/null "${USER_UNIT_DIR}/${UNIT}"

systemctl --user daemon-reload
echo "disable_mm_shadow_local: ${UNIT} stopped, disabled, masked"
