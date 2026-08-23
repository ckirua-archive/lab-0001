#!/usr/bin/env bash
# Deribit LIVE profile guard (ExecStartPre for deribit-mm.service).
#
# This used to check a hand-written list of env expectations. It now delegates to
# the shared preflight gate so Deribit and Kraken enforce the same invariants
# from one implementation:
#
#   quant/deploy/preflight/live_preflight.py
#   quant/deploy/preflight/profiles/deribit-mm.service.conf
#
# The shared gate is a superset of the old check: same pinned selectors, plus
# drop-in precedence, byte-compile + import of the entrypoint, NUL-byte scan,
# singleton gateway/router/runner, and stale pidfile/socket detection.
#
# Hand run:
#   deploy/validate_live_profile.sh                       # gate deribit-mm.service
#   deploy/validate_live_profile.sh --explain             # show every check
#
# The legacy env-only assertions remain below as a fallback so this guard still
# fails closed if the monorepo checkout is missing.
set -uo pipefail

SHARED_GATE=/home/dev/dev/lab/quant/deploy/preflight/live_preflight.sh
UNIT="${PREFLIGHT_UNIT:-deribit-mm.service}"

if [[ -x "$SHARED_GATE" ]]; then
  exec "$SHARED_GATE" --unit "$UNIT" "$@"
fi

printf 'validate_live_profile: WARN shared gate %s missing; falling back to legacy env checks\n' \
  "$SHARED_GATE" >&2

fail() {
  printf 'validate_live_profile: REFUSING LIVE START: %s\n' "$*" >&2
  exit 1
}

expect() {
  local name="$1"
  local expected="$2"
  local actual="${!name-}"
  [[ "$actual" == "$expected" ]] ||
    fail "$name expected=$expected actual=${actual:-<unset>}"
}

expect DERIBIT_MM_LIVE_ORDERS 1
expect DERIBIT_MM_QUOTE_MODEL join_as
expect DERIBIT_MM_AS_GAMMA 0.1
expect DERIBIT_MM_MO_ALPHA 1
expect DERIBIT_MM_TREND_FAIR 1
expect DERIBIT_MM_BASIS_FEATURES 0
expect DERIBIT_MM_TOXICITY 0
expect DERIBIT_MM_DISCRETE_HEDGE 0
expect DERIBIT_MM_FAIR_MID 0
expect DERIBIT_MM_CARRY_TARGET 0
expect DERIBIT_MM_TAPE 1
expect DERIBIT_MM_VIA_OE_ROUTER 1
expect DERIBIT_MM_STRATEGY_ID live-cartea
expect DERIBIT_GATEWAY_URL unix:///tmp/deribit-oe-router.sock

printf 'validate_live_profile: PASS model=join_as gamma=0.1 mo_alpha=1 trend=1 live=1 router=1 strategy=live-cartea\n'
