# Deploy policy

**Allowlist only.** Nothing outside this list may be enabled as a live trading stack
from the quant monorepo.

## Enabled (live / gateway pair)

| Unit | Role | Working tree |
|------|------|----------------|
| `deribit-gateway-cpp.service` | Deribit C++ WSS gateway | `quant/cpp/venues/deribit/gateway` |
| `deribit-mm.service` | Deribit BTC futures MM | `quant/python/strategies` (`python -m deribit_mm.runner`) |
| `kraken-gateway-cpp.service` | Kraken Futures C++ gateway | `quant/cpp/venues/kraken/gateway` |
| `kraken-mm.service` | Kraken PF_/FF_ MM (gateway) | `quant/python/strategies` (`python -m kraken_mm --live`) |

Deribit remains the primary live stack. Kraken base units ship with
`KRAKEN_MM_LIVE_ORDERS=0` (dry intents only). Live-order drop-ins under
`~/.config/systemd/user/*.service.d/` are operator-owned; do not flip them from
docs edits. Do **not** unmask masked `stink-quoter-*` units.

## Enabled (paper / sim — not live OE)

| Unit | Role | Notes |
|------|------|--------|
| `kraken-mm-sim.service` | Kraken public MD + paper fills | `KRAKEN_MM_LIVE=0` only; no gateway; optional alongside gateway dry |
| `hype-gateway-cpp` + `hype-mm-paper` | Native HYPE MD + paper join_as | `HL_DEX=native`; LIVE=0; not xyz |

## Explicitly not enabled

| Venue / unit | Status |
|--------------|--------|
| `hip3-gateway-cpp` / any `hip3_mm` / xyz | Gateway tree under quant; **no** enable (xyz); use `hype-gateway-cpp` for native HYPE |
| `okx-gateway-cpp` / any `okx_mm` | Same |
| `binance-md-cpp` | MD-only forceOrder feed (allowlisted; no OE) |
| `stink-quoter-*` | Masked; **no** unmask |
| Other lab strategies | Out of scope for quant allowlist |

## Preflight gate

Every LIVE unit runs `deploy/preflight/live_preflight.sh %n` as its last
`ExecStartPre` and refuses to start on any deviation from its profile in
`deploy/preflight/profiles/<unit>.conf`. See `deploy/preflight/README.md`.

| Unit | Gate wired via | Post-stop verification |
|------|----------------|------------------------|
| `kraken-mm.service` | `kraken-mm.service.d/zzz-preflight-gate.conf` | `ExecStopPost=live_poststop.sh kraken` |
| `deribit-mm.service` | `zzz-live-profile.conf` -> `deribit_mm/deploy/validate_live_profile.sh` (delegates) | `ExecStopPost=live_poststop.sh deribit` (Step 1 live-cartea) |

**Approved LIVE symbols live in the profile, not the environment.** Adding a
traded symbol requires editing `[instruments].allow`; a `*_INSTRUMENTS` env tweak
makes the gate refuse the start and name the offending symbol.

## Rules

1. Do **not** `systemctl --user enable/start` non-allowlisted **live** strategy units as part of
   quant work. Allowlisted Kraken units above are the exception (paper default).
2. Keep `*_LIVE_ORDERS` flips deliberate and out of band from this POLICY file.
3. After path moves: update user units + `daemon-reload` + restart allowlisted units
   only; verify `active` and gateway health (Deribit / Kraken) or journal ticks
   (`kraken-mm-sim`).
