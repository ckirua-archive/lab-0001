# Deribit MM — distributed stack (gateway / tape / strategy units)

**Date:** 2026-08-20  
**LIVE unchanged:** `deribit-mm` stays AS-only with `DERIBIT_MM_MO_ALPHA=0` and **no** tape attach.

## Process boundaries

```text
┌─────────────────────┐     Unix RPC      ┌──────────────────────┐
│ deribit-gateway-cpp │◄──────────────────┤ deribit-mm (LIVE)    │
│ books/ticker/OE     │   + SHM MD/notify │ AS only, MO_ALPHA=0  │
└─────────▲───────────┘                   └──────────────────────┘
          │
          │ upstream OE
┌─────────┴───────────┐     Unix RPC      ┌──────────────────────────────┐
│ deribit-oe-router   │◄──────────────────┤ paper-* (VIA_OE_ROUTER=1) │
│ strategy_id + fuses │  + OE intent SHM │ cartea/basis/tox/discrete   │
└─────────────────────┘                   └──────────────────────────────┘
         ▲
         │ tape bus
┌─────────┴───────────┐
│ deribit-mm-tape     │
│ prints + Binance mid│
└─────────────────────┘
```

| Unit | Owns | Restart impact |
|------|------|----------------|
| `deribit-gateway-cpp` | Venue WS, OE, SHM BBO | All strategies lose OE/MD until back |
| `deribit-oe-router` | OE risk proxy + intent SHM | Paper + LIVE (`live-as`) on router sock; Kraken untouched |
| `deribit-mm-tape` | Public aggressor prints + Binance USDM mid → `unix:///tmp/deribit-mm-tape.sock` | Cartea/basis/tox lose feed; gateway + LIVE keep running |
| `deribit-mm` | LIVE AS quotes (no tape / no basis) | LIVE only |
| `deribit-mm-paper-cartea` | Paper Cartea soak | Cartea only |
| `deribit-mm-paper-basis` | Paper B1 basis (α=0.5, skew=0.05) | Basis only |
| `deribit-mm-paper-discrete-hedge` | Paper discrete soft-PT | Discrete only |

**Replace one strategy without blocking others:**  
`systemctl --user restart deribit-mm-paper-cartea` (or discrete). Do **not** restart gateway or tape unless the feed/OE plane itself needs a change.

## Auth note

Tape service loads `EnvironmentFile=~/.env` and calls `public/auth` so `trades.*.raw` is allowed (Deribit error 13778 otherwise). On auth/raw failure it falls back to `trades.future.BTC.100ms`.

## Tape API (JSON-RPC line protocol)

Sock: `DERIBIT_MM_TAPE_URL` (default `unix:///tmp/deribit-mm-tape.sock`)

| Method | Result |
|--------|--------|
| `health` | `{ok, seq, push_count, instruments, ws_connected, binance_mid, binance_ws_connected, …}` |
| `recent_prints` | `{prints:[{ts,price,size,side,instrument,trade_id,seq}], max_seq}` |
| `recent_binance_mid` | `{ok, symbol, ts, mid, bid, ask, bid_sz, ask_sz, ts_exch_ms, seq, stale}` |

Strategy client advances a per-instrument cursor so Cartea gets **new** prints; engine also dedupes by `trade_id`.
Paper-basis pulls `recent_binance_mid` (BTCUSDT) into `compute_quotes(binance_mid=…)`.

## Code

- Tape package: `lab/quant/python/strategies/deribit_mm/tape/`
- Runner wire: `runner.py` passes `recent_prints=` when tape attached
- Engine: `_mo_alpha_adjust` count-weight + trade_id dedupe
- Deploy: `deploy/deribit-mm-tape.service`, `paper-cartea.conf` (`TAPE_URL`), `wait_tape_healthy.sh`

## Install / ops

```bash
cp deploy/deribit-mm-tape.service ~/.config/systemd/user/
cp deploy/deribit-mm-paper-cartea.service ~/.config/systemd/user/
cp deploy/paper-cartea.conf ~/.config/systemd/user/deribit-mm-paper-cartea.service.d/
cp deploy/deribit-mm-paper-basis.service ~/.config/systemd/user/
mkdir -p ~/.config/systemd/user/deribit-mm-paper-basis.service.d
cp deploy/paper-basis.conf ~/.config/systemd/user/deribit-mm-paper-basis.service.d/
systemctl --user daemon-reload
systemctl --user enable --now deribit-mm-tape
systemctl --user restart deribit-mm-paper-cartea   # optional if client schema change
systemctl --user enable --now deribit-mm-paper-basis
# LIVE untouched:
systemctl --user status deribit-mm   # MO_ALPHA=0, no BASIS/TAPE
```

Proof Cartea active: journal shows `tape bus attached` and periodic `mo_alpha name=…`.
Proof Binance mid: `journalctl --user -u deribit-mm-tape` shows `binance_mid=…`; paper-basis shows `basis name=… reason=basis_skew|basis_fair`.

## OE risk router (paper cutover)

```text
gateway-cpp ← deribit-oe-router ← paper-cartea / basis / toxicity / discrete-hedge
                (LIVE deribit-mm still talks to gateway-cpp directly)
```

- Unit: `deribit-oe-router.service` → `unix:///tmp/deribit-oe-router.sock`
- All `deribit-mm-paper-*` point at the router (`VIA_OE_ROUTER=1`, unique `STRATEGY_ID`, `Wants`/`After` router, no `PartOf`).
- OE SHM intent ring: strategy→router wake (`DERIBIT_OE_SHM=1`).
- LIVE cutover: **enabled** via `deploy/live-via-oe-router.conf` (`STRATEGY_ID=live-as`); see `OE_ROUTER.md`.

### Markout logger (ops)


Runner schedules fill markouts → `deribit_mm.fills_markouts` (horizons 1s/5s/30s). Logging-only; safe on LIVE without flipping quote features. Paper rows use `live=0`.
