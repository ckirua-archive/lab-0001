# Deribit OE risk router (`deribit-oe-router`)

**Date:** 2026-08-21  
**Status:** paper cutover complete. **LIVE OE is direct to `deribit-gateway-cpp`**
(`unix:///tmp/deribit-gateway.sock`, `VIA_OE_ROUTER=0`). Paper units stay on the
router. (Wave 1a — ULL latency: kill LIVE oe-router hop.)

## Role

Quote α stays in strategy processes. The router owns OE choke points between
**paper** strategies and `deribit-gateway-cpp`:

```text
deribit-gateway-cpp (existing sock)
        ▲
        │ Unix JSON-RPC (LIVE deribit-mm — direct)
        │
        │ Unix JSON-RPC (upstream)
┌───────┴────────┐
│ deribit-oe-router │  strategy_id · kill / rate / max-net · cancel-on-stop
│ + OE intent SHM  │  (wake / observability; RPC remains authoritative)
└───────▲────────┘
        │ Unix JSON-RPC (listen)
   paper-* only (VIA_OE_ROUTER=1)
```

Tape / SHM MD notify are unchanged — strategies still attach gateway SHM for MD.
LIVE risk stays in `deribit_mm` + gateway matching token bucket (`rate_limiter.cpp`).

## Semantics (Kraken `SmartOrderRouter` — not a port)

| Idea | Deribit OE router |
|------|-------------------|
| Tag intents by strategy | `strategy_id` + `label=oe:<id>` on mutates |
| Risk reject before venue | kill / rate / max-net fuses |
| Dry-run | Paper sessions (`LIVE_ORDERS=0` or `dry_run=1`) never hit upstream OE |
| Cancel on stop | Dry: log only. Live: cancel **tracked order ids** only (no book-wide `cancel_all`) |
| OE SHM intent ring | Strategy publishes JSON intents; router drains on health (wake/obs) |

## Env

| Variable | Default | Notes |
|---------|---------|--------|
| `DERIBIT_OE_ROUTER_URL` | `unix:///tmp/deribit-oe-router.sock` | Listen |
| `DERIBIT_OE_UPSTREAM_URL` | `unix:///tmp/deribit-gateway.sock` | gateway-cpp |
| `DERIBIT_OE_KILL` | `0` | Reject buy/sell/edit |
| `DERIBIT_OE_RATE_LIMIT_N` | `40` | Per strategy / window |
| `DERIBIT_OE_RATE_WINDOW_S` | `1` | |
| `DERIBIT_OE_MAX_NET_DELTA_BTC` | `0` (off) | BTC units via `amount_btc` or `amount(USD)/price` |
| `DERIBIT_OE_FORCE_DRY_RUN` | `0` | Router-wide dry |
| `DERIBIT_OE_CANCEL_ON_STOP` | `1` | Live tracked cancels |
| `DERIBIT_OE_SHM` | `1` | Create/attach OE intent ring |
| `DERIBIT_OE_SHM_INTENT_NAME` | `deribit_oe_intent` | POSIX shm name |
| `DERIBIT_MM_VIA_OE_ROUTER` | `0` | Strategy: forward paper OE to router |
| `DERIBIT_MM_STRATEGY_ID` | `deribit-mm` | Tag |

## OE SHM intent ring

- Module: `deribit_mm.oe_router.intent_ring`
- Router creates `/deribit_oe_intent` on start (`DERIBIT_OE_SHM=1`).
- Strategy `GatewayClient` publishes on mutate when `VIA_OE_ROUTER=1` (best-effort).
- Unix RPC is still the only path that can place/cancel; SHM is wake + observability.
- Health includes `intent_ring` snapshot + drained count.

## Run

```bash
export PYTHONPATH=/home/dev/dev/lab/quant/python/strategies
python -m deribit_mm.oe_router
```

systemd:

```bash
cp deploy/deribit-oe-router.service ~/.config/systemd/user/
cp deploy/deribit-mm-paper-*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now deribit-oe-router
systemctl --user restart deribit-mm-paper-cartea deribit-mm-paper-basis \
  deribit-mm-paper-toxicity deribit-mm-paper-discrete-hedge
# LIVE stays on gateway sock (default unit env):
systemctl --user status deribit-mm   # DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
```

## Paper cutover (all paper units)

| Unit | `STRATEGY_ID` | Drop-in |
|-------|---------------|---------|
| `deribit-mm-paper-discrete-hedge` | `paper-discrete-hedge` | `paper-discrete-via-oe-router.conf` |
| `deribit-mm-paper-cartea` | `paper-cartea` | `paper-cartea-via-oe-router.conf` |
| `deribit-mm-paper-basis` | `paper-basis` | `paper-basis-via-oe-router.conf` |
| `deribit-mm-paper-toxicity` | `paper-toxicity` | `paper-toxicity-via-oe-router.conf` |

Pattern: router sock + `VIA_OE_ROUTER=1` + unique `STRATEGY_ID` + `Wants=`/`After=` router (**no** `PartOf` — avoids stop cascades). Gateway health wait forces `DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock` so pre-start does not hit the router.

## LIVE topology (Wave 1a — direct gateway)

LIVE `deribit-mm` uses the base unit env:

- `DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock`
- `DERIBIT_MM_VIA_OE_ROUTER` unset / `0`
- `LIVE_ORDERS=1` from `live-orders.conf` (unchanged)

Do **not** install `live-via-oe-router.conf` on the LIVE unit unless intentionally
rolling back to the router hop.

Verify after restart:

```text
journalctl --user -u deribit-mm | grep 'deribit-mm starting'
# expect: gateway=unix:///tmp/deribit-gateway.sock … live_orders=True
# then: requote … live=True  and buy/sell/edit → order_id=… state=open
```

Paper must keep dry via router:

```text
# expect DERIBIT_GATEWAY_URL=unix:///tmp/deribit-oe-router.sock and dry_run / live=False
systemctl --user show deribit-mm-paper-cartea -p Environment
```

## Rollback (reinstall LIVE via oe-router)

Template kept at `deploy/live-via-oe-router.conf` (not installed by default).

```bash
# Point LIVE back at oe-router (adds JSON hop; STRATEGY_ID=live-as):
mkdir -p ~/.config/systemd/user/deribit-mm.service.d
cp /home/dev/dev/lab/deribit/deploy/live-via-oe-router.conf \
   ~/.config/systemd/user/deribit-mm.service.d/
systemctl --user daemon-reload
systemctl --user start deribit-oe-router
/home/dev/dev/lab/deribit/deploy/wait_oe_router_healthy.sh
systemctl --user restart deribit-mm   # ExecStop cancel_all → brief book wipe
```

Undo rollback (restore Wave 1a — direct gateway again):

```bash
rm ~/.config/systemd/user/deribit-mm.service.d/live-via-oe-router.conf
systemctl --user daemon-reload && systemctl --user restart deribit-mm
```

Isolation notes (paper vs LIVE):

1. Paper units show router sock + dry mutates; LIVE shows gateway sock + live places.
2. `DERIBIT_OE_KILL=1` rejects buy/sell/edit for router clients only; LIVE on gateway sock is unaffected.
3. Router cancel-on-stop cancels **tracked order ids** for that `strategy_id` only (never book-wide `cancel_all`).
4. LIVE unit keeps `PartOf=deribit-gateway-cpp`; paper router units use `Wants` only.

## Max-net (BTC units)

`DERIBIT_OE_MAX_NET_DELTA_BTC` tracks signed BTC. Sources (in order):

1. `amount_btc` on the RPC (injected by client when `amount`+`price` present)
2. else `amount / price` (Deribit BTC futures USD amount → BTC)
3. if neither available and size > 0 → reject `oe_max_net_no_btc` (never treat raw USD as BTC)

Default remains `0` (off). Strategy-owned `DERIBIT_MM_MAX_NET_DELTA_BTC` is still the primary fuse.

## Still out of scope

- Multi-LIVE strategies sharing the router (template ready; not flipped)
- C++ router / pair-lock (Kraken-only concern)
- Kraken (untouched by this router)
