# Kraken MM

Multi-name market-making for Kraken EEA linear products (`PF_*` perps + `FF_*`
dated BTC/ETH), shaped like Deribit MM: portfolio select, soft/hard net-delta
bands, hedge-only soft mode, flatten on hard fuse.

**OE default:** `KRAKEN_MM_LIVE_ORDERS=0` (dry). Real submits require an explicit
operator drop-in after gateway dry verification.

## Paths

| Mode | Command | Orders |
|------|---------|--------|
| Offline sim | `python3 -m kraken_mm --sim` | paper only |
| Public paper | `python3 -m kraken_mm --sim --public [--loop]` | paper only |
| Gateway dry | `python3 -m kraken_mm --live` | intents logged, no OE |
| Gateway live | `KRAKEN_MM_LIVE_ORDERS=1 python3 -m kraken_mm --live` | real OE (operator only) |

Gateway socket: `$KRAKEN_GATEWAY_URL` or `unix://$XDG_RUNTIME_DIR/kraken-gateway.sock`
(binary: `kraken-gateway-cpp` under `quant/cpp/venues/kraken/gateway`).

## Symbols (Spain set)

Default catalog: `PF_XBTUSD`, `PF_ETHUSD`, dated `FF_*`. Override:
`KRAKEN_MM_INSTRUMENTS=PF_XBTUSD,FF_XBTUSD_260925,...`

## How to run

From the strategies package root:

```bash
cd /home/dev/dev/lab/quant/python/strategies

# Offline synthetic books
python3 -m kraken_mm --sim -v --json

# Public REST BBO + paper fills
python3 -m kraken_mm --sim --public --loop -v

# Dry MM against a running gateway (LIVE_ORDERS=0)
export KRAKEN_GATEWAY_URL="unix://${XDG_RUNTIME_DIR}/kraken-gateway.sock"
export KRAKEN_MM_LIVE_ORDERS=0
export KRAKEN_MM_RUN_SECONDS=30   # optional finite soak
python3 -m kraken_mm --live -v
```

Dry gateway mode waits for `health`, arms deadman (best-effort), consumes
gateway SHM MD + notify (with REST tickers as fallback), runs
`strategy/engine.py`, and logs quote / flatten intents. It does **not** call
`futures.send_order` / `futures.edit_order` / `cancel_*` while
`KRAKEN_MM_LIVE_ORDERS=0`. Amend model is **edit** (RELATIVE remaining size)
when a resting order exists; send only if none; cancel on pull / flatten /
dead sides. OE pacing stays on the C++ gateway token bucket
(``futures_private``).

### User systemd

| Unit | Role |
|------|------|
| `kraken-gateway-cpp.service` | Futures gateway (socket + private WS) |
| `kraken-mm.service` | Gateway MM, `LIVE_ORDERS=0` |
| `kraken-mm-sim.service` | Public paper only (no gateway) |

Sources: `kraken_mm/deploy/` and `quant/cpp/venues/kraken/gateway/deploy/`.

```bash
# Install (from each deploy dir or copy into ~/.config/systemd/user/)
install -m 644 \
  /home/dev/dev/lab/quant/cpp/venues/kraken/gateway/deploy/kraken-gateway-cpp.service \
  /home/dev/dev/lab/quant/python/strategies/kraken_mm/deploy/kraken-mm.service \
  ~/.config/systemd/user/

systemctl --user daemon-reload
systemctl --user enable --now kraken-gateway-cpp.service
systemctl --user enable --now kraken-mm.service
journalctl --user -u kraken-gateway-cpp -u kraken-mm -f
```

`kraken-mm` `After=`/`PartOf=` the gateway, runs `wait_gateway_healthy.sh` then
`--live`, and `cancel_all_on_stop.sh` on stop. Tiny live: install
`deploy/live-orders.drop-in.conf` as
`~/.config/systemd/user/kraken-mm.service.d/live-orders.conf` only after dry is
green — see `quant/deploy/POLICY.md`. Do not unmask `stink-quoter-*`.

Sim (optional, independent):

```bash
systemctl --user enable --now kraken-mm-sim.service
journalctl --user -u kraken-mm-sim -f
```

Tests:

```bash
cd /home/dev/dev/lab/quant/python/strategies
python3 -m pytest kraken_mm/tests -q
```

Environment knobs (optional):

| Env | Default | Meaning |
|-----|---------|---------|
| `KRAKEN_MM_LIVE_ORDERS` | `0` | Real OE when `1` + `--live` |
| `KRAKEN_GATEWAY_URL` | `$XDG_RUNTIME_DIR/kraken-gateway.sock` | Gateway Unix socket |
| `KRAKEN_MM_POLL_S` | `2` | Idle backoff when SHM unhealthy (not primary mid) |
| `KRAKEN_MM_REQUOTE_MIN_MS` | `150` | Coalesce gate for requotes |
| `KRAKEN_MM_MAX_IDLE_S` | `2` | Heartbeat when no MD/notify wake |
| `KRAKEN_MD_VIA_GATEWAY` | `0` | Mid from gateway SHM MD ring when `1` |
| `KRAKEN_MD_FALLBACK_REST` | `1` | REST tickers only when SHM stale/missing |
| `KRAKEN_MM_DEADMAN_S` | `90` | Arm timeout |
| `KRAKEN_MM_ARM_DEADMAN` | `1` | Arm on start / disarm on stop |
| `KRAKEN_MM_RUN_SECONDS` | unset | Finite live/dry soak |
| `KRAKEN_MM_EQUITY_USD` | `500` (unit: `100`) | Portfolio equity spirit |
| `KRAKEN_MM_MAX_NET_DELTA_COIN` | `0.002` | Hard abs-net fuse |
| `KRAKEN_MM_AUTO_FLATTEN` | `1` | Reduce-only flatten on hard |
| `KRAKEN_MM_FLATTEN_MKT` | `0` | Emergency taker flatten (default off; maker/post-only) |
| `KRAKEN_MM_FLATTEN_CLIP_MULT` | `1` | Max flatten size per cooldown = clip × mult |
| `KRAKEN_MM_CANCEL_ALL_ACCOUNT` | `0` | Account-wide cancel_all (default: cancel-own symbols) |
| `KRAKEN_MM_MIN_LAYER_SEP_BPS` | `0` (LIVE: `12`) | Min L0↔L1 separation (bps) |
| `KRAKEN_MM_L0_INV_WIDEN_BPS` | `0` (LIVE: `8`) | Add-side L0 outside-touch widen vs soft |
| `KRAKEN_MM_EARLY_SOFT_FRAC` | `0` (LIVE: `0.5`) | Suppress add L0 from this fraction of soft |
| `KRAKEN_MM_MAX_SAME_SIDE_NON_RO` | `0` (LIVE: `2`) | Max non-RO layers per side |

See `research/KRAKEN_INVENTORY_SPACING.md`.

## Flatten safety (venue lot + reject breaker)

Kraken Futures has no separate minimum-quantity field: the minimum tradable
quantity *is* one lot, `10^-contractValueTradePrecision` (4 dp / `0.0001` BTC on
`PF_XBTUSD` and both dated `FF_XBTUSD_*`; 3 dp on ETH). Any other quantity comes
back `invalidSize`. `strategy/venue.py` owns that arithmetic:

- `plan_flatten_size` rounds the requested reduction **up** to a whole lot so a
  partial-lot gap still clears the fuse, then clamps to the lots we actually
  hold — it can neither round down to zero nor overshoot and flip the position.
- Residual exposure under one lot is **dust**: untradeable, so the flatten stops
  instead of retrying.
- `_send` re-snaps size (down) and price (to the passive side of the tick) as a
  last-resort guard for any future caller that forgets.

Venue answers feed back into control flow. After
`KRAKEN_MM_FLATTEN_MAX_REJECTS` (default 3) consecutive rejects of the *same*
flatten order — or on dust — the runner latches a **flatten block** for that
underlying and:

1. stops resending the failing order (no retry storm);
2. logs at `error` every `KRAKEN_MM_FLATTEN_BREAKER_LOG_S` (default 30s) and
   writes the condition into the `kraken_mm.heartbeats.last_error` column that
   the Grafana ops board reads, so the operator gets a signal;
3. **keeps quoting** — the hard band degrades to soft, and only `reduceOnly`
   correcting-side layers survive. Over-band risk is worked off passively
   instead of the book going dark, which is what turned the 2026-08-20 incident
   into a 16-minute deadlock.

The block clears automatically when a flatten is accepted or when net delta
falls back under the hard band; it is in-memory, so a restart also clears it.
The quote path has the same guard: `KRAKEN_MM_QUOTE_MAX_REJECTS` (default 3)
consecutive rejects on one `(symbol, side)` pause that side for
`KRAKEN_MM_QUOTE_REJECT_COOLDOWN_S` (default 60s) instead of re-sending every
cycle. Runner-side statuses (`blocked:*`, `cancelled*`) are not venue rejects
and never count toward either breaker.

| Env | Default | Meaning |
|-----|---------|---------|
| `KRAKEN_MM_FLATTEN_MAX_REJECTS` | `3` | Consecutive rejects before the flatten breaker latches |
| `KRAKEN_MM_FLATTEN_BREAKER_LOG_S` | `30` | Rate limit for the loud breaker log / heartbeat push |
| `KRAKEN_MM_QUOTE_MAX_REJECTS` | `3` | Consecutive quote rejects before a side pauses |
| `KRAKEN_MM_QUOTE_REJECT_COOLDOWN_S` | `60` | Quote-side pause length |

## Layout

```text
kraken_mm/
  config.py
  runner.py              # gateway live/dry loop
  gateway/
    rpc.py               # Unix JSON-RPC
    client.py            # futures.* + health wait
  strategy/              # portfolio, risk, engine, liq_reversal (pure)
  sim/                   # offline + public paper
  liq_feed.py            # live SHM forceOrder → liq_reversal overlay
  shadow_liq_reversal.py # Binance UM forceOrder collector (no OE; WSS when live owns SHM)
  research/KRAKEN_LIQ_REVERSAL.md
  deploy/
    kraken-mm.service
    kraken-mm-sim.service
    wait_gateway_healthy.sh
    cancel_all_on_stop.sh
    live-orders.drop-in.conf
  tests/
  __main__.py
```

Reference: `quant/python/strategies/deribit_mm`. Prior Kraken gateway:
`lab/stink-quoter/gateway-cpp` (relocated to `quant/cpp/venues/kraken/gateway`).
Do not unmask `stink-quoter-*` strategy units from here.
