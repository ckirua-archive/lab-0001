# deribit-gateway-cpp (Phase 1)

C++ Deribit API v2 WebSocket gateway with a Unix JSON-RPC front-end compatible with
the Python `deribit_mm` strategy runner. Built for lower latency than the Python WS
owner; **does not** fork the Kraken `stink-quoter/gateway-cpp` venue wire.

## Build

```bash
cd /home/dev/dev/lab/quant/cpp/venues/deribit/gateway
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
# WSS is ull::MercatWsSession (add_subdirectory ../../../../mercat).
# HTTP/RPC stays on ull. -DMERCAT_ROOT=/path/to/mercat to override.
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binary: `gateway-cpp/build/deribit-gateway-cpp`

Dependencies: C++20, OpenSSL, nlohmann_json, liburing, pthread, librt (POSIX shm for optional notify).

Venue WSS uses **mercat `WsClient`** (epoll + `TCP_NODELAY`) on the existing
dedicated WS thread. HTTP / Unix RPC stay on libull (io_uring keep-alive).
`DERIBIT_GATEWAY_IO_URING` still applies to ull TLS/HTTP, not to mercat WSS.

Packed SPSC rings (stink `spsc_ring` pattern, Deribit names): notify
(`deribit_gateway_notify`) and MD BBO (`deribit_gateway_md`). Python:
`deribit_mm.shm_binder.poll_notifications` / `poll_md` via
`libderibit_gateway_shm.so`.

## Environment

| Variable | C++ default | Notes |
|----------|-------------|--------|
| `DERIBIT_USE_PROD` | **`1`** | Unlike Python (`0`). Prod keys → `wss://www.deribit.com/ws/api/v2`. Set `0` for testnet. |
| `DERIBIT_MM_LIVE_ORDERS` | `0` | Dry-run buy/sell/edit/cancel/cancel_all unless `1`. |
| `DERIBIT_GATEWAY_URL` | `unix:///tmp/deribit-gateway.sock` | Same socket the Python runner uses. |
| `DERIBIT_API_KEY` / `DERIBIT_API_SECRET` | — | Preferred; aliases `CLIENT_ID/SECRET`, `KEY/SECRET`. |
| `DERIBIT_GATEWAY_IO_URING` | **`1`** | io_uring POLL_ADD for TLS waits; `0` → poll fallback. |
| `DERIBIT_GATEWAY_SHM` | **`1`** | MD SPSC ring (`deribit_gateway_md`). |
| `DERIBIT_GATEWAY_SHM_NOTIFY` | **`1`** | Packed notify SPSC ring (book/ticker/order/fill/trade/liquidation). |
| `DERIBIT_GATEWAY_BOOK_INTERVAL` | `100ms` | Public `book.{instrument}.{interval}` (not rate-limited). Use `raw` for densest BBO (Wave 2). |
| `DERIBIT_GATEWAY_TICKER_INTERVAL` | `100ms` | Public `ticker.{instrument}.{interval}`. Keep `100ms` when book is `raw`. |
| `DERIBIT_GATEWAY_TRADES_INTERVAL` | auto | Public `trades.{instrument}.{interval}`. Empty → `raw` when authed else `100ms`. |
| `DERIBIT_GATEWAY_SUBSCRIBE_TRADES` | **`1`** | Subscribe per-instrument trades (liquidations tagged on trade prints). |
| `DERIBIT_GATEWAY_METRICS` | `0` | TSC histograms on OE (`oe.buy|sell|edit|cancel|cancel_all`); exposed on `health` / `metrics`. |
| `DERIBIT_GATEWAY_HOT_REQUOTE` | `0` | In-gateway hot-requote thread (MD wake → BBO → edit/place from Python control SHM). |
| `DERIBIT_GATEWAY_HOT_REQUOTE_LIVE` | `0` | Allow C++ to send real OE (also requires `DERIBIT_MM_LIVE_ORDERS=1`). Default dry. |
| `DERIBIT_MM_HOT_CTRL_SHM` | `deribit_mm_hot_ctrl` | Control SHM name (Python writer / C++ reader). |
| `DERIBIT_GATEWAY_MATCHING_RPS` | `4` | Token-bucket sustained rate for matching-engine private RPCs (buy/sell/edit/cancel*). |
| `DERIBIT_GATEWAY_MATCHING_BURST` | `10` | Matching-engine burst (conservative vs Tier-4 5/20). |
| `DERIBIT_GATEWAY_PRIVATE_RPS` | `8` | Non-matching private RPCs (positions/account/open_orders). |
| `DERIBIT_GATEWAY_PRIVATE_BURST` | `20` | Non-matching private burst. |

Credentials are soft-loaded from `~/.env` (no overwrite of existing env). systemd unit uses
`EnvironmentFile=-/home/dev/.env`.

### Live-order flip (dangerous on prod)

```bash
# DO NOT enable casually — keys are production.
export DERIBIT_MM_LIVE_ORDERS=1
```

The systemd unit **never** sets live orders. Keep `DERIBIT_MM_LIVE_ORDERS=0` unless you
intentionally want real `private/buy|sell|edit|cancel` on the venue.

## Run

```bash
# Read-only / paper (recommended)
export DERIBIT_USE_PROD=1
export DERIBIT_MM_LIVE_ORDERS=0
export DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
./build/deribit-gateway-cpp
```

systemd:

```bash
systemctl --user link /home/dev/dev/lab/quant/python/strategies/deribit_mm/deploy/deribit-gateway-cpp.service
systemctl --user daemon-reload
systemctl --user start deribit-gateway-cpp.service
```

Point the Python MM at the same socket (C++ preferred when this unit is up):

```bash
export DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
export DERIBIT_USE_PROD=1   # match gateway venue
export DERIBIT_MM_LIVE_ORDERS=0
python -m deribit_mm.runner
```

RPC methods (same names as Python gateway): `health`, `metrics`, `instruments`, `bbo`, `book`,
`positions`, `open_orders`, `buy`, `sell`, `edit`, `cancel`, `cancel_all`.

`health` embeds a `metrics` object (TSC op histograms when `DERIBIT_GATEWAY_METRICS=1`).
`metrics` returns the same snapshot alone.

## Safety

- Cancel-on-disconnect enabled after successful auth (`scope=connection`).
- On process stop: `cancel_all` only when `DERIBIT_MM_LIVE_ORDERS=1`.
- Never commit secrets; do not enable live orders in the unit file.

## Rate limiting (gateway-side)

Private/trading WS JSON-RPC is gated by a venue-local token bucket (same idea as Kraken’s
`TokenBucket` / `VenueRateLimiter`). Public MD subscribe/stream is **not** throttled.

| Bucket | Methods | Defaults |
|--------|---------|----------|
| `matching` | `private/buy|sell|edit*|cancel*|close_position` | 4 rps / burst 10 |
| `private` | other `private/*` (except subscribe / COD) | 8 rps / burst 20 |

`health` returns `rate_limit` snapshots and the `channels` list currently subscribed.

## Market data channels

Per discovered BTC future (MM instrument set):

- `book.{instrument}.{DERIBIT_GATEWAY_BOOK_INTERVAL}`
- `ticker.{instrument}.{DERIBIT_GATEWAY_TICKER_INTERVAL}`
- `trades.{instrument}.{DERIBIT_GATEWAY_TRADES_INTERVAL}` (liquidations via trade `liquidation` field)

Plus private user channels when authenticated: `user.orders|trades|changes.future.BTC.raw`.

RPC: `trades` / `liquidations` return recent cache; BBO SHM path unchanged for `deribit_mm`.

## Wave 3 — C++ hot requote (MVP)

In-process thread: book/ticker wake → `MarketCache` BBO → apply params from
`deribit_mm_hot_ctrl` SHM (half-spread bps, clips, layers, post-only) → edit/place.

- **Dry (default):** `DERIBIT_GATEWAY_HOT_REQUOTE=1` + `HOT_REQUOTE_LIVE=0` — shadow log +
  TSC `hot.wake_to_decision` / `hot.wake_to_ack` (decision-complete in dry).
- **Python:** set `DERIBIT_MM_HOT_CTRL_PUBLISH=1` so `deribit_mm` publishes control params
  after each quote cycle; Python retains LIVE OE until dry compare is proven.
- **CPU pin:** `deploy/wave3-cpu-affinity.conf` → cores 16–17; Kraken gateway → 18–19.

Not in scope: full AS port, AF_XDP, Kraken C++ strategy.
