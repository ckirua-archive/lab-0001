# binance-md-cpp

Binance **UM** `!forceOrder@arr` market-data feed (C++26 / libull).

```
WSS (fstream.binance.com) → parse forceOrder → SHM SPSC ring
                                         ↘ JSONL append (research soak)
```

MD-only: **no order entry**, no Unix RPC gateway, no LIVE trading flags.
Unit is **default-off** (install optional; do not enable unless soaking).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binaries: `build/binance-md-cpp`, `build/binance-md-dump`, `build/libbinance_md_shm.so`.

## Quick connect smoke (≤30s)

```bash
cd /home/dev/dev/lab/quant/cpp/venues/binance/md
BINANCE_MD_JSONL=off timeout 25 ./build/binance-md-cpp
# expect: connecting → subscribed !forceOrder@arr; 0 events OK on a quiet tape
```

Do **not** leave `binance-md-cpp.service` enabled after smoke.

## Env knobs

| Env | Default | Meaning |
|-----|---------|---------|
| `BINANCE_MD_IO_URING` | 1 | TLS via io_uring |
| `BINANCE_MD_SHM` | 1 | publish to SHM ring |
| `BINANCE_MD_SHM_NOTIFY` | 1 | optional notify ring |
| `BINANCE_MD_MD_RING_NAME` | `binance_force_order` | SHM ring name |
| `BINANCE_MD_SYMBOLS` | `BTCUSDT,ETHUSDT` | allowlist (`*` / `ALL` = all) |
| `BINANCE_MD_JSONL` | research/out path | append path; `off` disables |
| `BINANCE_MD_JSONL_PATH` | (alias) | same as `BINANCE_MD_JSONL` |
| `BINANCE_MD_LOG_EVERY` | 50 | journal every N publishes |
| `BINANCE_MD_SOURCE` | `um` | `cm` → dstream host |

Default JSONL path:

`…/kraken_mm/research/out/binance_md_force_orders.jsonl`

## SHM contract

Ring name (default): `binance_force_order` (`BINANCE_MD_MD_RING_NAME`).

Schema id **10**, packed event **96 bytes**:

| offset | type | field |
|-------:|------|-------|
| 0 | u64 | seq |
| 8 | u64 | ts_ns (exchange) |
| 16 | u64 | recv_ns (local) |
| 24 | f64 | qty |
| 32 | f64 | price |
| 40 | f64 | notional |
| 48 | char[24] | symbol |
| 72 | u8 | side (0=buy,1=sell) |
| 73 | u8 | source (0=um,1=cm) |

Notify ring (optional): `binance_md_notify`, kind `Liquidation`.

Python: `kraken_mm.binance_force_order_shm` (`drain` → forceOrder-shaped dicts).

## JSONL contract

One line per filtered event (compatible with `collect_um_force_orders` /
`load_force_order_jsonl`):

```json
{"ts":"…Z","ts_epoch":…,"recv_ts":…,"src":"um_forceOrder","event":{"e":"forceOrder","E":…,"o":{"s":"BTCUSDT","S":"SELL","ap":"…","z":"…","T":…}}}
```

## systemd (optional soak; default-off)

```bash
install -D deploy/binance-md-cpp.service ~/.config/systemd/user/binance-md-cpp.service
install -D deploy/wave3-cpu-affinity.conf \
  ~/.config/systemd/user/binance-md-cpp.service.d/wave3-cpu-affinity.conf
systemctl --user daemon-reload
# soak only when intended:
systemctl --user start binance-md-cpp.service
journalctl --user -u binance-md-cpp -f
# leave disabled when done:
systemctl --user stop binance-md-cpp.service
systemctl --user disable binance-md-cpp.service
```

## Verify events / latency

```bash
# while feed is running
./build/binance-md-dump --timeout-ms 120000 --max 5

# or Python
python -c "from kraken_mm.binance_force_order_shm import drain; print(drain(timeout_ms=30000))"
```

Latency: compare `recv_ns - ts_ns` on each event (exchange→local). Journal logs every `BINANCE_MD_LOG_EVERY` publishes.

## Consumer (liq_reversal shadow)

`kraken_mm.shadow_liq_reversal`:

- Prefers SHM when `BINANCE_MD_SHM=1` (and the `.so` is present); falls back to public WSS.
- Optional JSONL tail: `BINANCE_MD_JSONL_TAIL=1` (path from `BINANCE_MD_JSONL`; deduped by `event_id`).

This binary is **MD-only** (no OE). Runner LIVE overlay / paper-apply knobs are separate and were not changed by the JSONL wiring work.
