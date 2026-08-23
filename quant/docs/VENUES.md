# Venues

Canonical trees live under `lab/quant`. `lab/deribit/gateway-cpp` is a stub.
Leftover hip3/okx stubs are under `lab/archive/venues/`.

| Venue | MD | OE | Strategy (today) | Path |
|-------|----|----|------------------|------|
| **Deribit** | yes | yes | **Deribit MM — primary live** | [`cpp/venues/deribit/gateway`](../cpp/venues/deribit/gateway) + [`python/strategies/deribit_mm`](../python/strategies/deribit_mm) |
| **HIP-3 / Hyperliquid** | yes | yes (gateway) | not enabled | [`cpp/venues/hip3/gateway`](../cpp/venues/hip3/gateway) |
| **Hyperliquid native HYPE** | yes (`hype-gateway-cpp`) | dry OE only | paper `hype_mm` (`LIVE=0`) | same binary + [`python/strategies/hype_mm`](../python/strategies/hype_mm) |
| **OKX** | yes | yes (gateway) | not enabled | [`cpp/venues/okx/gateway`](../cpp/venues/okx/gateway) |
| **Binance** | yes (`forceOrder`) | no | `kraken_mm` liq_reversal (live XBT via SHM) | [`cpp/venues/binance/md`](../cpp/venues/binance/md) |
| **Kraken** | yes (gateway) | yes (gateway; MM dry default) | `kraken_mm` sim + gateway dry | [`cpp/venues/kraken/gateway`](../cpp/venues/kraken/gateway) + [`python/strategies/kraken_mm`](../python/strategies/kraken_mm) |
| **HIP-3 × Kraken TradFi** | public REST + Tardis samples | no | research/sim only (`hip3_kraken_arb`) | [`python/strategies/hip3_kraken_arb`](../python/strategies/hip3_kraken_arb) |

## Deribit (MD + OE)

- Gateway: `quant/cpp/venues/deribit/gateway`
- Strategy: `quant/python/strategies/deribit_mm`
- Socket: `unix:///tmp/deribit-gateway.sock`
- Units (user systemd): `deribit-gateway-cpp`, `deribit-mm` — see [POLICY](../deploy/POLICY.md).

## HIP-3

- Gateway: `quant/cpp/venues/hip3/gateway`
- Strategy sketch remains at `lab/archive/venues/hip3/hip3_mm` — **not** in deploy allowlist.
- Cross-venue research/sim vs Kraken TradFi: `python/strategies/hip3_kraken_arb` (**LIVE off**).
- Socket (lab unit): `unix:///tmp/hip3-gateway.sock`.


## Native HYPE (main books)

- Same binary as HIP-3 gateway: `quant/cpp/venues/hip3/gateway` with `HL_DEX=native` `HL_COINS=HYPE`
- Unit: `hype-gateway-cpp.service` (CPUAffinity 12-13); **not** `hip3-gateway-cpp` (xyz stays disabled)
- Socket: `unix:///tmp/hype-gateway.sock`
- SHM: `hype_gateway_md` / `hype_gateway_notify`
- Paper MM: `hype-mm-paper.service` → `python -m hype_mm` (`HL_LIVE_ORDERS=0`)
- Docs: [`python/strategies/hype_mm/README.md`](../python/strategies/hype_mm/README.md)
- Do **not** conflate with Kraken `PF_HYPEUSD` or HIP-3 `xyz:*`

## OKX

- Gateway: `quant/cpp/venues/okx/gateway`
- Strategy sketch remains at `lab/archive/venues/okx/okx_mm` — **not** in deploy allowlist.
- Socket (lab unit): `unix:///tmp/okx-gateway.sock`.

## Binance (MD-only)

- Feed: `quant/cpp/venues/binance/md` (`binance-md-cpp`)
- Stream: `wss://fstream.binance.com/ws/!forceOrder@arr`
- SHM ring: `binance_force_order` (schema 10; `{ts,symbol,side,qty,price,notional}`)
- JSONL: `BINANCE_MD_JSONL` → default `kraken_mm/research/out/binance_md_force_orders.jsonl` (`off` disables)
- Symbols: `BINANCE_MD_SYMBOLS` default `BTCUSDT,ETHUSDT`
- Unit: `binance-md-cpp.service` (user systemd; **install optional / default-off**; CPUAffinity 14-15)
- Consumers: `kraken-mm` live XBT (`KRAKEN_MM_LIQ_REVERSAL=1`, exclusive SHM SPSC);
  shadow falls back to public WSS (`BINANCE_MD_SHM=0`) so it does not steal the ring;
  optional shadow `BINANCE_MD_JSONL_TAIL=1` tails C++ JSONL
## Kraken

- Gateway: `quant/cpp/venues/kraken/gateway` (`kraken-gateway-cpp`)
- Strategy: `quant/python/strategies/kraken_mm`
- Socket: `unix://$XDG_RUNTIME_DIR/kraken-gateway.sock`
- Units: `kraken-gateway-cpp`, `kraken-mm` (`KRAKEN_MM_LIVE_ORDERS=0` in base unit),
  optional `kraken-mm-sim` (public paper, no gateway).
- Do **not** unmask `stink-quoter-*`. Tiny live is an operator drop-in only
  (`kraken_mm/deploy/live-orders.drop-in.conf`). See [POLICY](../deploy/POLICY.md).

```bash
systemctl --user enable --now kraken-gateway-cpp.service
systemctl --user enable --now kraken-mm.service
journalctl --user -u kraken-gateway-cpp -u kraken-mm -f
```
