# Environment variables — hip3 gateway

HIP-3 / Hyperliquid C++26 gateway reads configuration from the process
environment. Soft-loads `~/.env` without overwriting existing vars (systemd
`EnvironmentFile` wins). Do not commit secrets.

## Safety switches

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `HL_LIVE_ORDERS` | No | `0` | When `0`, `place`/`cancel` return signed dry-run payloads and **do not** POST `/exchange`. Set `1` only for intentional live orders. **Never flip casually.** |
| `HL_MAINNET` | No | `1` | L1 EIP-712 source `a` (mainnet) vs `b` (testnet). |

## Credentials

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `HL_AGENT_KEY` | For signed place/cancel | _(empty)_ | Hex secp256k1 private key (`0x` optional). **Never logged.** |

```bash
export HL_AGENT_KEY="…"   # never commit
export HL_LIVE_ORDERS=0
```

## Gateway / I/O

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `HL_GATEWAY_URL` | No | `unix:///tmp/hip3-gateway.sock` | Unix JSON-RPC bind URL |
| `HL_GATEWAY_IO_URING` | No | `1` | `1` → io_uring POLL_ADD waits for TLS; `0` → poll |
| `HL_GATEWAY_HTTP_BACKEND` | No | `iouring` | `iouring` or `curl` for HTTPS `/info` + `/exchange` |
| `HL_INFO_URL` | No | `https://api.hyperliquid.xyz/info` | REST info |
| `HL_EXCHANGE_URL` | No | `https://api.hyperliquid.xyz/exchange` | REST exchange (LIVE only) |

## Market data (HIP-3)

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `HL_WS_URL` | No | `wss://api.hyperliquid.xyz/ws` | Public MD WSS |
| `HL_DEX` | No | `xyz` | HIP-3 dex id for `meta` / coin prefix |
| `HL_COINS` | No | _(fetch via `/info`)_ | CSV override e.g. `xyz:XYZ100` |
| `HL_L2_FAST` | No | `1` | Subscribe `l2Book` with `nSigFigs` fast path |

## SHM wakes

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `HL_GATEWAY_SHM` | No | `1` | MD SPSC ring (`hip3_gateway_md`) |
| `HL_GATEWAY_SHM_NOTIFY` | No | follows SHM | Notify SPSC ring (`hip3_gateway_notify`) |
| `HL_GATEWAY_SHM_LIB` | No | auto | Path to `libhip3_gateway_shm.so` for Python binder |
| `HL_GATEWAY_SHM_NOTIFY_NAME` / `HL_GATEWAY_MD_RING_NAME` | No | defaults above | Override ring names |

## ClickHouse

Optional later sink via `~/.env` — **not** used by this gateway phase. Do not wire ClickHouse MCP here.
