# Environment variables — OKX gateway

OKX C++26 gateway reads configuration from the process environment. Soft-loads
`~/.env` without overwriting existing vars (systemd `EnvironmentFile` wins).
Do not commit secrets.

## Safety switches

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `OKX_LIVE_ORDERS` | No | `0` | When `0`, `place`/`amend`/`cancel` return dry-run payloads and **do not** post to private WS. Set `1` only for intentional live orders. **Never flip casually.** |

## Credentials

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `OKX_API_KEY` | For private WS login / signed REST | _(empty)_ | API key. **Never logged.** |
| `OKX_API_SECRET` | Same | _(empty)_ | HMAC secret. **Never logged.** |
| `OKX_API_PASSPHRASE` | Same | _(empty)_ | Passphrase. **Never logged.** |

```bash
export OKX_API_KEY="…"
export OKX_API_SECRET="…"
export OKX_API_PASSPHRASE="…"
export OKX_LIVE_ORDERS=0
```

## Gateway / I/O

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `OKX_GATEWAY_URL` | No | `unix:///tmp/okx-gateway.sock` | Unix JSON-RPC bind URL |
| `OKX_GATEWAY_IO_URING` | No | `1` | `1` → io_uring POLL_ADD waits for TLS; `0` → poll |
| `OKX_GATEWAY_HTTP_BACKEND` | No | `iouring` | `iouring` or `curl` for HTTPS REST |
| `OKX_REST_URL` | No | `https://www.okx.com` | REST base |
| `OKX_WS_PRIVATE_CONNECT` | No | `1` | `0` → skip private WSS socket (dry OE only) |

## Market data (public)

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `OKX_WS_URL` / `OKX_WS_PUBLIC_URL` | No | `wss://ws.okx.com:8443/ws/v5/public` | Public MD WSS |
| `OKX_WS_PRIVATE_URL` | No | `wss://ws.okx.com:8443/ws/v5/private` | Private OE WSS |
| `OKX_INST_IDS` | No | `BTC-USDT-SWAP` | CSV instruments for MD |
| `OKX_MD_BBO_CHANNEL` | No | `bbo-tbt` | Top-of-book channel |
| `OKX_MD_BOOK_CHANNEL` | No | _(empty)_ | Optional depth channel |

## SHM wakes

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `OKX_GATEWAY_SHM` | No | `1` | MD SPSC ring (`okx_gateway_md`) |
| `OKX_GATEWAY_SHM_NOTIFY` | No | follows SHM | Notify SPSC ring (`okx_gateway_notify`) |
| `OKX_GATEWAY_SHM_LIB` | No | auto | Path to `libokx_gateway_shm.so` for Python binder |

## ClickHouse

Optional later sink via `~/.env` — **not** used by this gateway phase. Do not wire ClickHouse MCP here.
