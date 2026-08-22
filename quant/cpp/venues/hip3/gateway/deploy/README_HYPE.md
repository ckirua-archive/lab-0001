# Native HYPE unit (not HIP-3 xyz)

- Unit: `hype-gateway-cpp.service` — `HL_DEX=native`, `HL_COINS=HYPE`
- Socket: `unix:///tmp/hype-gateway.sock`
- Rings: `hype_gateway_md`, `hype_gateway_notify`
- Affinity: CPU 12–13
- `hip3-gateway-cpp.service` stays **disabled** (xyz lab reference only)
- `HL_LIVE_ORDERS=0` always for this task

See `python/strategies/hype_mm/README.md`.
