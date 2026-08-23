# cpp/venues/hip3

**Code lives here:** [`gateway/`](gateway/)

- Links shared [`../../core`](../../core) (`libull`) + HL wire (`hl_ws` / `hl_http` / `hl_sign`)
- Unit reference: `gateway/deploy/hip3-gateway-cpp.service` (**not** enabled)
- Socket: `unix:///tmp/hip3-gateway.sock`
- Build: `gateway/build/hip3-gateway-cpp` + `libhip3_gateway_shm.so`
- Python binder sketch: `lab/archive/venues/hip3/hip3_mm/shm_binder.py` → `quant/python/core/ull_shm.py`
- Legacy stub: [`lab/archive/venues/hip3/gateway-cpp`](../../../../archive/venues/hip3/gateway-cpp)

## Native HYPE (production path)

Use **`hype-gateway-cpp.service`** (`HL_DEX=native`, `HL_COINS=HYPE`, rings `hype_gateway_*`).
Keep **`hip3-gateway-cpp.service` disabled** (xyz lab reference only).
Paper MM: `python/strategies/hype_mm` / `hype-mm-paper.service`.
See `gateway/deploy/README_HYPE.md`.

WSS uses shared `ull::MercatWsSession` (mercat epoll). HTTP `/info` stays on
ull. Do not restart the live `hype-gateway-cpp` unit to pick up a new binary.
