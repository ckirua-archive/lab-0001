# cpp/venues/okx

**Code lives here:** [`gateway/`](gateway/)

- Links shared [`../../core`](../../core) (`libull`) + OKX wire (`okx_ws*` / `okx_rest` / `okx_auth`)
- Unit reference: `gateway/deploy/okx-gateway-cpp.service` (**not** enabled)
- Socket: `unix:///tmp/okx-gateway.sock`
- Build: `gateway/build/okx-gateway-cpp` + `libokx_gateway_shm.so`
- Python binder sketch: `lab/archive/venues/okx/okx_mm/shm_binder.py` → `quant/python/core/ull_shm.py`
- Legacy stub: [`lab/archive/venues/okx/gateway-cpp`](../../../../archive/venues/okx/gateway-cpp)
