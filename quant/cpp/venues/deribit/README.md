# cpp/venues/deribit

**Code lives here:** [`gateway/`](gateway/)

- Links shared [`../../core`](../../core) (`libull`) + venue wire (`deribit_ws`, handlers, cache)
- Unit: `deribit-gateway-cpp.service` (see [`deploy/POLICY.md`](../../../deploy/POLICY.md))
- Socket: `unix:///tmp/deribit-gateway.sock`
- Build: `gateway/build/deribit-gateway-cpp` + `libderibit_gateway_shm.so`
- Python binder: `deribit_mm.shm_binder` → [`python/core/ull_shm.py`](../../../python/core/ull_shm.py)
- Legacy stub: [`archive/venues/deribit/gateway-cpp`](../../../../../archive/venues/deribit/gateway-cpp)
