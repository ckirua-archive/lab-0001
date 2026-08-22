# Agent M owns SHM

Do **not** replace with stubs:
- `include/okx_gateway/{spsc_ring,notify_ring,md_shm_ring}.hpp`
- `src/{spsc_ring,notify_ring,md_shm_ring,python_binder}.cpp`
- `cmake/OkxShm.cmake`
- `okx_mm/shm_binder.py`
- `tests/test_shm_rings.cpp`

Magic `OKXG` (0x47584B4F). Rings `okx_gateway_notify` / `okx_gateway_md`.
`OKX_GATEWAY_SHM=1` default. Lib `libokx_gateway_shm.so`.
Include: `include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/OkxShm.cmake)`
