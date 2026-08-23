# quant PHASE_HANDOFF — ull-core extraction

## Phases 1–2 (complete)

- `cpp/core` = **libull** (`ull::`, runtime `CoreConfig`, no venue `#ifdef`)
- Deribit / hip3 / okx gateways link libull; venue wire modules stay local
- Deribit is the only live strategy (`deribit-gateway-cpp`, `deribit-mm`)
- hip3 / okx = infra / MD only — do not enable strategy units or raise LIVE flags

## Phase 3 (complete, 2026-08-20)

- `python/core/ull_shm.py` shared SHM notify/MD ctypes helpers
- Thin wrappers: `deribit_mm` / `hip3_mm` / `okx_mm` `shm_binder.py`
- C ABI + env prefixes + ring names preserved
- Obsolete Agent-M `*Shm.cmake` / okx `shm/` standalone replaced with fatal stubs
- See also venue `docs/PHASE_HANDOFF.md` appendices under `python/strategies/deribit_mm/docs` and `lab/archive/venues/{hip3,okx}`
