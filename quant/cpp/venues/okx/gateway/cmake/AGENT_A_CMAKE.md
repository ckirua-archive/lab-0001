# Agent A CMake coordination

Landed and wired into Agent S root `CMakeLists.txt`:

- Sources: `src/okx_auth.cpp`, `include/okx_gateway/okx_auth.hpp`
- Test: `tests/test_okx_auth.cpp` (offline golden vectors; no network)
- Root already has `src/okx_auth.cpp` in `okx_gateway` and
  `if(EXISTS .../tests/test_okx_auth.cpp) okx_add_test(test_okx_auth ...)`
- Optional fragment `cmake/okx_auth.cmake` for OBJECT-only builds
- Standalone verify: `build-auth-standalone/` (auth-only; does not need full gateway)

Credentials: `OKX_API_KEY` / `OKX_API_SECRET` / `OKX_API_PASSPHRASE` (never logged).
