// Agent W owns public MD in okx_ws.cpp.
// This translation unit remains so older CMake lists that reference
// src/okx_ws_public.cpp still link; symbols live in okx_ws.cpp.
#include "okx_gateway/okx_ws_public.hpp"

namespace okx::gateway {
// Intentionally empty — OkxWsPublic is an alias of OkxWsPublicClient.
}
