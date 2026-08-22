#pragma once

/**
 * Plan-facing public MD header.
 * Implementation lives in okx_ws.hpp / okx_ws.cpp (Agent W).
 */
#include "okx_gateway/okx_ws.hpp"

namespace okx::gateway {

using OkxWsPublic = OkxWsPublicClient;
using OkxWsPublicConfig = OkxWsConfig;

inline OkxWsConfig okx_ws_public_config_from_env() { return okx_ws_config_from_env(); }

}  // namespace okx::gateway
