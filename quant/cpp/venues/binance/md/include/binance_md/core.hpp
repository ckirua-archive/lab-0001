#pragma once

#include "ull/config.hpp"
#include "ull/env.hpp"
#include "ull/io_uring_reactor.hpp"
#include "ull/notify_ring.hpp"
#include "ull/spsc_ring.hpp"
#include "ull/tls_socket.hpp"
#include "ull/ws_frame.hpp"

#include <nlohmann/json.hpp>

namespace binance::md {

using namespace ull;
using json = nlohmann::json;

inline constexpr const char* kUmForceOrderHost = "fstream.binance.com";
/** mercat BinanceUSDMWSAPI.liquidation_all() → "!forceOrder@arr" */
inline constexpr const char* kUmForceOrderPath = "/ws/!forceOrder@arr";
inline constexpr const char* kUmForceOrderUrl =
    "wss://fstream.binance.com/ws/!forceOrder@arr";

inline ull::CoreConfig make_core_config() {
  ull::CoreConfig cfg;
  cfg.env_prefix = "BINANCE_MD";
  cfg.log_tag = "binance-md-cpp";
  cfg.user_agent = "binance-md-cpp/0.1";
  cfg.default_url = kUmForceOrderUrl;
  cfg.notify_ring_name = "binance_md_notify";
  cfg.md_ring_name = "binance_force_order";
  cfg.shm_magic = 0x4F464E42;  // BNFO
  cfg.http_tmp_prefix = "binance-md-http";
  return cfg;
}

}  // namespace binance::md
