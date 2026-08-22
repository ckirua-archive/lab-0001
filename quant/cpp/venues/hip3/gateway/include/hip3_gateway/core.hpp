#pragma once

/**
 * libull glue for the HIP-3 / Hyperliquid gateway.
 *
 * The generic infrastructure (io_uring TLS waits, WS framing, SHM rings,
 * Unix JSON-RPC, HTTP pool) lives in quant/cpp/core as `ull::`. This header
 * imports it into hip3::gateway and defines the venue CoreConfig — env prefix
 * HL_GATEWAY, ring names hip3_gateway_notify / hip3_gateway_md, SHM magic
 * "HLGT" — so wire behavior matches the pre-refactor gateway bit-for-bit.
 * make_core_config() must be installed via ull::set_core_config before any
 * ring/env use (main() and the Python binder both do).
 */

#include "ull/config.hpp"
#include "ull/env.hpp"
#include "ull/http_iouring.hpp"
#include "ull/io_uring_reactor.hpp"
#include "ull/md_shm_ring.hpp"
#include "ull/notify_ring.hpp"
#include "ull/spsc_ring.hpp"
#include "ull/tls_socket.hpp"
#include "ull/unix_rpc/rpc.hpp"
#include "ull/unix_rpc/server.hpp"
#include "ull/ws_frame.hpp"

namespace hip3::gateway {

using namespace ull;

inline ull::CoreConfig make_core_config() {
  ull::CoreConfig cfg;
  cfg.env_prefix = "HL_GATEWAY";
  cfg.log_tag = "hip3-gateway-cpp";
  cfg.user_agent = "hip3-gateway-cpp/0.1";
  cfg.default_url = "unix:///tmp/hip3-gateway.sock";
  cfg.notify_ring_name = "hip3_gateway_notify";
  cfg.md_ring_name = "hip3_gateway_md";
  cfg.shm_magic = 0x54474C48;  // "HLGT" little-endian
  cfg.http_tmp_prefix = "hip3-http";
  return cfg;
}

}  // namespace hip3::gateway
