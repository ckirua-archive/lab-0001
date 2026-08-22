#pragma once

/**
 * libull glue for the OKX gateway.
 *
 * The generic infrastructure (io_uring TLS waits, WS framing, SHM rings,
 * Unix JSON-RPC, HTTP pool) lives in quant/cpp/core as `ull::`. This header
 * imports it into okx::gateway and defines the venue CoreConfig — env prefix
 * OKX_GATEWAY, ring names okx_gateway_notify / okx_gateway_md, SHM magic
 * "OKXG" — so wire behavior matches the pre-refactor gateway bit-for-bit.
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

namespace okx::gateway {

using namespace ull;

inline ull::CoreConfig make_core_config() {
  ull::CoreConfig cfg;
  cfg.env_prefix = "OKX_GATEWAY";
  cfg.log_tag = "okx-gateway-cpp";
  cfg.user_agent = "okx-gateway-cpp/0.1";
  cfg.default_url = "unix:///tmp/okx-gateway.sock";
  cfg.notify_ring_name = "okx_gateway_notify";
  cfg.md_ring_name = "okx_gateway_md";
  cfg.shm_magic = 0x47584B4F;  // "OKXG" little-endian
  cfg.http_tmp_prefix = "okx-http";
  return cfg;
}

}  // namespace okx::gateway
