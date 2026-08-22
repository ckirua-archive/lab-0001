#pragma once

/**
 * libull glue for the Deribit gateway.
 *
 * The generic infrastructure (io_uring TLS waits, WS framing, SHM rings,
 * Unix JSON-RPC) lives in quant/cpp/core as `ull::`. This header imports it
 * into deribit::gateway and defines the venue CoreConfig — env prefix
 * DERIBIT_GATEWAY, ring names deribit_gateway_notify / deribit_gateway_md,
 * SHM magic "DBTG" — so wire behavior matches the pre-refactor gateway
 * bit-for-bit. make_core_config() must be installed via ull::set_core_config
 * before any ring/env use (main() and the Python binder both do).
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

namespace deribit::gateway {

using namespace ull;

inline ull::CoreConfig make_core_config() {
  ull::CoreConfig cfg;
  cfg.env_prefix = "DERIBIT_GATEWAY";
  cfg.log_tag = "deribit-gateway-cpp";
  cfg.user_agent = "deribit-gateway-cpp/0.1";
  cfg.default_url = "unix:///tmp/deribit-gateway.sock";
  cfg.notify_ring_name = "deribit_gateway_notify";
  cfg.md_ring_name = "deribit_gateway_md";
  cfg.shm_magic = 0x44425447;  // "DBTG" little-endian
  cfg.http_tmp_prefix = "deribit-http";
  return cfg;
}

}  // namespace deribit::gateway
