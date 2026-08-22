#pragma once

/**
 * Process-wide runtime configuration for libull.
 *
 * No per-venue #ifdef: every venue-specific knob (env-var prefix, ring names,
 * SHM magic, wire user-agent, log tag) is carried here at runtime. Venue
 * main()/binder entry points call set_core_config() once at startup, before
 * any ull component reads env or opens rings.
 */

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace ull {

struct CoreConfig {
  /** Env-var prefix, e.g. "DERIBIT_GATEWAY" → DERIBIT_GATEWAY_IO_URING etc. */
  std::string env_prefix = "ULL_GATEWAY";
  /** stderr log tag, e.g. "deribit-gateway-cpp". */
  std::string log_tag = "ull-gateway";
  /** User-Agent for WS handshake + HTTP requests, e.g. "deribit-gateway-cpp/0.1". */
  std::string user_agent = "ull-gateway/0.1";
  /** Fallback JSON-RPC URL when <prefix>_URL is unset. */
  std::string default_url = "unix:///tmp/ull-gateway.sock";
  /** Default notify ring name when <prefix>_SHM_NOTIFY_NAME is unset. */
  std::string notify_ring_name = "ull_gateway_notify";
  /** Default MD ring name when <prefix>_MD_RING_NAME is unset. */
  std::string md_ring_name = "ull_gateway_md";
  /** SHM ring header magic, e.g. 0x44425447 "DBTG" (little-endian). */
  std::uint32_t shm_magic = 0x314C4C55;  // "ULL1" little-endian
  /** /tmp file prefix for the curl HTTP fallback. */
  std::string http_tmp_prefix = "ull-http";
};

namespace detail {
inline CoreConfig& mutable_core_config() {
  static CoreConfig cfg;
  return cfg;
}
}  // namespace detail

/** Read the active config (defaults until set_core_config is called). */
inline const CoreConfig& core_config() { return detail::mutable_core_config(); }

/** Install venue config. Call once at startup before using rings/env knobs. */
inline void set_core_config(CoreConfig cfg) {
  detail::mutable_core_config() = std::move(cfg);
}

/** "<env_prefix>_<suffix>", e.g. env_name("IO_URING") → "DERIBIT_GATEWAY_IO_URING". */
inline std::string env_name(std::string_view suffix) {
  std::string out = core_config().env_prefix;
  out += '_';
  out += suffix;
  return out;
}

}  // namespace ull
