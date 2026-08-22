#pragma once

/** OKX-specific env helpers; the generic getenv helpers live in ull::. */

#include "ull/env.hpp"

#include <string>
#include <tuple>

namespace okx::gateway {

using ull::getenv_bool;
using ull::getenv_int;
using ull::getenv_string;
using ull::load_dotenv;

/** OKX_LIVE_ORDERS defaults to 0 (dry-run). Never flip without explicit ops approval. */
inline bool live_orders_enabled() {
  return ull::getenv_bool("OKX_LIVE_ORDERS", /*default=*/false);
}

/** Prefer OKX_API_* from ~/.env (never log secrets). */
inline std::tuple<std::string, std::string, std::string> credentials_from_env() {
  return {
      ull::getenv_string("OKX_API_KEY", ""),
      ull::getenv_string("OKX_API_SECRET", ""),
      ull::getenv_string("OKX_API_PASSPHRASE", ""),
  };
}

}  // namespace okx::gateway
