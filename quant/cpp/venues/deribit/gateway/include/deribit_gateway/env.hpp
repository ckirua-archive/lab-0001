#pragma once

/** Deribit-specific env helpers; the generic getenv helpers live in ull::. */

#include "ull/env.hpp"

#include <string>
#include <utility>

namespace deribit::gateway {

using ull::getenv_bool;
using ull::getenv_int;
using ull::getenv_string;
using ull::load_dotenv;

/** Prefer DERIBIT_API_* then CLIENT_* then KEY/SECRET (matches Python + .env). */
inline std::pair<std::string, std::string> credentials_from_env() {
  auto first = [](std::initializer_list<const char*> names) -> std::string {
    for (const char* n : names) {
      if (auto v = ull::getenv_string(n)) {
        return *v;
      }
    }
    return {};
  };
  return {
      first({"DERIBIT_API_KEY", "DERIBIT_CLIENT_ID", "DERIBIT_KEY"}),
      first({"DERIBIT_API_SECRET", "DERIBIT_CLIENT_SECRET", "DERIBIT_SECRET"}),
  };
}

/**
 * C++ gateway default: production WSS when unset (prod keys in .env).
 * Set DERIBIT_USE_PROD=0 for testnet. Python package still defaults to testnet.
 */
inline bool use_prod() { return ull::getenv_bool("DERIBIT_USE_PROD", /*default=*/true); }

inline bool live_orders_enabled() {
  return ull::getenv_bool("DERIBIT_MM_LIVE_ORDERS", /*default=*/false);
}

}  // namespace deribit::gateway
