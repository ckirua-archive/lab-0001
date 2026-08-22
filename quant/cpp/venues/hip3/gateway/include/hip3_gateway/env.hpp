#pragma once

/** HIP-3 / HL-specific env helpers; the generic getenv helpers live in ull::. */

#include "ull/env.hpp"

#include <string>

namespace hip3::gateway {

using ull::getenv_bool;
using ull::getenv_int;
using ull::getenv_string;
using ull::load_dotenv;

/** HL_LIVE_ORDERS defaults to 0 (dry-run). Never flip without explicit ops approval. */
inline bool live_orders_enabled() {
  return ull::getenv_bool("HL_LIVE_ORDERS", /*default=*/false);
}

}  // namespace hip3::gateway
