/**
 * C ABI for the Python ctypes binder — deribit_shm_* symbols.
 *
 * Logic lives in ull::binder (quant/cpp/core); this TU only installs the
 * Deribit CoreConfig (DBTG magic, deribit_gateway_* ring names) at .so load
 * and stamps out the venue-prefixed extern "C" surface. ABI is unchanged
 * from the pre-refactor libderibit_gateway_shm.so.
 */

#include "deribit_gateway/core.hpp"

#include "ull/shm_binder.hpp"

namespace {

const bool g_core_config_installed = [] {
  ull::set_core_config(deribit::gateway::make_core_config());
  return true;
}();

}  // namespace

ULL_DEFINE_SHM_BINDER(deribit_shm)
