#pragma once

#include "okx_gateway/core.hpp"

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace okx::gateway {

inline constexpr std::string_view kDefaultRestUrl = "https://www.okx.com";

/**
 * OKX v5 REST: public instruments / time via http_iouring.
 * Signed backup OE can attach later; Wave-1 keeps LIVE=0.
 */
class OkxRest {
 public:
  explicit OkxRest(double timeout_s = 20.0);

  const std::string& base_url() const { return base_url_; }
  bool ready() const { return true; }

  HttpResponse get_raw(std::string_view path_and_query) const;

  /** GET /api/v5/public/instruments?instType=... */
  nlohmann::json get_instruments(std::string_view inst_type = "SWAP") const;

  /** GET /api/v5/public/time */
  nlohmann::json get_server_time() const;

  /** Offline-friendly wrappers used by early stubs / tests. */
  nlohmann::json get_instruments_stub(const std::string& inst_type = "SWAP") const {
    return get_instruments(inst_type);
  }
  nlohmann::json get_server_time_stub() const { return get_server_time(); }

  const HttpClient& client() const { return client_; }

  static std::string base_url_from_env();

 private:
  HttpClient client_;
  std::string base_url_;
};

}  // namespace okx::gateway
