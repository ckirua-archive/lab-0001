#pragma once

#include "hip3_gateway/core.hpp"

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace hip3::gateway {

inline constexpr std::string_view kDefaultInfoUrl = "https://api.hyperliquid.xyz/info";
inline constexpr std::string_view kDefaultExchangeUrl = "https://api.hyperliquid.xyz/exchange";

/** HIP-3 / Hyperliquid HTTPS `/info` + `/exchange` client (Agent H). */
class HlHttp {
 public:
  explicit HlHttp(double timeout_s = 20.0);

  void set_info_url(std::string url) { info_url_ = std::move(url); }
  void set_exchange_url(std::string url) { exchange_url_ = std::move(url); }
  const std::string& info_url() const { return info_url_; }
  const std::string& exchange_url() const { return exchange_url_; }

  HttpResponse post_info(const nlohmann::json& body) const;
  HttpResponse post_info_raw(const std::string& body) const;

  HttpResponse meta_and_asset_ctxs(std::string_view dex = "xyz") const;
  HttpResponse meta(std::string_view dex = "xyz") const;
  HttpResponse open_orders(std::string_view user, std::string_view dex = "xyz") const;

  HttpResponse post_exchange(const std::string& body) const;
  HttpResponse post_exchange(const nlohmann::json& body) const;

  const HttpClient& client() const { return client_; }
  bool ready() const { return true; }

  static std::string info_url_from_env();
  static std::string exchange_url_from_env();

 private:
  HttpClient client_;
  std::string info_url_;
  std::string exchange_url_;
};

/** Alias matching Agent S CMake stub name. */
using HlHttpClient = HlHttp;

namespace hl_info {
[[nodiscard]] nlohmann::json meta(std::string_view dex = {});
[[nodiscard]] nlohmann::json meta_and_asset_ctxs(std::string_view dex = {});
[[nodiscard]] nlohmann::json open_orders(std::string_view user, std::string_view dex = {});
[[nodiscard]] nlohmann::json all_mids(std::string_view dex = {});
[[nodiscard]] nlohmann::json l2_book(std::string_view coin);
}  // namespace hl_info

}  // namespace hip3::gateway
