#include "hip3_gateway/hl_http.hpp"

#include "hip3_gateway/env.hpp"

#include <cctype>
#include <map>

namespace hip3::gateway {
namespace {

std::string ascii_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

const std::map<std::string, std::string> kJsonHeaders{{"Content-Type", "application/json"}};

}  // namespace

std::string HlHttp::info_url_from_env() {
  return getenv_string("HL_INFO_URL", kDefaultInfoUrl);
}

std::string HlHttp::exchange_url_from_env() {
  return getenv_string("HL_EXCHANGE_URL", kDefaultExchangeUrl);
}

HlHttp::HlHttp(double timeout_s)
    : client_(timeout_s),
      info_url_(info_url_from_env()),
      exchange_url_(exchange_url_from_env()) {}

HttpResponse HlHttp::post_info_raw(const std::string& body) const {
  return client_.post(info_url_, body, kJsonHeaders);
}

HttpResponse HlHttp::post_info(const nlohmann::json& body) const {
  return post_info_raw(body.dump());
}

HttpResponse HlHttp::meta_and_asset_ctxs(std::string_view dex) const {
  return post_info(hl_info::meta_and_asset_ctxs(dex));
}

HttpResponse HlHttp::meta(std::string_view dex) const {
  return post_info(hl_info::meta(dex));
}

HttpResponse HlHttp::open_orders(std::string_view user, std::string_view dex) const {
  return post_info(hl_info::open_orders(user, dex));
}

HttpResponse HlHttp::post_exchange(const std::string& body) const {
  return client_.post(exchange_url_, body, kJsonHeaders);
}

HttpResponse HlHttp::post_exchange(const nlohmann::json& body) const {
  return post_exchange(body.dump());
}

namespace hl_info {

nlohmann::json meta(std::string_view dex) {
  nlohmann::json body = {{"type", "meta"}};
  if (!dex.empty()) body["dex"] = dex;
  return body;
}

nlohmann::json meta_and_asset_ctxs(std::string_view dex) {
  nlohmann::json body = {{"type", "metaAndAssetCtxs"}};
  if (!dex.empty()) body["dex"] = dex;
  return body;
}

nlohmann::json open_orders(std::string_view user, std::string_view dex) {
  nlohmann::json body = {{"type", "openOrders"}, {"user", ascii_lower(user)}};
  if (!dex.empty()) body["dex"] = dex;
  return body;
}

nlohmann::json all_mids(std::string_view dex) {
  nlohmann::json body = {{"type", "allMids"}};
  if (!dex.empty()) body["dex"] = dex;
  return body;
}

nlohmann::json l2_book(std::string_view coin) {
  return nlohmann::json{{"type", "l2Book"}, {"coin", coin}};
}

}  // namespace hl_info

}  // namespace hip3::gateway
