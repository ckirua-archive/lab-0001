#include "okx_gateway/okx_rest.hpp"

#include "okx_gateway/env.hpp"

#include <stdexcept>

namespace okx::gateway {
namespace {

nlohmann::json parse_or_raw(const HttpResponse& resp) {
  nlohmann::json body = nullptr;
  try {
    body = nlohmann::json::parse(resp.body);
  } catch (...) {
    body = resp.body;
  }
  return nlohmann::json{
      {"ok", resp.ok()},
      {"status", resp.status},
      {"body", body},
  };
}

}  // namespace

std::string OkxRest::base_url_from_env() {
  return getenv_string("OKX_REST_URL", kDefaultRestUrl);
}

OkxRest::OkxRest(double timeout_s) : client_(timeout_s), base_url_(base_url_from_env()) {
  while (!base_url_.empty() && base_url_.back() == '/') {
    base_url_.pop_back();
  }
}

HttpResponse OkxRest::get_raw(std::string_view path_and_query) const {
  std::string path(path_and_query);
  if (path.empty() || path.front() != '/') {
    path.insert(path.begin(), '/');
  }
  return client_.get(base_url_ + path);
}

nlohmann::json OkxRest::get_instruments(std::string_view inst_type) const {
  std::string path = "/api/v5/public/instruments?instType=";
  path.append(inst_type);
  return parse_or_raw(get_raw(path));
}

nlohmann::json OkxRest::get_server_time() const {
  return parse_or_raw(get_raw("/api/v5/public/time"));
}

}  // namespace okx::gateway
