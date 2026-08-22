#include "okx_gateway/okx_auth.hpp"

#include "okx_gateway/env.hpp"

#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <stdexcept>

namespace okx::gateway {
namespace {

std::string base64_encode(const unsigned char* data, std::size_t len) {
  const std::size_t out_len = 4 * ((len + 2) / 3);
  std::string out(out_len, '\0');
  const int n = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(&out[0]), data,
                                static_cast<int>(len));
  if (n < 0) {
    throw std::runtime_error("base64 encode failed");
  }
  out.resize(static_cast<std::size_t>(n));
  return out;
}

std::string to_upper_method(std::string_view method) {
  std::string out;
  out.reserve(method.size());
  for (char c : method) {
    if (c >= 'a' && c <= 'z') {
      out.push_back(static_cast<char>(c - 'a' + 'A'));
    } else {
      out.push_back(c);
    }
  }
  return out;
}

}  // namespace

OkxCredentials load_credentials_from_env() {
  OkxCredentials c;
  c.api_key = getenv_string("OKX_API_KEY", "");
  c.api_secret = getenv_string("OKX_API_SECRET", "");
  c.passphrase = getenv_string("OKX_API_PASSPHRASE", "");
  return c;
}

std::string hmac_sha256_base64(std::string_view secret, std::string_view message) {
  unsigned char dig[EVP_MAX_MD_SIZE];
  unsigned int dig_len = 0;
  if (HMAC(EVP_sha256(), secret.data(), static_cast<int>(secret.size()),
           reinterpret_cast<const unsigned char*>(message.data()), message.size(), dig,
           &dig_len) == nullptr) {
    throw std::runtime_error("HMAC-SHA256 failed");
  }
  return base64_encode(dig, dig_len);
}

std::string build_sign_payload(std::string_view timestamp, std::string_view method,
                               std::string_view request_path, std::string_view body) {
  std::string out;
  out.reserve(timestamp.size() + method.size() + request_path.size() + body.size() + 4);
  out.append(timestamp);
  out.append(to_upper_method(method));
  out.append(request_path);
  out.append(body);
  return out;
}

std::string sign_rest(std::string_view secret, std::string_view timestamp_iso,
                      std::string_view method, std::string_view request_path,
                      std::string_view body) {
  return hmac_sha256_base64(secret,
                            build_sign_payload(timestamp_iso, method, request_path, body));
}

std::string sign_ws_login(std::string_view secret, std::string_view timestamp_sec) {
  return hmac_sha256_base64(secret,
                            build_sign_payload(timestamp_sec, "GET", "/users/self/verify", {}));
}

std::string iso8601_timestamp_ms_utc() {
  using clock = std::chrono::system_clock;
  const auto now = clock::now();
  const auto secs = clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) %
                  1000;
  const auto ms_abs = ms.count() < 0 ? -ms.count() : ms.count();

  std::tm tm{};
  gmtime_r(&secs, &tm);

  // Fixed-width ISO-8601 ms UTC; oversized buffer avoids -Wformat-truncation noise.
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03lldZ", tm.tm_year + 1900,
                tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
                static_cast<long long>(ms_abs));
  return std::string(buf);
}

std::string unix_timestamp_sec() {
  using clock = std::chrono::system_clock;
  const auto secs =
      std::chrono::duration_cast<std::chrono::seconds>(clock::now().time_since_epoch()).count();
  return std::to_string(secs);
}

std::map<std::string, std::string> RestAuthHeaders::as_map() const {
  return {
      {"OK-ACCESS-KEY", key},
      {"OK-ACCESS-SIGN", sign},
      {"OK-ACCESS-TIMESTAMP", timestamp},
      {"OK-ACCESS-PASSPHRASE", passphrase},
  };
}

OkxAuth::OkxAuth(OkxCredentials creds) : creds_(std::move(creds)) {
  if (!creds_.complete()) {
    throw std::invalid_argument("OKX credentials incomplete (key/secret/passphrase required)");
  }
}

OkxAuth OkxAuth::from_env() {
  auto creds = load_credentials_from_env();
  if (!creds.complete()) {
    // Never include secret values in the error.
    throw std::runtime_error(
        "missing OKX_API_KEY / OKX_API_SECRET / OKX_API_PASSPHRASE in environment");
  }
  return OkxAuth(std::move(creds));
}

RestAuthHeaders OkxAuth::rest_headers(std::string_view method, std::string_view request_path,
                                      std::string_view body,
                                      std::string_view timestamp_iso) const {
  RestAuthHeaders h;
  h.key = creds_.api_key;
  h.passphrase = creds_.passphrase;
  h.timestamp = timestamp_iso.empty() ? iso8601_timestamp_ms_utc() : std::string(timestamp_iso);
  h.sign = sign_rest(creds_.api_secret, h.timestamp, method, request_path, body);
  return h;
}

nlohmann::json OkxAuth::ws_login_message(std::string_view timestamp_sec) const {
  const std::string ts =
      timestamp_sec.empty() ? unix_timestamp_sec() : std::string(timestamp_sec);
  const std::string sign = sign_ws_login(creds_.api_secret, ts);
  return nlohmann::json{
      {"op", "login"},
      {"args",
       nlohmann::json::array({nlohmann::json{{"apiKey", creds_.api_key},
                                             {"passphrase", creds_.passphrase},
                                             {"timestamp", ts},
                                             {"sign", sign}}})},
  };
}

nlohmann::json okx_rest_auth_headers(const std::string& method, const std::string& path,
                                     const std::string& body) {
  const auto auth = OkxAuth::from_env();
  const auto h = auth.rest_headers(method, path, body);
  return nlohmann::json{{"OK-ACCESS-KEY", h.key},
                        {"OK-ACCESS-SIGN", h.sign},
                        {"OK-ACCESS-TIMESTAMP", h.timestamp},
                        {"OK-ACCESS-PASSPHRASE", h.passphrase}};
}

nlohmann::json okx_ws_login_args() {
  return OkxAuth::from_env().ws_login_message();
}

}  // namespace okx::gateway
