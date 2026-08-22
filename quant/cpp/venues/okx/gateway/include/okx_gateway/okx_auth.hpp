#pragma once

#include <map>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace okx::gateway {

/// OKX v5 API credentials (key / secret / passphrase). Never log these values.
struct OkxCredentials {
  std::string api_key;
  std::string api_secret;
  std::string passphrase;

  [[nodiscard]] bool complete() const noexcept {
    return !api_key.empty() && !api_secret.empty() && !passphrase.empty();
  }
};

/// Load `OKX_API_KEY` / `OKX_API_SECRET` / `OKX_API_PASSPHRASE`. Never logs secrets.
[[nodiscard]] OkxCredentials load_credentials_from_env();

/// Alias used by peer stubs / Agent H.
[[nodiscard]] inline OkxCredentials load_okx_credentials_from_env() {
  return load_credentials_from_env();
}

/// HMAC-SHA256(secret, message) → Base64 (OKX `OK-ACCESS-SIGN` / WS `sign`).
[[nodiscard]] std::string hmac_sha256_base64(std::string_view secret, std::string_view message);

/// Pre-hash: `timestamp + method + requestPath + body` (body omitted when empty).
[[nodiscard]] std::string build_sign_payload(std::string_view timestamp, std::string_view method,
                                             std::string_view request_path,
                                             std::string_view body = {});

/// REST sign: ISO-8601 UTC ms timestamp (e.g. `2020-12-08T09:08:57.715Z`).
[[nodiscard]] std::string sign_rest(std::string_view secret, std::string_view timestamp_iso,
                                    std::string_view method, std::string_view request_path,
                                    std::string_view body = {});

/// WS login sign: Unix epoch seconds string + `GET` + `/users/self/verify`.
[[nodiscard]] std::string sign_ws_login(std::string_view secret, std::string_view timestamp_sec);

/// Current UTC time as ISO-8601 with millisecond precision (`...Z`).
[[nodiscard]] std::string iso8601_timestamp_ms_utc();

/// Current Unix epoch seconds as decimal string (WS login `timestamp`).
[[nodiscard]] std::string unix_timestamp_sec();

struct RestAuthHeaders {
  std::string key;         // OK-ACCESS-KEY
  std::string sign;        // OK-ACCESS-SIGN
  std::string timestamp;   // OK-ACCESS-TIMESTAMP
  std::string passphrase;  // OK-ACCESS-PASSPHRASE

  [[nodiscard]] std::map<std::string, std::string> as_map() const;
};

/// Signer for REST headers and private WS `login` messages. Secrets are never logged.
class OkxAuth {
 public:
  explicit OkxAuth(OkxCredentials creds);

  /// Construct from env vars. Throws if any credential is missing.
  [[nodiscard]] static OkxAuth from_env();

  [[nodiscard]] bool has_credentials() const noexcept { return creds_.complete(); }

  [[nodiscard]] const std::string& api_key() const noexcept { return creds_.api_key; }
  [[nodiscard]] const std::string& passphrase() const noexcept { return creds_.passphrase; }

  /// Build signed REST auth headers. Empty `timestamp_iso` → now (ISO ms UTC).
  [[nodiscard]] RestAuthHeaders rest_headers(std::string_view method,
                                             std::string_view request_path,
                                             std::string_view body = {},
                                             std::string_view timestamp_iso = {}) const;

  /// Build private WS login JSON: `{"op":"login","args":[{apiKey,passphrase,timestamp,sign}]}`.
  /// Empty `timestamp_sec` → now (Unix seconds).
  [[nodiscard]] nlohmann::json ws_login_message(std::string_view timestamp_sec = {}) const;

 private:
  OkxCredentials creds_;
};

/// Peer-friendly helpers (real signing; not stubs). Prefer `OkxAuth` for production paths.
[[nodiscard]] nlohmann::json okx_rest_auth_headers(const std::string& method, const std::string& path,
                                                   const std::string& body = {});
[[nodiscard]] nlohmann::json okx_ws_login_args();

/// Deprecated names kept so early Agent H stubs compile; forward to real signing.
[[nodiscard]] inline nlohmann::json okx_rest_auth_headers_stub(const std::string& method,
                                                               const std::string& path,
                                                               const std::string& body = {}) {
  return okx_rest_auth_headers(method, path, body);
}
[[nodiscard]] inline nlohmann::json okx_ws_login_args_stub() { return okx_ws_login_args(); }

}  // namespace okx::gateway
