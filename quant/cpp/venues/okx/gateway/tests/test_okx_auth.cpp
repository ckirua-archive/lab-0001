#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "okx_gateway/okx_auth.hpp"

namespace {

int failures = 0;

void check(bool ok, std::string_view name) {
  if (!ok) {
    std::cerr << "FAIL " << name << '\n';
    ++failures;
  }
}

void expect_eq(std::string_view name, std::string_view got, std::string_view want) {
  if (got != want) {
    std::cerr << "FAIL " << name << "\n  got:  " << got << "\n  want: " << want << '\n';
    ++failures;
  }
}

// Offline fixture secret — not a real credential.
constexpr std::string_view kSecret = "test-secret-key-for-okx-vectors";
constexpr std::string_view kIsoTs = "2020-12-08T09:08:57.715Z";
constexpr std::string_view kWsTs = "1538054050";

}  // namespace

int main() {
  using namespace okx::gateway;

  // --- Pure HMAC golden vectors (Python hashlib parity) ---
  {
    const auto payload =
        build_sign_payload(kIsoTs, "GET", "/api/v5/account/balance?ccy=BTC", {});
    expect_eq("prehash.get_qs", payload,
              "2020-12-08T09:08:57.715ZGET/api/v5/account/balance?ccy=BTC");
    expect_eq("sign.rest.get_qs", sign_rest(kSecret, kIsoTs, "GET",
                                            "/api/v5/account/balance?ccy=BTC"),
              "+3sgk5LMtnhU76ncLk92OQkKGJ6E5GQ3QfSm+4TZr6c=");
  }

  {
    expect_eq("sign.rest.get",
              sign_rest(kSecret, kIsoTs, "GET", "/api/v5/account/balance"),
              "TZs8QnwBxw2jGCVn57XlBMNruxm/0LueRKRmxBm0f5w=");
  }

  {
    constexpr std::string_view body =
        R"({"instId":"BTC-USDT","tdMode":"cash","side":"buy","ordType":"limit","px":"1000","sz":"0.01"})";
    const auto payload = build_sign_payload(kIsoTs, "post", "/api/v5/trade/order", body);
    expect_eq("prehash.post_upper", payload,
              std::string(kIsoTs) + "POST/api/v5/trade/order" + std::string(body));
    expect_eq("sign.rest.post", sign_rest(kSecret, kIsoTs, "post", "/api/v5/trade/order", body),
              "moj055/szlUawA0/MJzUoasZQURQVW9YZQKfI4k8CFM=");
  }

  {
    expect_eq("sign.ws_login", sign_ws_login(kSecret, kWsTs),
              "LJSV7AGJ2rWOeHHO91MA5aYeFBPP1v8dJHrn9JhU+Bw=");
    const auto payload = build_sign_payload(kWsTs, "GET", "/users/self/verify", {});
    expect_eq("prehash.ws_login", payload, "1538054050GET/users/self/verify");
  }

  // --- OkxAuth REST headers + WS login JSON (fixture creds, never real secrets) ---
  {
    OkxCredentials creds;
    creds.api_key = "fixture-api-key";
    creds.api_secret = std::string(kSecret);
    creds.passphrase = "fixture-passphrase";
    OkxAuth auth(std::move(creds));

    const auto hdrs =
        auth.rest_headers("GET", "/api/v5/account/balance?ccy=BTC", {}, kIsoTs);
    expect_eq("hdr.key", hdrs.key, "fixture-api-key");
    expect_eq("hdr.passphrase", hdrs.passphrase, "fixture-passphrase");
    expect_eq("hdr.timestamp", hdrs.timestamp, kIsoTs);
    expect_eq("hdr.sign", hdrs.sign, "+3sgk5LMtnhU76ncLk92OQkKGJ6E5GQ3QfSm+4TZr6c=");

    const auto m = hdrs.as_map();
    check(m.at("OK-ACCESS-KEY") == "fixture-api-key", "map.key");
    check(m.at("OK-ACCESS-SIGN") == hdrs.sign, "map.sign");
    check(m.at("OK-ACCESS-TIMESTAMP") == kIsoTs, "map.ts");
    check(m.at("OK-ACCESS-PASSPHRASE") == "fixture-passphrase", "map.pass");

    const auto login = auth.ws_login_message(kWsTs);
    expect_eq("ws.op", login.at("op").get<std::string>(), "login");
    check(login.at("args").is_array() && login.at("args").size() == 1, "ws.args_len");
    const auto& arg = login.at("args").at(0);
    expect_eq("ws.apiKey", arg.at("apiKey").get<std::string>(), "fixture-api-key");
    expect_eq("ws.passphrase", arg.at("passphrase").get<std::string>(), "fixture-passphrase");
    expect_eq("ws.timestamp", arg.at("timestamp").get<std::string>(), kWsTs);
    expect_eq("ws.sign", arg.at("sign").get<std::string>(),
              "LJSV7AGJ2rWOeHHO91MA5aYeFBPP1v8dJHrn9JhU+Bw=");
  }

  // --- Timestamp helpers shape (offline; no network) ---
  {
    const auto iso = iso8601_timestamp_ms_utc();
    check(iso.size() == 24 && iso.back() == 'Z' && iso[10] == 'T', "iso.shape");
    const auto sec = unix_timestamp_sec();
    check(!sec.empty() && sec.find('.') == std::string::npos, "unix_sec.int");
  }

  // Incomplete credentials must throw without leaking values.
  {
    bool threw = false;
    try {
      OkxAuth auth(OkxCredentials{"k", "", "p"});
      (void)auth;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "incomplete_throws");
  }

  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "okx_auth golden vectors ok\n";
  return 0;
}
