#include "deribit_gateway/market_cache.hpp"

#include <cassert>
#include <iostream>
#include <string>

using namespace deribit::gateway;

static int failures = 0;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n";          \
      ++failures;                                                                           \
    }                                                                                       \
  } while (0)

int main() {
  {
    auto params = build_auth_params("cid", "csecret");
    CHECK(params["client_id"] == "cid");
    CHECK(params["client_secret"] == "csecret");
    CHECK(params["grant_type"] == "client_credentials");
    // Field order for mercat compatibility (nlohmann object preserves insertion order).
    auto it = params.begin();
    CHECK(it.key() == "client_id");
    ++it;
    CHECK(it.key() == "client_secret");
    ++it;
    CHECK(it.key() == "grant_type");
  }

  {
    nlohmann::json result = {{"access_token", "at"},
                             {"refresh_token", "rt"},
                             {"expires_in", 900},
                             {"scope", "connection"}};
    auto tokens = parse_auth_result(result);
    CHECK(tokens.access_token == "at");
    CHECK(tokens.refresh_token == "rt");
    CHECK(tokens.expires_in == 900);
    CHECK(tokens.scope == "connection");
  }

  {
    bool threw = false;
    try {
      parse_auth_result(nlohmann::json{{"access_token", "x"}});
    } catch (...) {
      threw = true;
    }
    CHECK(threw);
  }

  {
    auto rpc = build_rpc("public/auth", build_auth_params("a", "b"), 7);
    CHECK(rpc["jsonrpc"] == "2.0");
    CHECK(rpc["id"] == 7);
    CHECK(rpc["method"] == "public/auth");
    CHECK(rpc["params"]["grant_type"] == "client_credentials");
  }

  {
    auto params = build_refresh_params("rt-1");
    CHECK(params["grant_type"] == "refresh_token");
    CHECK(params["refresh_token"] == "rt-1");
  }

  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
