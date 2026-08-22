#include "ull/unix_rpc/rpc.hpp"

#include <iostream>

using namespace ull;

static int failures = 0;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #cond << "\n"; \
      ++failures;                                                                  \
    }                                                                              \
  } while (0)

int main() {
  {
    auto line = encode_request("health", nlohmann::json::object(), 1);
    CHECK(line.back() == '\n');
    auto obj = parse_message(line);
    auto req = parse_request(obj);
    CHECK(req.method == "health");
    CHECK(req.id && *req.id == 1);
  }

  {
    auto line = encode_result(2, nlohmann::json{{"ok", true}});
    auto obj = parse_message(line);
    CHECK(obj["result"]["ok"] == true);
  }

  {
    auto line = encode_error(3, -32601, "Method not found");
    auto obj = parse_message(line);
    CHECK(obj["error"]["code"] == -32601);
  }

  {
    auto [kind, target] = parse_url("unix:///tmp/deribit-gateway.sock");
    CHECK(kind == "unix");
    CHECK(std::get<std::string>(target) == "/tmp/deribit-gateway.sock");
  }

  if (failures) {
    return 1;
  }
  std::cout << "ok\n";
  return 0;
}
