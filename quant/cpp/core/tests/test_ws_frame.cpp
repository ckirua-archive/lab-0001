#include "ull/ws_frame.hpp"

#include "ull/config.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ull;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, \
                    __LINE__);                                              \
      std::abort();                                                         \
    }                                                                       \
  } while (0)

int main() {
  const std::string payload = "hello-ull";
  auto frame = ws_build_text(payload);
  CHECK(frame.size() >= 2);
  CHECK((frame[0] & 0x0F) == static_cast<std::uint8_t>(WsOpcode::Text));
  CHECK((frame[1] & 0x80) != 0);  // client masked

  std::vector<WsFrame> out;
  std::string err;
  const std::size_t consumed = ws_parse_frames(frame.data(), frame.size(), out, err);
  CHECK(err.empty());
  CHECK(consumed == frame.size());
  CHECK(out.size() == 1);
  CHECK(out[0].opcode == WsOpcode::Text);
  CHECK(out[0].fin);
  CHECK(out[0].payload.size() == payload.size());
  CHECK(std::memcmp(out[0].payload.data(), payload.data(), payload.size()) == 0);

  // Handshake User-Agent tracks CoreConfig (venue-parameterized).
  {
    CoreConfig cfg;
    cfg.user_agent = "deribit-gateway-cpp/0.1";
    set_core_config(cfg);
    auto [req, key] = ws_client_handshake("www.deribit.com", "/ws/api/v2");
    CHECK(req.find("Upgrade: websocket") != std::string::npos);
    CHECK(req.find("User-Agent: deribit-gateway-cpp/0.1") != std::string::npos);
    CHECK(!key.empty());
  }

  std::puts("test_ws_frame OK");
  return 0;
}
