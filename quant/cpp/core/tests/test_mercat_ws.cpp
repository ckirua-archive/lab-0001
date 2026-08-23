#include "ull/mercat_ws.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, \
                    __LINE__);                                              \
      std::abort();                                                         \
    }                                                                       \
  } while (0)

int main() {
  CHECK(std::string(ull::mercat_ws_backend_name()) == "mercat");
  CHECK(ull::mercat_ws_url("www.deribit.com", "/ws/api/v2", 443) ==
        "wss://www.deribit.com/ws/api/v2");
  CHECK(ull::mercat_ws_url("127.0.0.1", "/echo", 9001, false) == "ws://127.0.0.1:9001/echo");

  {
    ull::MercatWsSession sess;
    CHECK(!sess.is_connected());
    bool threw = false;
    try {
      sess.send_text("hi");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }

  {
    ull::MercatWsSession::Options opt;
    opt.connect_timeout = std::chrono::milliseconds(200);
    opt.verify_tls = false;
    ull::MercatWsSession sess(opt);
    bool threw = false;
    try {
      sess.connect("not-a-ws-url");
    } catch (const std::runtime_error& ex) {
      threw = true;
      CHECK(std::string(ex.what()).find("mercat WS connect") != std::string::npos);
    }
    CHECK(threw);
    CHECK(!sess.is_connected());
  }

  {
    ull::MercatWsSession::Options opt;
    opt.connect_timeout = std::chrono::milliseconds(300);
    opt.verify_tls = false;
    ull::MercatWsSession sess(opt);
    bool threw = false;
    try {
      sess.connect("ws://127.0.0.1:1/");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(!sess.is_connected());
  }

  if (const char* url = std::getenv("MERCAT_WS_SMOKE_URL")) {
    ull::MercatWsSession::Options opt;
    opt.verify_tls = std::getenv("MERCAT_WS_SMOKE_INSECURE") == nullptr;
    ull::MercatWsSession sess(opt);
    std::string last;
    sess.set_on_text([&](std::string_view text) { last.assign(text); });
    sess.connect(url);
    CHECK(sess.is_connected());
    sess.send_text("ping-mercat");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (last.empty() && std::chrono::steady_clock::now() < deadline) {
      sess.pump(std::chrono::milliseconds(50));
    }
    CHECK(last.find("ping-mercat") != std::string::npos);
    sess.disconnect();
  }

  std::puts("test_mercat_ws OK");
  return 0;
}
