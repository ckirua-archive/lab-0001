#include "stink_gateway/ws_multiplexer.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

using namespace stink::gateway;

static void test_unified_default_off() {
    ::unsetenv("STINK_GATEWAY_WS_UNIFIED");
    assert(!ws_multiplexer_unified());
}

static void test_unified_env_on() {
    ::setenv("STINK_GATEWAY_WS_UNIFIED", "1", 1);
    assert(ws_multiplexer_unified());
    ::unsetenv("STINK_GATEWAY_WS_UNIFIED");
}

static void test_parse_wss_url() {
    std::string host, path;
    int port = 0;
    ws_multiplexer_detail::parse_wss_url("wss://futures.kraken.com/ws/v1", host, path, port);
    assert(host == "futures.kraken.com");
    assert(path == "/ws/v1");
    assert(port == 443);

    ws_multiplexer_detail::parse_wss_url("wss://ws-auth.kraken.com:443/v2", host, path, port);
    assert(host == "ws-auth.kraken.com");
    assert(port == 443);
}

static void test_multiplexer_register() {
    WsSessionLoop::Config cfg;
    cfg.url = "wss://example.test/ws";
    cfg.should_stop = [] { return true; };
    auto loop = std::make_unique<WsSessionLoop>(std::move(cfg));
    void* handle = WsMultiplexer::instance().add_session(std::move(loop));
    assert(handle != nullptr);
    assert(WsMultiplexer::instance().session_count() == 1);
    WsMultiplexer::instance().remove_session(handle);
    assert(WsMultiplexer::instance().session_count() == 0);
}

int main() {
    test_unified_default_off();
    test_unified_env_on();
    test_parse_wss_url();
    test_multiplexer_register();
    std::puts("test_ws_multiplexer OK");
    return 0;
}
