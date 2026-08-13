#include "stink_gateway/handlers.hpp"
#include "stink_gateway/rpc.hpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace stink::gateway;
    // No credentials / no network for ping+health meta paths.
    GatewayHandlers h(/*own_deadman=*/false, 90);
    auto pong = h.dispatch("ping", nlohmann::json::object());
    assert(pong.value("ok", false) == true);
    assert(pong.contains("ts"));
    auto health = h.dispatch("health", nlohmann::json::object());
    assert(health.value("ok", false) == true);
    assert(health.value("impl", "") == "cpp26");
    bool threw = false;
    try {
        h.dispatch("no.such.method", {});
    } catch (const RpcError& e) {
        threw = (e.code() == -32601);
    }
    assert(threw);
    std::cout << "test_handlers_ping ok\n";
    return 0;
}
