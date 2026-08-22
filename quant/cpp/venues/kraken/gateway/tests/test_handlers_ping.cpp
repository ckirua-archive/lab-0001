#include "stink_gateway/handlers.hpp"
#include "stink_gateway/rpc.hpp"

#include <cassert>
#include <iostream>
#include <string>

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

    // futures.edit_order is registered; empty params fail validation without REST.
    bool edit_not_found = false;
    bool edit_args = false;
    try {
        h.dispatch("futures.edit_order", nlohmann::json::object());
    } catch (const RpcError& e) {
        edit_not_found = (e.code() == -32601);
        const std::string msg = e.what();
        edit_args = (e.code() != -32601) && (msg.find("orderId") != std::string::npos);
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        edit_args = msg.find("orderId") != std::string::npos;
    }
    assert(!edit_not_found);
    assert(edit_args);

    std::cout << "test_handlers_ping ok\n";
    return 0;
}
