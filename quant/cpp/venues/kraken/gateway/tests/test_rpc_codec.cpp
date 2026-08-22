#include "stink_gateway/rpc.hpp"

#include <cassert>
#include <iostream>

int main() {
    using namespace stink::gateway;
    auto req = encode_request("ping", nlohmann::json::object(), 1);
    assert(req.back() == '\n');
    auto obj = parse_message(req);
    auto parsed = parse_request(obj);
    assert(parsed.method == "ping");
    auto ok = encode_result(1, {{"ok", true}});
    assert(ok.find("\"ok\":true") != std::string::npos || ok.find("\"ok\": true") != std::string::npos);
    auto [kind, path] = parse_url("unix:///tmp/stink-test.sock");
    assert(kind == "unix");
    assert(std::get<std::string>(path) == "/tmp/stink-test.sock");
    std::cout << "test_rpc_codec ok\n";
    return 0;
}
