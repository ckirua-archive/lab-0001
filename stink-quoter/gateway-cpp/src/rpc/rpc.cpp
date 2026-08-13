#include "stink_gateway/rpc.hpp"

#include "stink_gateway/env.hpp"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

std::string trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

}  // namespace

RpcError::RpcError(int code, std::string message, nlohmann::json data)
    : std::runtime_error(message), code_(code), message_(std::move(message)), data_(std::move(data)) {}

std::string encode_request(std::string_view method, const nlohmann::json& params,
                           const nlohmann::json& req_id) {
    nlohmann::json msg = {
        {"jsonrpc", "2.0"},
        {"id", req_id},
        {"method", std::string(method)},
        {"params", params.is_null() ? nlohmann::json::object() : params},
    };
    return msg.dump() + "\n";
}

std::string encode_result(const nlohmann::json& req_id, const nlohmann::json& result) {
    nlohmann::json msg = {
        {"jsonrpc", "2.0"},
        {"id", req_id},
        {"result", result},
    };
    return msg.dump() + "\n";
}

std::string encode_error(const nlohmann::json& req_id, int code, std::string_view message,
                         const nlohmann::json& data) {
    nlohmann::json err = {
        {"code", code},
        {"message", std::string(message)},
    };
    if (!data.is_null()) {
        err["data"] = data;
    }
    nlohmann::json msg = {
        {"jsonrpc", "2.0"},
        {"id", req_id},
        {"error", std::move(err)},
    };
    return msg.dump() + "\n";
}

std::string encode_notification(std::string_view method, const nlohmann::json& params) {
    nlohmann::json msg = {
        {"jsonrpc", "2.0"},
        {"method", std::string(method)},
        {"params", params.is_null() ? nlohmann::json::object() : params},
    };
    return msg.dump() + "\n";
}

nlohmann::json parse_message(std::string_view raw) {
    nlohmann::json obj;
    try {
        obj = nlohmann::json::parse(raw);
    } catch (const nlohmann::json::exception& e) {
        throw RpcError(-32700, std::string("Parse error: ") + e.what());
    }
    if (!obj.is_object()) {
        throw RpcError(-32600, "Invalid Request: not an object");
    }
    return obj;
}

RpcRequest parse_request(const nlohmann::json& obj) {
    if (!obj.contains("method") || !obj["method"].is_string() || obj["method"].get<std::string>().empty()) {
        throw RpcError(-32600, "Invalid Request: missing method");
    }

    nlohmann::json params = obj.value("params", nlohmann::json::object());
    if (params.is_array()) {
        if (params.size() == 1 && params[0].is_object()) {
            params = params[0];
        } else {
            throw RpcError(-32602, "params must be an object");
        }
    }
    if (!params.is_object()) {
        throw RpcError(-32602, "params must be an object");
    }

    RpcRequest req;
    req.method = obj["method"].get<std::string>();
    req.params = params;
    if (obj.contains("id")) {
        req.id = obj["id"];
    }
    return req;
}

std::pair<std::string, ParsedUrl> parse_url(std::string_view url) {
    const std::string u = trim(url);
    if (u.empty()) {
        throw std::invalid_argument("empty gateway URL");
    }

    constexpr std::string_view kUnix = "unix://";
    if (u.starts_with(kUnix)) {
        const std::string path = u.substr(kUnix.size());
        if (path.empty()) {
            throw std::invalid_argument("unix:// URL missing path");
        }
        return {"unix", path};
    }

    constexpr std::string_view kTcp = "tcp://";
    if (u.starts_with(kTcp)) {
        const std::string rest = u.substr(kTcp.size());
        const auto colon = rest.rfind(':');
        if (colon == std::string::npos) {
            throw std::invalid_argument("tcp:// URL must be tcp://host:port");
        }
        const std::string host = rest.substr(0, colon);
        const std::string port_s = rest.substr(colon + 1);
        if (host.empty() || port_s.empty()) {
            throw std::invalid_argument("tcp:// URL must be tcp://host:port");
        }
        return {"tcp", std::make_tuple(host, static_cast<std::uint16_t>(std::stoi(port_s)))};
    }

    if (u.front() == '/') {
        return {"unix", u};
    }

    if (u.contains(':') && !u.starts_with("[")) {
        const auto colon = u.rfind(':');
        const std::string host = u.substr(0, colon);
        const std::string port_s = u.substr(colon + 1);
        return {"tcp", std::make_tuple(host, static_cast<std::uint16_t>(std::stoi(port_s)))};
    }

    throw std::invalid_argument("unsupported gateway URL: " + u);
}

std::string default_gateway_url() {
    if (auto env = getenv_string("STINK_GATEWAY_URL")) {
        return *env;
    }

    if (auto runtime = getenv_string("XDG_RUNTIME_DIR")) {
        return "unix://" + *runtime + "/stink-quoter-gateway.sock";
    }

    return "unix:///tmp/stink-quoter-gateway.sock";
}

}  // namespace stink::gateway
