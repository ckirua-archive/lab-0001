#include "ull/unix_rpc/rpc.hpp"

#include "ull/config.hpp"
#include "ull/env.hpp"

#include <sstream>

namespace ull {

RpcError::RpcError(int code, std::string message, nlohmann::json data)
    : std::runtime_error(message), code_(code), message_(std::move(message)), data_(std::move(data)) {}

std::string encode_request(std::string_view method, const nlohmann::json& params,
                           const nlohmann::json& req_id) {
  nlohmann::json msg = {{"jsonrpc", "2.0"}, {"id", req_id}, {"method", method}, {"params", params}};
  return msg.dump() + "\n";
}

std::string encode_result(const nlohmann::json& req_id, const nlohmann::json& result) {
  nlohmann::json msg = {{"jsonrpc", "2.0"}, {"id", req_id}, {"result", result}};
  return msg.dump() + "\n";
}

std::string encode_error(const nlohmann::json& req_id, int code, std::string_view message,
                         const nlohmann::json& data) {
  nlohmann::json err = {{"code", code}, {"message", message}};
  if (!data.is_null()) {
    err["data"] = data;
  }
  nlohmann::json msg = {{"jsonrpc", "2.0"}, {"id", req_id}, {"error", err}};
  return msg.dump() + "\n";
}

nlohmann::json parse_message(std::string_view raw) {
  auto obj = nlohmann::json::parse(raw);
  if (!obj.is_object()) {
    throw RpcError(-32600, "Invalid Request: not an object");
  }
  return obj;
}

RpcRequest parse_request(const nlohmann::json& obj) {
  if (!obj.contains("method") || !obj["method"].is_string() || obj["method"].get<std::string>().empty()) {
    throw RpcError(-32600, "Invalid Request: missing method");
  }
  RpcRequest req;
  req.method = obj["method"].get<std::string>();
  if (obj.contains("id")) {
    req.id = obj["id"];
  }
  nlohmann::json params = nlohmann::json::object();
  if (obj.contains("params") && !obj["params"].is_null()) {
    if (obj["params"].is_object()) {
      params = obj["params"];
    } else if (obj["params"].is_array() && obj["params"].size() == 1 && obj["params"][0].is_object()) {
      params = obj["params"][0];
    } else {
      throw RpcError(-32602, "params must be an object");
    }
  }
  req.params = std::move(params);
  return req;
}

std::pair<std::string, ParsedUrl> parse_url(std::string_view url) {
  std::string u(url);
  while (!u.empty() && (u.front() == ' ' || u.front() == '\t')) {
    u.erase(u.begin());
  }
  while (!u.empty() && (u.back() == ' ' || u.back() == '\t')) {
    u.pop_back();
  }
  if (u.empty()) {
    throw std::invalid_argument("empty gateway URL");
  }
  if (u.rfind("unix://", 0) == 0) {
    std::string path = u.substr(7);
    if (path.empty()) {
      throw std::invalid_argument("unix:// URL missing path");
    }
    return {"unix", path};
  }
  if (u.rfind("tcp://", 0) == 0) {
    std::string rest = u.substr(6);
    auto colon = rest.rfind(':');
    if (colon == std::string::npos) {
      throw std::invalid_argument("tcp:// URL must be tcp://host:port");
    }
    auto host = rest.substr(0, colon);
    auto port = static_cast<std::uint16_t>(std::stoi(rest.substr(colon + 1)));
    return {"tcp", std::make_tuple(host, port)};
  }
  if (u.front() == '/') {
    return {"unix", u};
  }
  throw std::invalid_argument("unsupported gateway URL: " + u);
}

std::string default_gateway_url() {
  return getenv_string(env_name("URL"), core_config().default_url);
}

}  // namespace ull
