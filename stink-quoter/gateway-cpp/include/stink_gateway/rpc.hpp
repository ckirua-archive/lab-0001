#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

namespace stink::gateway {

class RpcError : public std::runtime_error {
  public:
    RpcError(int code, std::string message, nlohmann::json data = nullptr);

    int code() const { return code_; }
    const std::string& message_str() const { return message_; }
    const nlohmann::json& data() const { return data_; }

  private:
    int code_;
    std::string message_;
    nlohmann::json data_;
};

struct RpcRequest {
    std::optional<nlohmann::json> id;
    std::string method;
    nlohmann::json params;
};

using ParsedUrl = std::variant<std::string, std::tuple<std::string, std::uint16_t>>;

std::string encode_request(std::string_view method, const nlohmann::json& params,
                           const nlohmann::json& req_id);
std::string encode_result(const nlohmann::json& req_id, const nlohmann::json& result);
std::string encode_error(const nlohmann::json& req_id, int code, std::string_view message,
                         const nlohmann::json& data = nullptr);
std::string encode_notification(std::string_view method, const nlohmann::json& params = {});

nlohmann::json parse_message(std::string_view raw);
RpcRequest parse_request(const nlohmann::json& obj);

std::pair<std::string, ParsedUrl> parse_url(std::string_view url);
std::string default_gateway_url();

}  // namespace stink::gateway
