#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace stink::gateway {

enum class WsOpcode : std::uint8_t {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
};

struct WsFrame {
    WsOpcode opcode{WsOpcode::Text};
    std::vector<std::uint8_t> payload;
    bool fin{true};
};

/** Build a client (masked) WebSocket frame. */
std::vector<std::uint8_t> ws_build_frame(WsOpcode opcode,
                                          const std::uint8_t* data,
                                          std::size_t len,
                                          bool fin = true);

inline std::vector<std::uint8_t> ws_build_text(const std::string& text) {
    return ws_build_frame(WsOpcode::Text,
                          reinterpret_cast<const std::uint8_t*>(text.data()),
                          text.size());
}

inline std::vector<std::uint8_t> ws_build_ping(const std::string& payload = {}) {
    return ws_build_frame(WsOpcode::Ping,
                          reinterpret_cast<const std::uint8_t*>(payload.data()),
                          payload.size());
}

inline std::vector<std::uint8_t> ws_build_pong(const std::uint8_t* data, std::size_t len) {
    return ws_build_frame(WsOpcode::Pong, data, len);
}

inline std::vector<std::uint8_t> ws_build_close(std::uint16_t code = 1000,
                                                const std::string& reason = "") {
    std::vector<std::uint8_t> payload;
    payload.push_back(static_cast<std::uint8_t>((code >> 8) & 0xFF));
    payload.push_back(static_cast<std::uint8_t>(code & 0xFF));
    payload.insert(payload.end(), reason.begin(), reason.end());
    return ws_build_frame(WsOpcode::Close, payload.data(), payload.size());
}

/**
 * Parse one or more frames from a receive buffer.
 * Returns consumed byte count; appends parsed frames to `out`.
 * Incomplete frames leave buffer unchanged (returns 0 consumed when waiting).
 */
std::size_t ws_parse_frames(const std::uint8_t* data,
                            std::size_t len,
                            std::vector<WsFrame>& out,
                            std::string& error);

/** Returns {HTTP request bytes, Sec-WebSocket-Key} for handshake validation. */
std::pair<std::string, std::string> ws_client_handshake(const std::string& host,
                                                        const std::string& path,
                                                        const std::string& user_agent =
                                                            "stink-quoter-gateway-cpp/0.1");

/** Validate server handshake response; throws on failure. */
void ws_validate_handshake_response(const std::string& response, const std::string& expected_key);

}  // namespace stink::gateway
