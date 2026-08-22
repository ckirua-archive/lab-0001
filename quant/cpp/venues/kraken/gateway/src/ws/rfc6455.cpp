#include "stink_gateway/ws_frame.hpp"

#include "stink_gateway/detail/crypto.hpp"

#include <openssl/rand.h>
#include <openssl/sha.h>

#include <cstring>

#include <random>
#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

std::uint32_t random_mask() {
    std::uint32_t mask = 0;
    if (RAND_bytes(reinterpret_cast<unsigned char*>(&mask), sizeof(mask)) != 1) {
        std::random_device rd;
        mask = rd();
    }
    return mask;
}

std::string sha1_base64(const std::string& data) {
    unsigned char hash[SHA_DIGEST_LENGTH];
    SHA1(reinterpret_cast<const unsigned char*>(data.data()), data.size(), hash);
    return detail::base64_encode(hash, SHA_DIGEST_LENGTH);
}

}  // namespace

std::vector<std::uint8_t> ws_build_frame(WsOpcode opcode,
                                         const std::uint8_t* data,
                                         std::size_t len,
                                         bool fin) {
    std::vector<std::uint8_t> frame;
    const std::uint8_t b0 = (fin ? 0x80 : 0x00) | (static_cast<std::uint8_t>(opcode) & 0x0F);
    frame.push_back(b0);

    const std::uint8_t mask_bit = 0x80;
    if (len < 126) {
        frame.push_back(static_cast<std::uint8_t>(len | mask_bit));
    } else if (len <= 0xFFFF) {
        frame.push_back(static_cast<std::uint8_t>(126 | mask_bit));
        frame.push_back(static_cast<std::uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<std::uint8_t>(len & 0xFF));
    } else {
        frame.push_back(static_cast<std::uint8_t>(127 | mask_bit));
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<std::uint8_t>((len >> (8 * i)) & 0xFF));
        }
    }

    // Mask key bytes must match wire order (big-endian layout of the u32).
    // XOR with native reinterpret_cast on LE machines previously garbled
    // every client frame → Kraken "Bad websocket message" / "Malformed request".
    const std::uint32_t mask = random_mask();
    const std::uint8_t mask_bytes[4] = {
        static_cast<std::uint8_t>((mask >> 24) & 0xFF),
        static_cast<std::uint8_t>((mask >> 16) & 0xFF),
        static_cast<std::uint8_t>((mask >> 8) & 0xFF),
        static_cast<std::uint8_t>(mask & 0xFF),
    };
    frame.insert(frame.end(), mask_bytes, mask_bytes + 4);
    for (std::size_t i = 0; i < len; ++i) {
        frame.push_back(data[i] ^ mask_bytes[i % 4]);
    }
    return frame;
}

std::size_t ws_parse_frames(const std::uint8_t* data,
                            std::size_t len,
                            std::vector<WsFrame>& out,
                            std::string& error) {
    std::size_t offset = 0;
    while (offset < len) {
        if (len - offset < 2) return offset;

        const bool fin = (data[offset] & 0x80) != 0;
        const auto opcode = static_cast<WsOpcode>(data[offset] & 0x0F);
        const bool masked = (data[offset + 1] & 0x80) != 0;
        std::uint64_t payload_len = data[offset + 1] & 0x7F;
        std::size_t header_len = 2;

        if (payload_len == 126) {
            if (len - offset < 4) return offset;
            payload_len = (static_cast<std::uint64_t>(data[offset + 2]) << 8) | data[offset + 3];
            header_len = 4;
        } else if (payload_len == 127) {
            if (len - offset < 10) return offset;
            payload_len = 0;
            for (int i = 0; i < 8; ++i) {
                payload_len = (payload_len << 8) | data[offset + 2 + i];
            }
            header_len = 10;
        }

        std::uint8_t mask_key[4] = {0, 0, 0, 0};
        if (masked) {
            if (len - offset < header_len + 4) return offset;
            std::memcpy(mask_key, data + offset + header_len, 4);
            header_len += 4;
        }

        if (len - offset < header_len + payload_len) return offset;

        WsFrame frame;
        frame.fin = fin;
        frame.opcode = opcode;
        frame.payload.resize(static_cast<std::size_t>(payload_len));
        const std::uint8_t* src = data + offset + header_len;
        for (std::size_t i = 0; i < payload_len; ++i) {
            frame.payload[i] = masked ? static_cast<std::uint8_t>(src[i] ^ mask_key[i % 4]) : src[i];
        }
        out.push_back(std::move(frame));

        offset += header_len + static_cast<std::size_t>(payload_len);
    }
    return offset;
}

std::pair<std::string, std::string> ws_client_handshake(const std::string& host,
                                                        const std::string& path,
                                                        const std::string& user_agent) {
    unsigned char rnd[16];
    if (RAND_bytes(rnd, sizeof(rnd)) != 1) {
        std::random_device rd;
        for (auto& b : rnd) b = static_cast<unsigned char>(rd());
    }
    const std::string key = detail::base64_encode(rnd, sizeof(rnd));

    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << host << "\r\n"
        << "Upgrade: websocket\r\n"
        << "Connection: Upgrade\r\n"
        << "Sec-WebSocket-Version: 13\r\n"
        << "Sec-WebSocket-Key: " << key << "\r\n"
        << "User-Agent: " << user_agent << "\r\n"
        << "\r\n";
    return {req.str(), key};
}

void ws_validate_handshake_response(const std::string& response, const std::string& expected_key) {
    if (response.find("101") == std::string::npos) {
        throw std::runtime_error("WebSocket handshake failed: " + response.substr(0, 200));
    }
    const std::string accept_seed = expected_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const std::string accept = sha1_base64(accept_seed);

    const std::string marker = "Sec-WebSocket-Accept:";
    const auto pos = response.find(marker);
    if (pos == std::string::npos) {
        throw std::runtime_error("WebSocket handshake missing Sec-WebSocket-Accept");
    }
    auto start = pos + marker.size();
    while (start < response.size() && (response[start] == ' ' || response[start] == '\t')) ++start;
    auto end = response.find("\r\n", start);
    const std::string got = response.substr(start, end - start);
    if (got != accept) {
        throw std::runtime_error("WebSocket handshake accept mismatch");
    }
}

}  // namespace stink::gateway
