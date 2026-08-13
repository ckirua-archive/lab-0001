#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

namespace stink::gateway::sbe {

inline constexpr std::uint16_t kSchemaId = 1;
inline constexpr std::uint16_t kSchemaVersion = 0;

inline constexpr std::uint16_t kTemplatePingReq = 1;
inline constexpr std::uint16_t kTemplatePingResp = 2;

inline constexpr std::size_t kMessageHeaderSize = 8;
inline constexpr std::size_t kPingReqBodySize = 8;
inline constexpr std::size_t kPingRespBodySize = 16;
inline constexpr std::size_t kPingReqSize = kMessageHeaderSize + kPingReqBodySize;
inline constexpr std::size_t kPingRespSize = kMessageHeaderSize + kPingRespBodySize;

struct PingReq {
    std::uint64_t timestamp_ns = 0;
};

struct PingResp {
    std::uint8_t ok = 0;
    std::uint64_t timestamp_ns = 0;
};

inline void write_u16_le(std::span<std::byte> buf, std::size_t off, std::uint16_t v) {
    buf[off] = static_cast<std::byte>(v & 0xFF);
    buf[off + 1] = static_cast<std::byte>((v >> 8) & 0xFF);
}

inline void write_u64_le(std::span<std::byte> buf, std::size_t off, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[off + static_cast<std::size_t>(i)] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
    }
}

inline std::uint16_t read_u16_le(std::span<const std::byte> buf, std::size_t off) {
    return static_cast<std::uint16_t>(static_cast<unsigned>(buf[off]) |
                                      (static_cast<unsigned>(buf[off + 1]) << 8));
}

inline std::uint64_t read_u64_le(std::span<const std::byte> buf, std::size_t off) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(static_cast<unsigned>(buf[off + static_cast<std::size_t>(i)]))
             << (8 * i);
    }
    return v;
}

inline void write_message_header(std::span<std::byte> buf, std::uint16_t block_length,
                                 std::uint16_t template_id) {
    if (buf.size() < kMessageHeaderSize) {
        throw std::runtime_error("buffer too small for SBE header");
    }
    write_u16_le(buf, 0, block_length);
    write_u16_le(buf, 2, template_id);
    write_u16_le(buf, 4, kSchemaId);
    write_u16_le(buf, 6, kSchemaVersion);
}

inline void encode_ping_req(std::span<std::byte> buf, const PingReq& req) {
    if (buf.size() < kPingReqSize) {
        throw std::runtime_error("buffer too small for PingReq");
    }
    write_message_header(buf, static_cast<std::uint16_t>(kPingReqBodySize), kTemplatePingReq);
    write_u64_le(buf, kMessageHeaderSize, req.timestamp_ns);
}

inline PingReq decode_ping_req(std::span<const std::byte> buf) {
    if (buf.size() < kPingReqSize) {
        throw std::runtime_error("buffer too small for PingReq");
    }
    if (read_u16_le(buf, 2) != kTemplatePingReq) {
        throw std::runtime_error("unexpected templateId for PingReq");
    }
    if (read_u16_le(buf, 4) != kSchemaId) {
        throw std::runtime_error("unexpected schemaId for PingReq");
    }
    PingReq req;
    req.timestamp_ns = read_u64_le(buf, kMessageHeaderSize);
    return req;
}

inline void encode_ping_resp(std::span<std::byte> buf, const PingResp& resp) {
    if (buf.size() < kPingRespSize) {
        throw std::runtime_error("buffer too small for PingResp");
    }
    write_message_header(buf, static_cast<std::uint16_t>(kPingRespBodySize), kTemplatePingResp);
    buf[kMessageHeaderSize] = static_cast<std::byte>(resp.ok);
    for (std::size_t i = 1; i < 8; ++i) {
        buf[kMessageHeaderSize + i] = std::byte{0};
    }
    write_u64_le(buf, kMessageHeaderSize + 8, resp.timestamp_ns);
}

inline PingResp decode_ping_resp(std::span<const std::byte> buf) {
    if (buf.size() < kPingRespSize) {
        throw std::runtime_error("buffer too small for PingResp");
    }
    if (read_u16_le(buf, 2) != kTemplatePingResp) {
        throw std::runtime_error("unexpected templateId for PingResp");
    }
    if (read_u16_le(buf, 4) != kSchemaId) {
        throw std::runtime_error("unexpected schemaId for PingResp");
    }
    PingResp resp;
    resp.ok = static_cast<std::uint8_t>(buf[kMessageHeaderSize]);
    resp.timestamp_ns = read_u64_le(buf, kMessageHeaderSize + 8);
    return resp;
}

}  // namespace stink::gateway::sbe
