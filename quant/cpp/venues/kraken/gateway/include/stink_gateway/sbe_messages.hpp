#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace stink::gateway::sbe {

inline constexpr std::uint16_t kSchemaId = 1;
inline constexpr std::uint16_t kSchemaVersion = 0;

inline constexpr std::uint16_t kTemplatePingReq = 1;
inline constexpr std::uint16_t kTemplatePingResp = 2;
inline constexpr std::uint16_t kTemplateFuturesOpenOrdersReq = 10;
inline constexpr std::uint16_t kTemplateFuturesOpenOrdersResp = 12;
inline constexpr std::uint16_t kTemplateSpotOpenOrdersReq = 20;
inline constexpr std::uint16_t kTemplateSpotOpenOrdersResp = 21;
inline constexpr std::uint16_t kTemplateSpotBalanceReq = 22;
inline constexpr std::uint16_t kTemplateSpotBalanceResp = 23;
inline constexpr std::uint16_t kTemplateFuturesFillsSinceReq = 30;
inline constexpr std::uint16_t kTemplateFuturesFillsSinceResp = 31;
inline constexpr std::uint16_t kTemplateSpotFillsSinceReq = 32;
inline constexpr std::uint16_t kTemplateSpotFillsSinceResp = 33;
inline constexpr std::uint16_t kTemplateFuturesSendOrderReq = 40;
inline constexpr std::uint16_t kTemplateFuturesSendOrderResp = 41;
inline constexpr std::uint16_t kTemplateErrorResp = 99;
inline constexpr std::uint16_t kTemplateMdTick = 50;

inline constexpr std::size_t kMessageHeaderSize = 8;
inline constexpr std::size_t kGroupHeaderSize = 4;  // blockLength + numInGroup

inline constexpr std::size_t kMaxOrders = 32;
inline constexpr std::size_t kMaxBalances = 64;
inline constexpr std::size_t kMaxFills = 32;

inline constexpr std::uint16_t kStatusOk = 0;
inline constexpr std::uint16_t kStatusTruncated = 1;
inline constexpr std::uint16_t kStatusError = 2;

// --- primitives ---

inline void write_u16_le(std::span<std::byte> buf, std::size_t off, std::uint16_t v) {
    buf[off] = static_cast<std::byte>(v & 0xFF);
    buf[off + 1] = static_cast<std::byte>((v >> 8) & 0xFF);
}

inline void write_u32_le(std::span<std::byte> buf, std::size_t off, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        buf[off + static_cast<std::size_t>(i)] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
    }
}

inline void write_i32_le(std::span<std::byte> buf, std::size_t off, std::int32_t v) {
    write_u32_le(buf, off, static_cast<std::uint32_t>(v));
}

inline void write_u64_le(std::span<std::byte> buf, std::size_t off, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[off + static_cast<std::size_t>(i)] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
    }
}

inline void write_f64_le(std::span<std::byte> buf, std::size_t off, double v) {
    std::uint64_t bits = 0;
    static_assert(sizeof(double) == 8);
    std::memcpy(&bits, &v, 8);
    write_u64_le(buf, off, bits);
}

inline void write_chars(std::span<std::byte> buf, std::size_t off, std::size_t len,
                        std::string_view s) {
    const std::size_t n = std::min(len, s.size());
    for (std::size_t i = 0; i < n; ++i) {
        buf[off + i] = static_cast<std::byte>(static_cast<unsigned char>(s[i]));
    }
    for (std::size_t i = n; i < len; ++i) {
        buf[off + i] = std::byte{0};
    }
}

inline std::uint16_t read_u16_le(std::span<const std::byte> buf, std::size_t off) {
    return static_cast<std::uint16_t>(static_cast<unsigned>(buf[off]) |
                                      (static_cast<unsigned>(buf[off + 1]) << 8));
}

inline std::uint32_t read_u32_le(std::span<const std::byte> buf, std::size_t off) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(static_cast<unsigned>(buf[off + static_cast<std::size_t>(i)]))
             << (8 * i);
    }
    return v;
}

inline std::int32_t read_i32_le(std::span<const std::byte> buf, std::size_t off) {
    return static_cast<std::int32_t>(read_u32_le(buf, off));
}

inline std::uint64_t read_u64_le(std::span<const std::byte> buf, std::size_t off) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(static_cast<unsigned>(buf[off + static_cast<std::size_t>(i)]))
             << (8 * i);
    }
    return v;
}

inline double read_f64_le(std::span<const std::byte> buf, std::size_t off) {
    const std::uint64_t bits = read_u64_le(buf, off);
    double v = 0;
    std::memcpy(&v, &bits, 8);
    return v;
}

inline std::string read_chars(std::span<const std::byte> buf, std::size_t off, std::size_t len) {
    std::string out;
    out.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
        const char c = static_cast<char>(buf[off + i]);
        if (c == '\0') break;
        out.push_back(c);
    }
    return out;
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

inline void check_header(std::span<const std::byte> buf, std::uint16_t expect_template) {
    if (buf.size() < kMessageHeaderSize) {
        throw std::runtime_error("buffer too small for SBE header");
    }
    if (read_u16_le(buf, 2) != expect_template) {
        throw std::runtime_error("unexpected templateId");
    }
    if (read_u16_le(buf, 4) != kSchemaId) {
        throw std::runtime_error("unexpected schemaId");
    }
}

inline std::uint16_t peek_template_id(std::span<const std::byte> buf) {
    if (buf.size() < kMessageHeaderSize) {
        throw std::runtime_error("buffer too small for SBE header");
    }
    return read_u16_le(buf, 2);
}

// --- shared row types ---

struct OrderRow {
    std::string order_id;
    std::string symbol;  // futures symbol or spot pair
    std::string side;
    double qty = 0;
    double price = 0;
    std::string cli_ord_id;
};

inline constexpr std::size_t kOrderRowSize = 64 + 32 + 8 + 8 + 8 + 64;  // 184

struct BalanceRow {
    std::string asset;
    double amount = 0;
};

inline constexpr std::size_t kBalanceRowSize = 16 + 8;  // 24

struct FillRow {
    std::int32_t seq = 0;
    std::string fill_id;
    std::string symbol;
    std::string side;
    double qty = 0;
    double price = 0;
};

inline constexpr std::size_t kFillRowSize = 4 + 4 + 64 + 32 + 8 + 8 + 8;  // 128

inline void encode_order_row(std::span<std::byte> buf, std::size_t off, const OrderRow& o) {
    write_chars(buf, off + 0, 64, o.order_id);
    write_chars(buf, off + 64, 32, o.symbol);
    write_chars(buf, off + 96, 8, o.side);
    write_f64_le(buf, off + 104, o.qty);
    write_f64_le(buf, off + 112, o.price);
    write_chars(buf, off + 120, 64, o.cli_ord_id);
}

inline OrderRow decode_order_row(std::span<const std::byte> buf, std::size_t off) {
    OrderRow o;
    o.order_id = read_chars(buf, off + 0, 64);
    o.symbol = read_chars(buf, off + 64, 32);
    o.side = read_chars(buf, off + 96, 8);
    o.qty = read_f64_le(buf, off + 104);
    o.price = read_f64_le(buf, off + 112);
    o.cli_ord_id = read_chars(buf, off + 120, 64);
    return o;
}

inline void encode_balance_row(std::span<std::byte> buf, std::size_t off, const BalanceRow& b) {
    write_chars(buf, off + 0, 16, b.asset);
    write_f64_le(buf, off + 16, b.amount);
}

inline BalanceRow decode_balance_row(std::span<const std::byte> buf, std::size_t off) {
    BalanceRow b;
    b.asset = read_chars(buf, off + 0, 16);
    b.amount = read_f64_le(buf, off + 16);
    return b;
}

inline void encode_fill_row(std::span<std::byte> buf, std::size_t off, const FillRow& f) {
    write_i32_le(buf, off + 0, f.seq);
    for (std::size_t i = 4; i < 8; ++i) buf[off + i] = std::byte{0};
    write_chars(buf, off + 8, 64, f.fill_id);
    write_chars(buf, off + 72, 32, f.symbol);
    write_chars(buf, off + 104, 8, f.side);
    write_f64_le(buf, off + 112, f.qty);
    write_f64_le(buf, off + 120, f.price);
}

inline FillRow decode_fill_row(std::span<const std::byte> buf, std::size_t off) {
    FillRow f;
    f.seq = read_i32_le(buf, off + 0);
    f.fill_id = read_chars(buf, off + 8, 64);
    f.symbol = read_chars(buf, off + 72, 32);
    f.side = read_chars(buf, off + 104, 8);
    f.qty = read_f64_le(buf, off + 112);
    f.price = read_f64_le(buf, off + 120);
    return f;
}

// --- Ping (corrId + timestamp) ---

struct PingReq {
    std::uint64_t corr_id = 0;
    std::uint64_t timestamp_ns = 0;
};

struct PingResp {
    std::uint64_t corr_id = 0;
    std::uint8_t ok = 0;
    std::uint64_t timestamp_ns = 0;
};

inline constexpr std::size_t kPingReqBodySize = 16;
inline constexpr std::size_t kPingRespBodySize = 24;
inline constexpr std::size_t kPingReqSize = kMessageHeaderSize + kPingReqBodySize;
inline constexpr std::size_t kPingRespSize = kMessageHeaderSize + kPingRespBodySize;

inline void encode_ping_req(std::span<std::byte> buf, const PingReq& req) {
    if (buf.size() < kPingReqSize) throw std::runtime_error("buffer too small for PingReq");
    write_message_header(buf, static_cast<std::uint16_t>(kPingReqBodySize), kTemplatePingReq);
    write_u64_le(buf, kMessageHeaderSize, req.corr_id);
    write_u64_le(buf, kMessageHeaderSize + 8, req.timestamp_ns);
}

inline PingReq decode_ping_req(std::span<const std::byte> buf) {
    check_header(buf, kTemplatePingReq);
    if (buf.size() < kPingReqSize) throw std::runtime_error("buffer too small for PingReq");
    PingReq req;
    req.corr_id = read_u64_le(buf, kMessageHeaderSize);
    req.timestamp_ns = read_u64_le(buf, kMessageHeaderSize + 8);
    return req;
}

inline void encode_ping_resp(std::span<std::byte> buf, const PingResp& resp) {
    if (buf.size() < kPingRespSize) throw std::runtime_error("buffer too small for PingResp");
    write_message_header(buf, static_cast<std::uint16_t>(kPingRespBodySize), kTemplatePingResp);
    write_u64_le(buf, kMessageHeaderSize, resp.corr_id);
    buf[kMessageHeaderSize + 8] = static_cast<std::byte>(resp.ok);
    for (std::size_t i = 1; i < 8; ++i) buf[kMessageHeaderSize + 8 + i] = std::byte{0};
    write_u64_le(buf, kMessageHeaderSize + 16, resp.timestamp_ns);
}

inline PingResp decode_ping_resp(std::span<const std::byte> buf) {
    check_header(buf, kTemplatePingResp);
    if (buf.size() < kPingRespSize) throw std::runtime_error("buffer too small for PingResp");
    PingResp resp;
    resp.corr_id = read_u64_le(buf, kMessageHeaderSize);
    resp.ok = static_cast<std::uint8_t>(buf[kMessageHeaderSize + 8]);
    resp.timestamp_ns = read_u64_le(buf, kMessageHeaderSize + 16);
    return resp;
}

// --- Empty corr-only requests ---

struct CorrReq {
    std::uint64_t corr_id = 0;
};

inline constexpr std::size_t kCorrReqBodySize = 8;
inline constexpr std::size_t kCorrReqSize = kMessageHeaderSize + kCorrReqBodySize;

inline void encode_corr_req(std::span<std::byte> buf, std::uint16_t template_id, const CorrReq& req) {
    if (buf.size() < kCorrReqSize) throw std::runtime_error("buffer too small for CorrReq");
    write_message_header(buf, static_cast<std::uint16_t>(kCorrReqBodySize), template_id);
    write_u64_le(buf, kMessageHeaderSize, req.corr_id);
}

inline CorrReq decode_corr_req(std::span<const std::byte> buf, std::uint16_t expect_template) {
    check_header(buf, expect_template);
    if (buf.size() < kCorrReqSize) throw std::runtime_error("buffer too small for CorrReq");
    return CorrReq{read_u64_le(buf, kMessageHeaderSize)};
}

using FuturesOpenOrdersReq = CorrReq;
using SpotOpenOrdersReq = CorrReq;
using SpotBalanceReq = CorrReq;

inline void encode_futures_open_orders_req(std::span<std::byte> buf, const FuturesOpenOrdersReq& r) {
    encode_corr_req(buf, kTemplateFuturesOpenOrdersReq, r);
}
inline FuturesOpenOrdersReq decode_futures_open_orders_req(std::span<const std::byte> buf) {
    return decode_corr_req(buf, kTemplateFuturesOpenOrdersReq);
}
inline void encode_spot_open_orders_req(std::span<std::byte> buf, const SpotOpenOrdersReq& r) {
    encode_corr_req(buf, kTemplateSpotOpenOrdersReq, r);
}
inline SpotOpenOrdersReq decode_spot_open_orders_req(std::span<const std::byte> buf) {
    return decode_corr_req(buf, kTemplateSpotOpenOrdersReq);
}
inline void encode_spot_balance_req(std::span<std::byte> buf, const SpotBalanceReq& r) {
    encode_corr_req(buf, kTemplateSpotBalanceReq, r);
}
inline SpotBalanceReq decode_spot_balance_req(std::span<const std::byte> buf) {
    return decode_corr_req(buf, kTemplateSpotBalanceReq);
}

// --- Open-orders style responses ---

struct OpenOrdersResp {
    std::uint64_t corr_id = 0;
    std::uint16_t status = kStatusOk;
    bool truncated = false;
    std::vector<OrderRow> orders;
};

inline constexpr std::size_t kOpenOrdersRespFixedBody = 8 + 2 + 1 + 5;  // 16

inline std::size_t open_orders_resp_size(std::size_t n_orders) {
    return kMessageHeaderSize + kOpenOrdersRespFixedBody + kGroupHeaderSize + n_orders * kOrderRowSize;
}

inline std::size_t encode_open_orders_resp(std::span<std::byte> buf, std::uint16_t template_id,
                                           const OpenOrdersResp& resp) {
    const bool trunc = resp.truncated || resp.orders.size() > kMaxOrders;
    const std::size_t n = std::min(resp.orders.size(), kMaxOrders);
    const std::size_t need = open_orders_resp_size(n);
    if (buf.size() < need) throw std::runtime_error("buffer too small for OpenOrdersResp");
    write_message_header(buf, static_cast<std::uint16_t>(kOpenOrdersRespFixedBody), template_id);
    std::size_t off = kMessageHeaderSize;
    write_u64_le(buf, off, resp.corr_id);
    off += 8;
    write_u16_le(buf, off, trunc ? kStatusTruncated : resp.status);
    off += 2;
    buf[off++] = static_cast<std::byte>(trunc ? 1 : 0);
    for (int i = 0; i < 5; ++i) buf[off++] = std::byte{0};
    write_u16_le(buf, off, static_cast<std::uint16_t>(kOrderRowSize));
    write_u16_le(buf, off + 2, static_cast<std::uint16_t>(n));
    off += kGroupHeaderSize;
    for (std::size_t i = 0; i < n; ++i) {
        encode_order_row(buf, off, resp.orders[i]);
        off += kOrderRowSize;
    }
    return off;
}

inline OpenOrdersResp decode_open_orders_resp(std::span<const std::byte> buf,
                                              std::uint16_t expect_template) {
    check_header(buf, expect_template);
    if (buf.size() < kMessageHeaderSize + kOpenOrdersRespFixedBody + kGroupHeaderSize) {
        throw std::runtime_error("buffer too small for OpenOrdersResp");
    }
    OpenOrdersResp resp;
    std::size_t off = kMessageHeaderSize;
    resp.corr_id = read_u64_le(buf, off);
    off += 8;
    resp.status = read_u16_le(buf, off);
    off += 2;
    resp.truncated = static_cast<unsigned>(buf[off]) != 0;
    off += 1 + 5;
    const std::uint16_t row_bl = read_u16_le(buf, off);
    const std::uint16_t n = read_u16_le(buf, off + 2);
    off += kGroupHeaderSize;
    if (row_bl != kOrderRowSize) throw std::runtime_error("unexpected order row blockLength");
    if (buf.size() < off + static_cast<std::size_t>(n) * kOrderRowSize) {
        throw std::runtime_error("buffer too small for order group");
    }
    resp.orders.reserve(n);
    for (std::uint16_t i = 0; i < n; ++i) {
        resp.orders.push_back(decode_order_row(buf, off));
        off += kOrderRowSize;
    }
    return resp;
}

using FuturesOpenOrdersResp = OpenOrdersResp;
using SpotOpenOrdersResp = OpenOrdersResp;

inline std::size_t encode_futures_open_orders_resp(std::span<std::byte> buf,
                                                   const FuturesOpenOrdersResp& r) {
    return encode_open_orders_resp(buf, kTemplateFuturesOpenOrdersResp, r);
}
inline FuturesOpenOrdersResp decode_futures_open_orders_resp(std::span<const std::byte> buf) {
    return decode_open_orders_resp(buf, kTemplateFuturesOpenOrdersResp);
}
inline std::size_t encode_spot_open_orders_resp(std::span<std::byte> buf,
                                                const SpotOpenOrdersResp& r) {
    return encode_open_orders_resp(buf, kTemplateSpotOpenOrdersResp, r);
}
inline SpotOpenOrdersResp decode_spot_open_orders_resp(std::span<const std::byte> buf) {
    return decode_open_orders_resp(buf, kTemplateSpotOpenOrdersResp);
}

// --- Spot balance ---

struct SpotBalanceResp {
    std::uint64_t corr_id = 0;
    std::uint16_t status = kStatusOk;
    bool truncated = false;
    std::vector<BalanceRow> balances;
};

inline constexpr std::size_t kSpotBalanceRespFixedBody = 16;

inline std::size_t spot_balance_resp_size(std::size_t n) {
    return kMessageHeaderSize + kSpotBalanceRespFixedBody + kGroupHeaderSize + n * kBalanceRowSize;
}

inline std::size_t encode_spot_balance_resp(std::span<std::byte> buf, const SpotBalanceResp& resp) {
    const bool trunc = resp.truncated || resp.balances.size() > kMaxBalances;
    const std::size_t n = std::min(resp.balances.size(), kMaxBalances);
    const std::size_t need = spot_balance_resp_size(n);
    if (buf.size() < need) throw std::runtime_error("buffer too small for SpotBalanceResp");
    write_message_header(buf, static_cast<std::uint16_t>(kSpotBalanceRespFixedBody),
                         kTemplateSpotBalanceResp);
    std::size_t off = kMessageHeaderSize;
    write_u64_le(buf, off, resp.corr_id);
    off += 8;
    write_u16_le(buf, off, trunc ? kStatusTruncated : resp.status);
    off += 2;
    buf[off++] = static_cast<std::byte>(trunc ? 1 : 0);
    for (int i = 0; i < 5; ++i) buf[off++] = std::byte{0};
    write_u16_le(buf, off, static_cast<std::uint16_t>(kBalanceRowSize));
    write_u16_le(buf, off + 2, static_cast<std::uint16_t>(n));
    off += kGroupHeaderSize;
    for (std::size_t i = 0; i < n; ++i) {
        encode_balance_row(buf, off, resp.balances[i]);
        off += kBalanceRowSize;
    }
    return off;
}

inline SpotBalanceResp decode_spot_balance_resp(std::span<const std::byte> buf) {
    check_header(buf, kTemplateSpotBalanceResp);
    if (buf.size() < kMessageHeaderSize + kSpotBalanceRespFixedBody + kGroupHeaderSize) {
        throw std::runtime_error("buffer too small for SpotBalanceResp");
    }
    SpotBalanceResp resp;
    std::size_t off = kMessageHeaderSize;
    resp.corr_id = read_u64_le(buf, off);
    off += 8;
    resp.status = read_u16_le(buf, off);
    off += 2;
    resp.truncated = static_cast<unsigned>(buf[off]) != 0;
    off += 1 + 5;
    const std::uint16_t row_bl = read_u16_le(buf, off);
    const std::uint16_t n = read_u16_le(buf, off + 2);
    off += kGroupHeaderSize;
    if (row_bl != kBalanceRowSize) throw std::runtime_error("unexpected balance row blockLength");
    if (buf.size() < off + static_cast<std::size_t>(n) * kBalanceRowSize) {
        throw std::runtime_error("buffer too small for balance group");
    }
    resp.balances.reserve(n);
    for (std::uint16_t i = 0; i < n; ++i) {
        resp.balances.push_back(decode_balance_row(buf, off));
        off += kBalanceRowSize;
    }
    return resp;
}

// --- Fills since ---

struct FillsSinceReq {
    std::uint64_t corr_id = 0;
    std::int32_t cursor = 0;
};

inline constexpr std::size_t kFillsSinceReqBodySize = 16;
inline constexpr std::size_t kFillsSinceReqSize = kMessageHeaderSize + kFillsSinceReqBodySize;

inline void encode_fills_since_req(std::span<std::byte> buf, std::uint16_t template_id,
                                   const FillsSinceReq& req) {
    if (buf.size() < kFillsSinceReqSize) throw std::runtime_error("buffer too small for FillsSinceReq");
    write_message_header(buf, static_cast<std::uint16_t>(kFillsSinceReqBodySize), template_id);
    write_u64_le(buf, kMessageHeaderSize, req.corr_id);
    write_i32_le(buf, kMessageHeaderSize + 8, req.cursor);
    for (std::size_t i = 0; i < 4; ++i) buf[kMessageHeaderSize + 12 + i] = std::byte{0};
}

inline FillsSinceReq decode_fills_since_req(std::span<const std::byte> buf,
                                            std::uint16_t expect_template) {
    check_header(buf, expect_template);
    if (buf.size() < kFillsSinceReqSize) throw std::runtime_error("buffer too small for FillsSinceReq");
    FillsSinceReq req;
    req.corr_id = read_u64_le(buf, kMessageHeaderSize);
    req.cursor = read_i32_le(buf, kMessageHeaderSize + 8);
    return req;
}

using FuturesFillsSinceReq = FillsSinceReq;
using SpotFillsSinceReq = FillsSinceReq;

inline void encode_futures_fills_since_req(std::span<std::byte> buf, const FuturesFillsSinceReq& r) {
    encode_fills_since_req(buf, kTemplateFuturesFillsSinceReq, r);
}
inline FuturesFillsSinceReq decode_futures_fills_since_req(std::span<const std::byte> buf) {
    return decode_fills_since_req(buf, kTemplateFuturesFillsSinceReq);
}
inline void encode_spot_fills_since_req(std::span<std::byte> buf, const SpotFillsSinceReq& r) {
    encode_fills_since_req(buf, kTemplateSpotFillsSinceReq, r);
}
inline SpotFillsSinceReq decode_spot_fills_since_req(std::span<const std::byte> buf) {
    return decode_fills_since_req(buf, kTemplateSpotFillsSinceReq);
}

struct FillsSinceResp {
    std::uint64_t corr_id = 0;
    std::uint16_t status = kStatusOk;
    bool truncated = false;
    std::int32_t cursor = 0;
    std::vector<FillRow> fills;
};

inline constexpr std::size_t kFillsSinceRespFixedBody = 16;

inline std::size_t fills_since_resp_size(std::size_t n) {
    return kMessageHeaderSize + kFillsSinceRespFixedBody + kGroupHeaderSize + n * kFillRowSize;
}

inline std::size_t encode_fills_since_resp(std::span<std::byte> buf, std::uint16_t template_id,
                                           const FillsSinceResp& resp) {
    const bool trunc = resp.truncated || resp.fills.size() > kMaxFills;
    const std::size_t n = std::min(resp.fills.size(), kMaxFills);
    const std::size_t need = fills_since_resp_size(n);
    if (buf.size() < need) throw std::runtime_error("buffer too small for FillsSinceResp");
    write_message_header(buf, static_cast<std::uint16_t>(kFillsSinceRespFixedBody), template_id);
    std::size_t off = kMessageHeaderSize;
    write_u64_le(buf, off, resp.corr_id);
    off += 8;
    write_u16_le(buf, off, trunc ? kStatusTruncated : resp.status);
    off += 2;
    buf[off++] = static_cast<std::byte>(trunc ? 1 : 0);
    buf[off++] = std::byte{0};
    write_i32_le(buf, off, resp.cursor);
    off += 4;
    write_u16_le(buf, off, static_cast<std::uint16_t>(kFillRowSize));
    write_u16_le(buf, off + 2, static_cast<std::uint16_t>(n));
    off += kGroupHeaderSize;
    for (std::size_t i = 0; i < n; ++i) {
        encode_fill_row(buf, off, resp.fills[i]);
        off += kFillRowSize;
    }
    return off;
}

inline FillsSinceResp decode_fills_since_resp(std::span<const std::byte> buf,
                                              std::uint16_t expect_template) {
    check_header(buf, expect_template);
    if (buf.size() < kMessageHeaderSize + kFillsSinceRespFixedBody + kGroupHeaderSize) {
        throw std::runtime_error("buffer too small for FillsSinceResp");
    }
    FillsSinceResp resp;
    std::size_t off = kMessageHeaderSize;
    resp.corr_id = read_u64_le(buf, off);
    off += 8;
    resp.status = read_u16_le(buf, off);
    off += 2;
    resp.truncated = static_cast<unsigned>(buf[off]) != 0;
    off += 2;
    resp.cursor = read_i32_le(buf, off);
    off += 4;
    const std::uint16_t row_bl = read_u16_le(buf, off);
    const std::uint16_t n = read_u16_le(buf, off + 2);
    off += kGroupHeaderSize;
    if (row_bl != kFillRowSize) throw std::runtime_error("unexpected fill row blockLength");
    if (buf.size() < off + static_cast<std::size_t>(n) * kFillRowSize) {
        throw std::runtime_error("buffer too small for fill group");
    }
    resp.fills.reserve(n);
    for (std::uint16_t i = 0; i < n; ++i) {
        resp.fills.push_back(decode_fill_row(buf, off));
        off += kFillRowSize;
    }
    return resp;
}

using FuturesFillsSinceResp = FillsSinceResp;
using SpotFillsSinceResp = FillsSinceResp;

inline std::size_t encode_futures_fills_since_resp(std::span<std::byte> buf,
                                                   const FuturesFillsSinceResp& r) {
    return encode_fills_since_resp(buf, kTemplateFuturesFillsSinceResp, r);
}
inline FuturesFillsSinceResp decode_futures_fills_since_resp(std::span<const std::byte> buf) {
    return decode_fills_since_resp(buf, kTemplateFuturesFillsSinceResp);
}
inline std::size_t encode_spot_fills_since_resp(std::span<std::byte> buf,
                                                const SpotFillsSinceResp& r) {
    return encode_fills_since_resp(buf, kTemplateSpotFillsSinceResp, r);
}
inline SpotFillsSinceResp decode_spot_fills_since_resp(std::span<const std::byte> buf) {
    return decode_fills_since_resp(buf, kTemplateSpotFillsSinceResp);
}

// --- Futures send_order stubs ---

struct FuturesSendOrderReq {
    std::uint64_t corr_id = 0;
    std::string symbol;
    std::string side;
    std::string order_type;
    double qty = 0;
    double price = 0;
    std::string cli_ord_id;
};

inline constexpr std::size_t kFuturesSendOrderReqBodySize = 8 + 32 + 8 + 16 + 8 + 8 + 64;  // 144
inline constexpr std::size_t kFuturesSendOrderReqSize =
    kMessageHeaderSize + kFuturesSendOrderReqBodySize;

inline void encode_futures_send_order_req(std::span<std::byte> buf, const FuturesSendOrderReq& req) {
    if (buf.size() < kFuturesSendOrderReqSize) {
        throw std::runtime_error("buffer too small for FuturesSendOrderReq");
    }
    write_message_header(buf, static_cast<std::uint16_t>(kFuturesSendOrderReqBodySize),
                         kTemplateFuturesSendOrderReq);
    std::size_t off = kMessageHeaderSize;
    write_u64_le(buf, off, req.corr_id);
    off += 8;
    write_chars(buf, off, 32, req.symbol);
    off += 32;
    write_chars(buf, off, 8, req.side);
    off += 8;
    write_chars(buf, off, 16, req.order_type);
    off += 16;
    write_f64_le(buf, off, req.qty);
    off += 8;
    write_f64_le(buf, off, req.price);
    off += 8;
    write_chars(buf, off, 64, req.cli_ord_id);
}

inline FuturesSendOrderReq decode_futures_send_order_req(std::span<const std::byte> buf) {
    check_header(buf, kTemplateFuturesSendOrderReq);
    if (buf.size() < kFuturesSendOrderReqSize) {
        throw std::runtime_error("buffer too small for FuturesSendOrderReq");
    }
    FuturesSendOrderReq req;
    std::size_t off = kMessageHeaderSize;
    req.corr_id = read_u64_le(buf, off);
    off += 8;
    req.symbol = read_chars(buf, off, 32);
    off += 32;
    req.side = read_chars(buf, off, 8);
    off += 8;
    req.order_type = read_chars(buf, off, 16);
    off += 16;
    req.qty = read_f64_le(buf, off);
    off += 8;
    req.price = read_f64_le(buf, off);
    off += 8;
    req.cli_ord_id = read_chars(buf, off, 64);
    return req;
}

struct FuturesSendOrderResp {
    std::uint64_t corr_id = 0;
    std::uint16_t status = kStatusOk;
    std::string order_id;
    std::string cli_ord_id;
};

inline constexpr std::size_t kFuturesSendOrderRespBodySize = 8 + 2 + 6 + 64 + 64;  // 144
inline constexpr std::size_t kFuturesSendOrderRespSize =
    kMessageHeaderSize + kFuturesSendOrderRespBodySize;

inline void encode_futures_send_order_resp(std::span<std::byte> buf,
                                           const FuturesSendOrderResp& resp) {
    if (buf.size() < kFuturesSendOrderRespSize) {
        throw std::runtime_error("buffer too small for FuturesSendOrderResp");
    }
    write_message_header(buf, static_cast<std::uint16_t>(kFuturesSendOrderRespBodySize),
                         kTemplateFuturesSendOrderResp);
    std::size_t off = kMessageHeaderSize;
    write_u64_le(buf, off, resp.corr_id);
    off += 8;
    write_u16_le(buf, off, resp.status);
    off += 2;
    for (int i = 0; i < 6; ++i) buf[off++] = std::byte{0};
    write_chars(buf, off, 64, resp.order_id);
    off += 64;
    write_chars(buf, off, 64, resp.cli_ord_id);
}

inline FuturesSendOrderResp decode_futures_send_order_resp(std::span<const std::byte> buf) {
    check_header(buf, kTemplateFuturesSendOrderResp);
    if (buf.size() < kFuturesSendOrderRespSize) {
        throw std::runtime_error("buffer too small for FuturesSendOrderResp");
    }
    FuturesSendOrderResp resp;
    std::size_t off = kMessageHeaderSize;
    resp.corr_id = read_u64_le(buf, off);
    off += 8;
    resp.status = read_u16_le(buf, off);
    off += 2 + 6;
    resp.order_id = read_chars(buf, off, 64);
    off += 64;
    resp.cli_ord_id = read_chars(buf, off, 64);
    return resp;
}

// --- Error ---

struct ErrorResp {
    std::uint64_t corr_id = 0;
    std::int32_t code = 0;
    std::string message;
};

inline constexpr std::size_t kErrorRespBodySize = 8 + 4 + 4 + 64;
inline constexpr std::size_t kErrorRespSize = kMessageHeaderSize + kErrorRespBodySize;

inline void encode_error_resp(std::span<std::byte> buf, const ErrorResp& resp) {
    if (buf.size() < kErrorRespSize) throw std::runtime_error("buffer too small for ErrorResp");
    write_message_header(buf, static_cast<std::uint16_t>(kErrorRespBodySize), kTemplateErrorResp);
    write_u64_le(buf, kMessageHeaderSize, resp.corr_id);
    write_i32_le(buf, kMessageHeaderSize + 8, resp.code);
    for (std::size_t i = 0; i < 4; ++i) buf[kMessageHeaderSize + 12 + i] = std::byte{0};
    write_chars(buf, kMessageHeaderSize + 16, 64, resp.message);
}

inline ErrorResp decode_error_resp(std::span<const std::byte> buf) {
    check_header(buf, kTemplateErrorResp);
    if (buf.size() < kErrorRespSize) throw std::runtime_error("buffer too small for ErrorResp");
    ErrorResp resp;
    resp.corr_id = read_u64_le(buf, kMessageHeaderSize);
    resp.code = read_i32_le(buf, kMessageHeaderSize + 8);
    resp.message = read_chars(buf, kMessageHeaderSize + 16, 64);
    return resp;
}

// --- Public MD tick ---

struct MdTickMsg {
    std::string venue;
    std::string symbol;
    double bid = 0;
    double ask = 0;
    double mid = 0;
    std::uint64_t ts_ns = 0;
};

inline constexpr std::size_t kMdTickBodySize = 8 + 32 + 8 + 8 + 8 + 8;  // 72
inline constexpr std::size_t kMdTickSize = kMessageHeaderSize + kMdTickBodySize;

inline void encode_md_tick(std::span<std::byte> buf, const MdTickMsg& tick) {
    if (buf.size() < kMdTickSize) throw std::runtime_error("buffer too small for MdTick");
    write_message_header(buf, static_cast<std::uint16_t>(kMdTickBodySize), kTemplateMdTick);
    std::size_t off = kMessageHeaderSize;
    write_chars(buf, off, 8, tick.venue);
    off += 8;
    write_chars(buf, off, 32, tick.symbol);
    off += 32;
    write_f64_le(buf, off, tick.bid);
    off += 8;
    write_f64_le(buf, off, tick.ask);
    off += 8;
    write_f64_le(buf, off, tick.mid);
    off += 8;
    write_u64_le(buf, off, tick.ts_ns);
}

inline MdTickMsg decode_md_tick(std::span<const std::byte> buf) {
    check_header(buf, kTemplateMdTick);
    if (buf.size() < kMdTickSize) throw std::runtime_error("buffer too small for MdTick");
    MdTickMsg tick;
    std::size_t off = kMessageHeaderSize;
    tick.venue = read_chars(buf, off, 8);
    off += 8;
    tick.symbol = read_chars(buf, off, 32);
    off += 32;
    tick.bid = read_f64_le(buf, off);
    off += 8;
    tick.ask = read_f64_le(buf, off);
    off += 8;
    tick.mid = read_f64_le(buf, off);
    off += 8;
    tick.ts_ns = read_u64_le(buf, off);
    return tick;
}

}  // namespace stink::gateway::sbe
