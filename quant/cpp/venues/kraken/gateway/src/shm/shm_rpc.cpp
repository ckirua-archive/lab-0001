#include "stink_gateway/shm_rpc.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/metrics.hpp"
#include "stink_gateway/rpc.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace stink::gateway {
namespace {

std::string json_str(const nlohmann::json& j, const char* key) {
    if (!j.contains(key) || j[key].is_null()) return {};
    if (j[key].is_string()) return j[key].get<std::string>();
    return j[key].dump();
}

double json_num(const nlohmann::json& j, const char* key) {
    if (!j.contains(key) || j[key].is_null()) return 0.0;
    if (j[key].is_number()) return j[key].get<double>();
    if (j[key].is_string()) {
        try {
            return std::stod(j[key].get<std::string>());
        } catch (...) {
            return 0.0;
        }
    }
    return 0.0;
}

sbe::OrderRow order_from_futures_json(const nlohmann::json& row) {
    sbe::OrderRow o;
    o.order_id = json_str(row, "order_id");
    if (o.order_id.empty()) o.order_id = json_str(row, "orderId");
    o.symbol = json_str(row, "symbol");
    o.side = json_str(row, "side");
    o.qty = json_num(row, "qty");
    if (o.qty == 0.0) o.qty = json_num(row, "size");
    if (o.qty == 0.0) o.qty = json_num(row, "filledSize") == 0.0 ? json_num(row, "unfilledSize")
                                                                   : json_num(row, "size");
    o.price = json_num(row, "limitPrice");
    if (o.price == 0.0) o.price = json_num(row, "price");
    o.cli_ord_id = json_str(row, "cliOrdId");
    if (o.cli_ord_id.empty()) o.cli_ord_id = json_str(row, "cli_ord_id");
    return o;
}

sbe::OrderRow order_from_spot_json(const std::string& oid, const nlohmann::json& row) {
    sbe::OrderRow o;
    o.order_id = oid;
    if (o.order_id.empty()) o.order_id = json_str(row, "txid");
    o.symbol = json_str(row, "pair");
    if (o.symbol.empty()) o.symbol = json_str(row, "descr.pair");
    if (row.contains("descr") && row["descr"].is_object()) {
        if (o.symbol.empty()) o.symbol = json_str(row["descr"], "pair");
        if (o.side.empty()) o.side = json_str(row["descr"], "type");
        if (o.price == 0.0) o.price = json_num(row["descr"], "price");
    }
    if (o.side.empty()) o.side = json_str(row, "type");
    if (o.side.empty()) o.side = json_str(row, "side");
    o.qty = json_num(row, "vol");
    if (o.qty == 0.0) o.qty = json_num(row, "qty");
    if (o.price == 0.0) o.price = json_num(row, "price");
    o.cli_ord_id = json_str(row, "cl_ord_id");
    if (o.cli_ord_id.empty()) o.cli_ord_id = json_str(row, "userref");
    return o;
}

sbe::FillRow fill_from_json(const nlohmann::json& row) {
    sbe::FillRow f;
    f.seq = row.value("seq", 0);
    f.fill_id = json_str(row, "fill_id");
    if (f.fill_id.empty()) f.fill_id = json_str(row, "trade_id");
    if (f.fill_id.empty()) f.fill_id = json_str(row, "ordertxid");
    f.symbol = json_str(row, "symbol");
    if (f.symbol.empty()) f.symbol = json_str(row, "pair");
    f.side = json_str(row, "side");
    if (f.side.empty()) f.side = json_str(row, "type");
    f.qty = json_num(row, "qty");
    if (f.qty == 0.0) f.qty = json_num(row, "size");
    if (f.qty == 0.0) f.qty = json_num(row, "vol");
    f.price = json_num(row, "price");
    return f;
}

void publish_error(SpscRing& resp, std::uint64_t corr, int code, std::string_view msg) {
    alignas(8) std::byte buf[sbe::kErrorRespSize];
    sbe::encode_error_resp(buf, sbe::ErrorResp{corr, code, std::string(msg)});
    for (int i = 0; i < 1000; ++i) {
        if (resp.try_publish(std::span<const std::byte>(buf, sbe::kErrorRespSize))) return;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    log_warn("shm resp ring full while publishing error");
}

std::uint64_t corr_id_of_msg(std::span<const std::byte> msg) {
    if (msg.size() < sbe::kMessageHeaderSize + 8) return 0;
    return sbe::read_u64_le(msg, sbe::kMessageHeaderSize);
}

}  // namespace

ShmRpcConfig shm_rpc_config_from_env() {
    ShmRpcConfig cfg;
    cfg.req_name = getenv_gw("SHM_REQ", "kraken_gateway_req");
    cfg.resp_name = getenv_gw("SHM_RESP", "kraken_gateway_resp");
    cfg.slot_count = static_cast<std::uint32_t>(getenv_gw_int("SHM_SLOTS", 64));
    cfg.slot_size = static_cast<std::uint32_t>(getenv_gw_int("SHM_SLOT_SIZE", 8192));
    return cfg;
}

ShmRpcServer::ShmRpcServer(GatewayHandlers& handlers, ShmRpcConfig cfg)
    : handlers_(handlers), cfg_(std::move(cfg)) {}

ShmRpcServer::~ShmRpcServer() { stop(); }

void ShmRpcServer::start() {
    if (running_.exchange(true)) return;
    stop_ = false;

    SpscRing::Config req_cfg;
    req_cfg.name = cfg_.req_name;
    req_cfg.slot_count = cfg_.slot_count;
    req_cfg.slot_size = cfg_.slot_size;
    SpscRing::Config resp_cfg = req_cfg;
    resp_cfg.name = cfg_.resp_name;

    req_ = std::make_unique<SpscRing>(req_cfg, /*create=*/true);
    resp_ = std::make_unique<SpscRing>(resp_cfg, /*create=*/true);

    char buf[256];
    std::snprintf(buf, sizeof(buf), "shm SBE RPC enabled req=/%s resp=/%s slots=%u size=%u",
                  cfg_.req_name.c_str(), cfg_.resp_name.c_str(), cfg_.slot_count, cfg_.slot_size);
    log_info(buf);

    thread_ = std::thread([this] { loop(); });
}

void ShmRpcServer::stop() {
    if (!running_.load()) return;
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    req_.reset();
    resp_.reset();
    running_ = false;
    SpscRing::unlink(cfg_.req_name);
    SpscRing::unlink(cfg_.resp_name);
    log_info("shm SBE RPC stopped");
}

void ShmRpcServer::publish_bytes(std::span<const std::byte> resp) {
    for (int i = 0; i < 2000; ++i) {
        if (resp_->try_publish(resp)) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    log_warn("shm resp ring full; dropping response");
}

void ShmRpcServer::loop() {
    const int wait_ms = std::max(1, getenv_gw_int("SHM_WAIT_MS", 1));
    while (!stop_) {
        auto msg = req_->try_consume();
        if (!msg) {
            (void)req_->wait_readable(std::chrono::milliseconds(wait_ms));
            continue;
        }
        try {
            handle_payload(std::span<const std::byte>(*msg));
        } catch (const std::exception& e) {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "shm handle error: %s", e.what());
            log_error(buf);
        }
    }
}

void ShmRpcServer::handle_payload(std::span<const std::byte> req) {
    const auto tid = sbe::peek_template_id(req);
    ScopedTimer timer("shm_rpc");

    auto reply = [&](std::span<const std::byte> bytes) { publish_bytes(bytes); };

    try {
        switch (tid) {
            case sbe::kTemplatePingReq: {
                auto r = sbe::decode_ping_req(req);
                ScopedTimer t("ping");
                auto j = handlers_.dispatch("ping", nlohmann::json::object());
                sbe::PingResp resp;
                resp.corr_id = r.corr_id;
                resp.ok = j.value("ok", false) ? 1 : 0;
                resp.timestamp_ns = r.timestamp_ns;
                alignas(8) std::byte buf[sbe::kPingRespSize];
                sbe::encode_ping_resp(buf, resp);
                reply({buf, sbe::kPingRespSize});
                break;
            }
            case sbe::kTemplateFuturesOpenOrdersReq: {
                auto r = sbe::decode_futures_open_orders_req(req);
                ScopedTimer t("open_orders");
                auto j = handlers_.dispatch("futures.open_orders", nlohmann::json::object());
                sbe::FuturesOpenOrdersResp resp;
                resp.corr_id = r.corr_id;
                if (j.is_array()) {
                    for (const auto& row : j) resp.orders.push_back(order_from_futures_json(row));
                }
                resp.truncated = resp.orders.size() > sbe::kMaxOrders;
                std::vector<std::byte> buf(sbe::open_orders_resp_size(
                    std::min(resp.orders.size(), sbe::kMaxOrders)));
                const auto n = sbe::encode_futures_open_orders_resp(buf, resp);
                reply({buf.data(), n});
                break;
            }
            case sbe::kTemplateSpotOpenOrdersReq: {
                auto r = sbe::decode_spot_open_orders_req(req);
                ScopedTimer t("open_orders");
                auto j = handlers_.dispatch("spot.open_orders", nlohmann::json::object());
                sbe::SpotOpenOrdersResp resp;
                resp.corr_id = r.corr_id;
                if (j.is_object()) {
                    for (auto it = j.begin(); it != j.end(); ++it) {
                        resp.orders.push_back(order_from_spot_json(it.key(), it.value()));
                    }
                }
                resp.truncated = resp.orders.size() > sbe::kMaxOrders;
                std::vector<std::byte> buf(sbe::open_orders_resp_size(
                    std::min(resp.orders.size(), sbe::kMaxOrders)));
                const auto n = sbe::encode_spot_open_orders_resp(buf, resp);
                reply({buf.data(), n});
                break;
            }
            case sbe::kTemplateSpotBalanceReq: {
                auto r = sbe::decode_spot_balance_req(req);
                auto j = handlers_.dispatch("spot.balance", nlohmann::json::object());
                sbe::SpotBalanceResp resp;
                resp.corr_id = r.corr_id;
                if (j.is_object()) {
                    for (auto it = j.begin(); it != j.end(); ++it) {
                        double amt = 0;
                        if (it.value().is_number()) amt = it.value().get<double>();
                        else if (it.value().is_string()) {
                            try {
                                amt = std::stod(it.value().get<std::string>());
                            } catch (...) {
                            }
                        }
                        resp.balances.push_back(sbe::BalanceRow{it.key(), amt});
                    }
                }
                resp.truncated = resp.balances.size() > sbe::kMaxBalances;
                std::vector<std::byte> buf(sbe::spot_balance_resp_size(
                    std::min(resp.balances.size(), sbe::kMaxBalances)));
                const auto n = sbe::encode_spot_balance_resp(buf, resp);
                reply({buf.data(), n});
                break;
            }
            case sbe::kTemplateFuturesFillsSinceReq: {
                auto r = sbe::decode_futures_fills_since_req(req);
                auto j = handlers_.dispatch("futures.fills_since", {{"cursor", r.cursor}});
                sbe::FuturesFillsSinceResp resp;
                resp.corr_id = r.corr_id;
                resp.cursor = j.value("cursor", r.cursor);
                if (j.contains("fills") && j["fills"].is_array()) {
                    for (const auto& row : j["fills"]) resp.fills.push_back(fill_from_json(row));
                }
                resp.truncated = resp.fills.size() > sbe::kMaxFills;
                std::vector<std::byte> buf(
                    sbe::fills_since_resp_size(std::min(resp.fills.size(), sbe::kMaxFills)));
                const auto n = sbe::encode_futures_fills_since_resp(buf, resp);
                reply({buf.data(), n});
                break;
            }
            case sbe::kTemplateSpotFillsSinceReq: {
                auto r = sbe::decode_spot_fills_since_req(req);
                auto j = handlers_.dispatch("spot.fills_since", {{"cursor", r.cursor}});
                sbe::SpotFillsSinceResp resp;
                resp.corr_id = r.corr_id;
                resp.cursor = j.value("cursor", r.cursor);
                if (j.contains("fills") && j["fills"].is_array()) {
                    for (const auto& row : j["fills"]) resp.fills.push_back(fill_from_json(row));
                }
                resp.truncated = resp.fills.size() > sbe::kMaxFills;
                std::vector<std::byte> buf(
                    sbe::fills_since_resp_size(std::min(resp.fills.size(), sbe::kMaxFills)));
                const auto n = sbe::encode_spot_fills_since_resp(buf, resp);
                reply({buf.data(), n});
                break;
            }
            case sbe::kTemplateFuturesSendOrderReq: {
                // Stub wire format; still routes to REST handler (not WS trading).
                auto r = sbe::decode_futures_send_order_req(req);
                ScopedTimer t("submit.futures.send_order");
                nlohmann::json params = {{"symbol", r.symbol},
                                         {"side", r.side},
                                         {"orderType", r.order_type},
                                         {"size", r.qty},
                                         {"limitPrice", r.price},
                                         {"cliOrdId", r.cli_ord_id}};
                auto j = handlers_.dispatch("futures.send_order", params);
                sbe::FuturesSendOrderResp resp;
                resp.corr_id = r.corr_id;
                resp.status = sbe::kStatusOk;
                resp.order_id = json_str(j, "order_id");
                if (resp.order_id.empty()) resp.order_id = json_str(j, "orderId");
                if (resp.order_id.empty() && j.contains("sendStatus")) {
                    resp.order_id = json_str(j["sendStatus"], "order_id");
                }
                resp.cli_ord_id = r.cli_ord_id;
                alignas(8) std::byte buf[sbe::kFuturesSendOrderRespSize];
                sbe::encode_futures_send_order_resp(buf, resp);
                reply({buf, sbe::kFuturesSendOrderRespSize});
                break;
            }
            default:
                publish_error(*resp_, 0, -32601, "unsupported shm templateId");
                break;
        }
    } catch (const RpcError& e) {
        publish_error(*resp_, corr_id_of_msg(req), e.code(), e.message_str());
    } catch (const std::exception& e) {
        publish_error(*resp_, corr_id_of_msg(req), -32000, e.what());
    }
}

ShmRpcClient::ShmRpcClient(ShmRpcConfig cfg)
    : cfg_(std::move(cfg)),
      req_([&] {
          SpscRing::Config c;
          c.name = cfg_.req_name;
          c.slot_count = cfg_.slot_count;
          c.slot_size = cfg_.slot_size;
          return c;
      }(),
          /*create=*/false),
      resp_([&] {
          SpscRing::Config c;
          c.name = cfg_.resp_name;
          c.slot_count = cfg_.slot_count;
          c.slot_size = cfg_.slot_size;
          return c;
      }(),
           /*create=*/false) {}

std::uint64_t ShmRpcClient::next_corr_id() { return corr_.fetch_add(1, std::memory_order_relaxed); }

void ShmRpcClient::publish_req(std::span<const std::byte> payload) {
    for (int i = 0; i < 2000; ++i) {
        if (req_.try_publish(payload)) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    throw std::runtime_error("shm req ring full");
}

std::uint64_t ShmRpcClient::corr_id_of(std::span<const std::byte> msg) {
    if (msg.size() < sbe::kMessageHeaderSize + 8) return 0;
    return sbe::read_u64_le(msg, sbe::kMessageHeaderSize);
}

std::vector<std::byte> ShmRpcClient::wait_resp(std::uint64_t corr_id, std::uint16_t expect_template,
                                               std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const int slice_ms = std::max(1, getenv_gw_int("SHM_WAIT_MS", 1));
    while (std::chrono::steady_clock::now() < deadline) {
        auto msg = resp_.try_consume();
        if (!msg) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if (rem.count() <= 0) break;
            (void)resp_.wait_readable(std::chrono::milliseconds(std::min<int>(
                slice_ms, static_cast<int>(rem.count()))));
            continue;
        }
        const auto tid = sbe::peek_template_id(*msg);
        if (tid == sbe::kTemplateErrorResp) {
            auto err = sbe::decode_error_resp(*msg);
            if (err.corr_id != 0 && err.corr_id != corr_id) continue;
            throw RpcError(err.code, err.message);
        }
        if (corr_id_of(*msg) != corr_id) continue;
        if (tid != expect_template) {
            throw std::runtime_error("unexpected shm response templateId");
        }
        return *msg;
    }
    throw std::runtime_error("shm rpc timeout");
}

sbe::PingResp ShmRpcClient::ping(std::uint64_t timestamp_ns, std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kPingReqSize];
    sbe::encode_ping_req(buf, sbe::PingReq{corr, timestamp_ns});
    publish_req({buf, sbe::kPingReqSize});
    auto raw = wait_resp(corr, sbe::kTemplatePingResp, timeout);
    return sbe::decode_ping_resp(raw);
}

sbe::FuturesOpenOrdersResp ShmRpcClient::futures_open_orders(std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kCorrReqSize];
    sbe::encode_futures_open_orders_req(buf, sbe::FuturesOpenOrdersReq{corr});
    publish_req({buf, sbe::kCorrReqSize});
    auto raw = wait_resp(corr, sbe::kTemplateFuturesOpenOrdersResp, timeout);
    return sbe::decode_futures_open_orders_resp(raw);
}

sbe::SpotOpenOrdersResp ShmRpcClient::spot_open_orders(std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kCorrReqSize];
    sbe::encode_spot_open_orders_req(buf, sbe::SpotOpenOrdersReq{corr});
    publish_req({buf, sbe::kCorrReqSize});
    auto raw = wait_resp(corr, sbe::kTemplateSpotOpenOrdersResp, timeout);
    return sbe::decode_spot_open_orders_resp(raw);
}

sbe::SpotBalanceResp ShmRpcClient::spot_balance(std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kCorrReqSize];
    sbe::encode_spot_balance_req(buf, sbe::SpotBalanceReq{corr});
    publish_req({buf, sbe::kCorrReqSize});
    auto raw = wait_resp(corr, sbe::kTemplateSpotBalanceResp, timeout);
    return sbe::decode_spot_balance_resp(raw);
}

sbe::FuturesFillsSinceResp ShmRpcClient::futures_fills_since(std::int32_t cursor,
                                                             std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kFillsSinceReqSize];
    sbe::encode_futures_fills_since_req(buf, sbe::FuturesFillsSinceReq{corr, cursor});
    publish_req({buf, sbe::kFillsSinceReqSize});
    auto raw = wait_resp(corr, sbe::kTemplateFuturesFillsSinceResp, timeout);
    return sbe::decode_futures_fills_since_resp(raw);
}

sbe::SpotFillsSinceResp ShmRpcClient::spot_fills_since(std::int32_t cursor,
                                                       std::chrono::milliseconds timeout) {
    const auto corr = next_corr_id();
    alignas(8) std::byte buf[sbe::kFillsSinceReqSize];
    sbe::encode_spot_fills_since_req(buf, sbe::SpotFillsSinceReq{corr, cursor});
    publish_req({buf, sbe::kFillsSinceReqSize});
    auto raw = wait_resp(corr, sbe::kTemplateSpotFillsSinceResp, timeout);
    return sbe::decode_spot_fills_since_resp(raw);
}

sbe::FuturesSendOrderResp ShmRpcClient::futures_send_order(const sbe::FuturesSendOrderReq& in,
                                                           std::chrono::milliseconds timeout) {
    auto req = in;
    if (req.corr_id == 0) req.corr_id = next_corr_id();
    alignas(8) std::byte buf[sbe::kFuturesSendOrderReqSize];
    sbe::encode_futures_send_order_req(buf, req);
    publish_req({buf, sbe::kFuturesSendOrderReqSize});
    auto raw = wait_resp(req.corr_id, sbe::kTemplateFuturesSendOrderResp, timeout);
    return sbe::decode_futures_send_order_resp(raw);
}

}  // namespace stink::gateway
