#pragma once

#include "stink_gateway/handlers.hpp"
#include "stink_gateway/sbe_messages.hpp"
#include "stink_gateway/shm_ring.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace stink::gateway {

struct ShmRpcConfig {
    std::string req_name = "kraken_gateway_req";
    std::string resp_name = "kraken_gateway_resp";
    std::uint32_t slot_count = 64;
    std::uint32_t slot_size = 8192;
};

ShmRpcConfig shm_rpc_config_from_env();

/** Gateway-side: consume SBE requests, dispatch via handlers, publish SBE responses. */
class ShmRpcServer {
  public:
    ShmRpcServer(GatewayHandlers& handlers, ShmRpcConfig cfg = {});
    ~ShmRpcServer();

    ShmRpcServer(const ShmRpcServer&) = delete;
    ShmRpcServer& operator=(const ShmRpcServer&) = delete;

    void start();
    void stop();
    bool running() const { return running_.load(std::memory_order_relaxed); }

  private:
    void loop();
    void handle_payload(std::span<const std::byte> req);
    void publish_bytes(std::span<const std::byte> resp);

    GatewayHandlers& handlers_;
    ShmRpcConfig cfg_;
    std::unique_ptr<SpscRing> req_;
    std::unique_ptr<SpscRing> resp_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::thread thread_;
};

/** Strategy-side: publish SBE requests, wait for matching SBE responses. */
class ShmRpcClient {
  public:
    explicit ShmRpcClient(ShmRpcConfig cfg = {});
    ~ShmRpcClient() = default;

    ShmRpcClient(const ShmRpcClient&) = delete;
    ShmRpcClient& operator=(const ShmRpcClient&) = delete;

    sbe::PingResp ping(std::uint64_t timestamp_ns,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds(1000));

    sbe::FuturesOpenOrdersResp futures_open_orders(
        std::chrono::milliseconds timeout = std::chrono::milliseconds(2000));

    sbe::SpotOpenOrdersResp spot_open_orders(
        std::chrono::milliseconds timeout = std::chrono::milliseconds(2000));

    sbe::SpotBalanceResp spot_balance(
        std::chrono::milliseconds timeout = std::chrono::milliseconds(2000));

    sbe::FuturesFillsSinceResp futures_fills_since(
        std::int32_t cursor, std::chrono::milliseconds timeout = std::chrono::milliseconds(2000));

    sbe::SpotFillsSinceResp spot_fills_since(
        std::int32_t cursor, std::chrono::milliseconds timeout = std::chrono::milliseconds(2000));

    /** Encode/decode only path for send_order stub (still hits gateway REST via handlers). */
    sbe::FuturesSendOrderResp futures_send_order(
        const sbe::FuturesSendOrderReq& req,
        std::chrono::milliseconds timeout = std::chrono::milliseconds(5000));

    std::uint64_t next_corr_id();

  private:
    void publish_req(std::span<const std::byte> payload);
    std::vector<std::byte> wait_resp(std::uint64_t corr_id, std::uint16_t expect_template,
                                     std::chrono::milliseconds timeout);
    static std::uint64_t corr_id_of(std::span<const std::byte> msg);

    ShmRpcConfig cfg_;
    SpscRing req_;   // client produces
    SpscRing resp_;  // client consumes
    std::atomic<std::uint64_t> corr_{1};
};

}  // namespace stink::gateway
