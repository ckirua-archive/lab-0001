#include "stink_gateway/handlers.hpp"
#include "stink_gateway/sbe_messages.hpp"
#include "stink_gateway/shm_ring.hpp"
#include "stink_gateway/shm_rpc.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

}  // namespace

int main() {
    using namespace stink::gateway;

    ::setenv("STINK_FUTURES_PRIVATE_WS", "0", 1);
    ::setenv("STINK_SPOT_PRIVATE_WS", "0", 1);
    ::setenv("STINK_GATEWAY_OWN_DEADMAN", "0", 1);

    const std::string suffix = std::to_string(::getpid());
    ShmRpcConfig cfg;
    cfg.req_name = "stink_test_req_" + suffix;
    cfg.resp_name = "stink_test_resp_" + suffix;
    cfg.slot_count = 16;
    cfg.slot_size = 8192;

    try {
        // --- OO-shaped message over raw rings (no handlers) ---
        {
            SpscRing::Config rc;
            rc.name = "stink_test_oo_" + suffix;
            rc.slot_count = 8;
            rc.slot_size = 8192;
            SpscRing producer(rc, true);
            SpscRing consumer(rc, false);

            sbe::FuturesOpenOrdersResp in;
            in.corr_id = 1;
            in.orders.push_back(sbe::OrderRow{"o1", "PF_XBTUSD", "buy", 1.0, 10.0, "c1"});
            std::vector<std::byte> buf(sbe::open_orders_resp_size(1));
            const auto n = sbe::encode_futures_open_orders_resp(buf, in);
            require(producer.try_publish({buf.data(), n}), "oo publish failed");
            auto got = consumer.try_consume();
            require(got.has_value(), "oo consume empty");
            auto out = sbe::decode_futures_open_orders_resp(*got);
            require(out.orders.size() == 1, "oo count");
            require(out.orders[0].symbol == "PF_XBTUSD", "oo symbol");
            SpscRing::unlink(rc.name);
        }

        // --- ShmRpcServer ping + fills_since (WS off → empty drain) ---
        {
            GatewayHandlers handlers(/*own_deadman=*/false, 90);
            handlers.start_background();

            ShmRpcServer server(handlers, cfg);
            server.start();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));

            ShmRpcClient client(cfg);
            auto ping = client.ping(123456789ULL);
            require(ping.ok == 1, "ping ok");
            require(ping.timestamp_ns == 123456789ULL, "ping ts");

            auto fills = client.futures_fills_since(0);
            require(fills.fills.empty(), "fut fills empty");
            require(fills.cursor == 0, "fut fills cursor");

            auto spot_fills = client.spot_fills_since(0);
            require(spot_fills.fills.empty(), "spot fills empty");

            // Spot balance / OO may hit REST without keys — optional.
            try {
                auto bal = client.spot_balance(std::chrono::milliseconds(500));
                (void)bal;
            } catch (...) {
            }

            server.stop();
            handlers.shutdown();
        }
    } catch (const std::exception& e) {
        std::cerr << "test_shm_rpc FAIL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "test_shm_rpc ok\n";
    return 0;
}
