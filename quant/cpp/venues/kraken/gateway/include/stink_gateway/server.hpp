#pragma once

#include "stink_gateway/handlers.hpp"
#include "stink_gateway/shm_rpc.hpp"

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <sys/types.h>

namespace stink::gateway {

/** True when STINK_GATEWAY_RPC_IOURING=1 (default on). */
bool rpc_iouring_enabled();

/** Unix/TCP JSON-RPC server.
 *  Accept + client I/O use io_uring when STINK_GATEWAY_RPC_IOURING=1 (default on).
 *  Optional Phase-2 shm+SBE RPC when STINK_GATEWAY_SHM=1.
 */
class GatewayServer {
public:
    explicit GatewayServer(std::string url = {}, std::unique_ptr<GatewayHandlers> handlers = nullptr);
    ~GatewayServer();

    void bind();
    void serve_forever();
    void stop();

    GatewayHandlers& handlers() { return *handlers_; }
    const std::string& url() const { return url_; }

private:
    struct RpcClient {
        int fd{-1};
        std::string read_buf;
        std::string write_buf;
        bool recv_inflight{false};
        bool send_inflight{false};
        std::array<char, 8192> scratch{};
    };

    void accept_loop_uring();
    void accept_loop_threaded();
    void handle_client(int fd);
    void process_client_line(RpcClient& client, std::string line);
    void close_client(RpcClient& client);
    void maybe_start_shm();

    std::string url_;
    std::unique_ptr<GatewayHandlers> handlers_;
    std::unique_ptr<ShmRpcServer> shm_;
    int listen_fd_{-1};
    std::atomic<int> wake_fd_{-1};
    std::string unix_path_;
    ino_t unix_inode_{0};
    std::atomic<bool> stop_{false};
};

void install_signal_handlers(GatewayServer& server);

}  // namespace stink::gateway
