#pragma once

#include "stink_gateway/handlers.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace stink::gateway {

/** Unix/TCP JSON-RPC server. Accept path uses io_uring; client I/O uses threads. */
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
    void accept_loop_uring();
    void handle_client(int fd);

    std::string url_;
    std::unique_ptr<GatewayHandlers> handlers_;
    int listen_fd_{-1};
    std::string unix_path_;
    std::atomic<bool> stop_{false};
};

void install_signal_handlers(GatewayServer& server);

}  // namespace stink::gateway
