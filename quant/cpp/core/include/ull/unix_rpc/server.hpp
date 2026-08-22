#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace ull {

/** Venue-implemented dispatch surface for GatewayServer. */
class RpcHandlers {
 public:
  virtual ~RpcHandlers() = default;

  /** Called once before the accept loop starts. */
  virtual void start_background() {}
  /** Called on stop()/signal. */
  virtual void shutdown() {}
  virtual nlohmann::json dispatch(const std::string& method, const nlohmann::json& params) = 0;
};

class GatewayServer {
 public:
  GatewayServer(std::string url, std::shared_ptr<RpcHandlers> handlers);
  ~GatewayServer();

  void bind();
  void serve_forever();
  void stop();

 private:
  void handle_client(int client_fd);
  void serve_line(int client_fd, const std::string& line);

  std::string url_;
  std::shared_ptr<RpcHandlers> handlers_;
  int listen_fd_{-1};
  std::string unix_path_;
  std::atomic<bool> stop_{false};
  std::vector<std::thread> clients_;
};

void install_signal_handlers(GatewayServer* server);

}  // namespace ull
