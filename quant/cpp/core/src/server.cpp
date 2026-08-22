#include "ull/unix_rpc/server.hpp"

#include "ull/config.hpp"
#include "ull/unix_rpc/rpc.hpp"

#include <cstdio>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace ull {
namespace {

GatewayServer* g_server = nullptr;

void on_signal(int) {
  if (g_server) {
    g_server->stop();
  }
}

std::string readline_sock(int fd, std::string& buf) {
  while (true) {
    auto pos = buf.find('\n');
    if (pos != std::string::npos) {
      std::string line = buf.substr(0, pos + 1);
      buf.erase(0, pos + 1);
      return line;
    }
    char tmp[65536];
    const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) {
      if (!buf.empty()) {
        std::string line = buf;
        buf.clear();
        return line;
      }
      return {};
    }
    buf.append(tmp, static_cast<std::size_t>(n));
    if (buf.size() > 8'000'000) {
      throw RpcError(-32600, "line too long");
    }
  }
}

}  // namespace

GatewayServer::GatewayServer(std::string url, std::shared_ptr<RpcHandlers> handlers)
    : url_(std::move(url)), handlers_(std::move(handlers)) {}

GatewayServer::~GatewayServer() { stop(); }

void GatewayServer::bind() {
  auto [kind, target] = parse_url(url_);
  if (kind != "unix") {
    throw std::runtime_error("Phase 1 C++ gateway supports unix:// URLs only");
  }
  unix_path_ = std::get<std::string>(target);
  std::filesystem::path p(unix_path_);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  if (std::filesystem::exists(p)) {
    std::filesystem::remove(p);
  }

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    throw std::runtime_error("socket() failed");
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (unix_path_.size() >= sizeof(addr.sun_path)) {
    throw std::runtime_error("unix path too long");
  }
  std::strncpy(addr.sun_path, unix_path_.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    throw std::runtime_error("bind() failed for " + unix_path_);
  }
  ::chmod(unix_path_.c_str(), 0660);
  if (::listen(listen_fd_, 16) < 0) {
    throw std::runtime_error("listen() failed");
  }
  // Accept with timeout so stop() can exit.
  timeval tv{};
  tv.tv_sec = 1;
  tv.tv_usec = 0;
  setsockopt(listen_fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  std::fprintf(stderr, "[%s] listening on %s\n", core_config().log_tag.c_str(), url_.c_str());
}

void GatewayServer::serve_forever() {
  if (listen_fd_ < 0) {
    bind();
  }
  handlers_->start_background();
  while (!stop_) {
    const int client = ::accept(listen_fd_, nullptr, nullptr);
    if (client < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        continue;
      }
      if (stop_) {
        break;
      }
      continue;
    }
    clients_.emplace_back([this, client] { handle_client(client); });
    // Reap finished threads
    for (auto it = clients_.begin(); it != clients_.end();) {
      if (it->joinable()) {
        // keep joined only when stop — otherwise detach finished ones carefully
        ++it;
      } else {
        it = clients_.erase(it);
      }
    }
    if (clients_.size() > 64) {
      if (clients_.front().joinable()) {
        clients_.front().detach();
      }
      clients_.erase(clients_.begin());
    }
  }
  stop();
}

void GatewayServer::stop() {
  stop_ = true;
  if (handlers_) {
    handlers_->shutdown();
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (!unix_path_.empty()) {
    ::unlink(unix_path_.c_str());
  }
  for (auto& t : clients_) {
    if (t.joinable()) {
      t.join();
    }
  }
  clients_.clear();
}

void GatewayServer::handle_client(int client_fd) {
  std::string buf;
  try {
    while (!stop_) {
      // Set per-recv timeout
      timeval tv{};
      tv.tv_sec = 120;
      tv.tv_usec = 0;
      setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string line = readline_sock(client_fd, buf);
      if (line.empty()) {
        break;
      }
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.pop_back();
      }
      if (line.empty()) {
        continue;
      }
      serve_line(client_fd, line);
    }
  } catch (...) {
  }
  ::close(client_fd);
}

void GatewayServer::serve_line(int client_fd, const std::string& line) {
  nlohmann::json req_id = nullptr;
  try {
    auto obj = parse_message(line);
    if (obj.contains("method") && !obj.contains("id")) {
      return;  // notification
    }
    auto req = parse_request(obj);
    if (req.id) {
      req_id = *req.id;
    }
    auto result = handlers_->dispatch(req.method, req.params);
    const std::string out = encode_result(req_id, result);
    ::send(client_fd, out.data(), out.size(), MSG_NOSIGNAL);
  } catch (const RpcError& e) {
    const std::string out = encode_error(req_id, e.code(), e.message_str(), e.data());
    ::send(client_fd, out.data(), out.size(), MSG_NOSIGNAL);
  } catch (const std::exception& e) {
    const std::string out = encode_error(req_id, -32000, e.what());
    ::send(client_fd, out.data(), out.size(), MSG_NOSIGNAL);
  }
}

void install_signal_handlers(GatewayServer* server) {
  g_server = server;
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
}

}  // namespace ull
