#include "stink_gateway/server.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/rpc.hpp"

#include <liburing.h>

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <thread>

namespace stink::gateway {
namespace {

GatewayServer* g_server_for_signal = nullptr;

void on_signal(int signo) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "signal %d — stopping gateway", signo);
    log_info(buf);
    if (g_server_for_signal) g_server_for_signal->stop();
}

int set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

}  // namespace

GatewayServer::GatewayServer(std::string url, std::unique_ptr<GatewayHandlers> handlers)
    : url_(url.empty() ? default_gateway_url() : std::move(url)),
      handlers_(handlers ? std::move(handlers)
                         : std::make_unique<GatewayHandlers>(
                               getenv_bool("STINK_GATEWAY_OWN_DEADMAN", true),
                               getenv_int("STINK_FUTURES_DEADMAN_S", 90))) {}

GatewayServer::~GatewayServer() {
    try {
        stop();
    } catch (...) {
    }
}

void GatewayServer::bind() {
    auto [kind, target] = parse_url(url_);
    if (kind == "unix") {
        unix_path_ = std::get<std::string>(target);
        auto slash = unix_path_.rfind('/');
        if (slash != std::string::npos) {
            std::string dir = unix_path_.substr(0, slash);
            ::mkdir(dir.c_str(), 0755);
        }
        ::unlink(unix_path_.c_str());
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd_ < 0) throw std::runtime_error("socket AF_UNIX failed");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (unix_path_.size() >= sizeof(addr.sun_path)) throw std::runtime_error("unix path too long");
        std::strncpy(addr.sun_path, unix_path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            throw std::runtime_error(std::string("bind unix failed: ") + std::strerror(errno));
        }
        ::chmod(unix_path_.c_str(), 0660);
    } else {
        auto [host, port] = std::get<std::tuple<std::string, std::uint16_t>>(target);
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) throw std::runtime_error("socket AF_INET failed");
        int yes = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (host == "0.0.0.0" || host == "*") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("invalid bind host");
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            throw std::runtime_error(std::string("bind tcp failed: ") + std::strerror(errno));
        }
    }
    if (::listen(listen_fd_, 64) < 0) throw std::runtime_error("listen failed");
    set_nonblock(listen_fd_);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "gateway listening on %s (io_uring accept)", url_.c_str());
    log_info(buf);
}

void GatewayServer::serve_forever() {
    if (listen_fd_ < 0) bind();
    handlers_->start_background();
    accept_loop_uring();
    stop();
}

void GatewayServer::accept_loop_uring() {
    io_uring ring{};
    if (io_uring_queue_init(64, &ring, 0) < 0) {
        log_warn("io_uring_queue_init failed; falling back to blocking accept");
        while (!stop_) {
            int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
                if (stop_) break;
                continue;
            }
            std::thread([this, fd] { handle_client(fd); }).detach();
        }
        return;
    }

    auto submit_accept = [&] {
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        io_uring_prep_accept(sqe, listen_fd_, nullptr, nullptr, 0);
        io_uring_sqe_set_data(sqe, nullptr);
        io_uring_submit(&ring);
    };
    submit_accept();

    while (!stop_) {
        io_uring_cqe* cqe = nullptr;
        __kernel_timespec ts{.tv_sec = 0, .tv_nsec = 200'000'000L};
        int ret = io_uring_wait_cqe_timeout(&ring, &cqe, &ts);
        if (ret == -ETIME || ret == -EINTR) {
            if (stop_) break;
            continue;
        }
        if (ret < 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "io_uring wait failed: %d", ret);
            log_error(buf);
            break;
        }
        int client_fd = cqe->res;
        io_uring_cqe_seen(&ring, cqe);
        if (stop_) break;
        if (client_fd >= 0) {
            std::thread([this, client_fd] { handle_client(client_fd); }).detach();
        }
        submit_accept();
    }
    io_uring_queue_exit(&ring);
}

void GatewayServer::handle_client(int fd) {
    timeval tv{.tv_sec = 120, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    try {
        while (!stop_) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n == 0) break;
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                break;
            }
            buf.append(tmp, static_cast<size_t>(n));
            for (;;) {
                auto pos = buf.find('\n');
                if (pos == std::string::npos) break;
                std::string line = buf.substr(0, pos);
                buf.erase(0, pos + 1);
                if (line.empty()) continue;
                nlohmann::json req_id = nullptr;
                try {
                    auto obj = parse_message(line);
                    if (obj.contains("method") && !obj.contains("id")) continue;
                    auto req = parse_request(obj);
                    req_id = req.id.has_value() ? *req.id : nlohmann::json(nullptr);
                    auto result = handlers_->dispatch(req.method, req.params);
                    auto out = encode_result(req_id, result);
                    if (::send(fd, out.data(), out.size(), MSG_NOSIGNAL) < 0) {
                        throw std::runtime_error("send failed");
                    }
                } catch (const RpcError& e) {
                    auto out = encode_error(req_id, e.code(), e.message_str(), e.data());
                    ::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
                } catch (const std::exception& e) {
                    auto out = encode_error(req_id, -32000, e.what());
                    ::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
                }
            }
            if (buf.size() > 8'000'000) {
                auto out = encode_error(nullptr, -32600, "line too long");
                ::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
                break;
            }
        }
    } catch (...) {
    }
    ::close(fd);
}

void GatewayServer::stop() {
    bool expected = false;
    if (!stop_.compare_exchange_strong(expected, true)) {
        return;
    }
    handlers_->shutdown();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (!unix_path_.empty()) {
        ::unlink(unix_path_.c_str());
        unix_path_.clear();
    }
    log_info("gateway stopped");
}

void install_signal_handlers(GatewayServer& server) {
    g_server_for_signal = &server;
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
}

}  // namespace stink::gateway
