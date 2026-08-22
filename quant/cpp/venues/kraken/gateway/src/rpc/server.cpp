#include "stink_gateway/server.hpp"

#include "stink_gateway/env.hpp"
#include "stink_gateway/log.hpp"
#include "stink_gateway/rpc.hpp"
#include "stink_gateway/shm_notify.hpp"

#include <liburing.h>

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <thread>
#include <vector>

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

int rpc_max_clients() {
    return std::clamp(getenv_gw_int("RPC_MAX_CLIENTS", 4), 1, 64);
}

enum class RpcIoOp : std::uint32_t { Accept = 0, Recv = 1, Send = 2, Timeout = 3, Wake = 4 };

std::uint64_t rpc_user_data(RpcIoOp op, int slot) {
    return (static_cast<std::uint64_t>(op) << 32) | static_cast<std::uint32_t>(slot);
}

RpcIoOp rpc_user_op(std::uint64_t ud) { return static_cast<RpcIoOp>(ud >> 32); }

int rpc_user_slot(std::uint64_t ud) { return static_cast<int>(ud & 0xFFFFFFFFu); }

}  // namespace

bool rpc_iouring_enabled() { return getenv_gw_bool("RPC_IOURING", true); }

GatewayServer::GatewayServer(std::string url, std::unique_ptr<GatewayHandlers> handlers)
    : url_(url.empty() ? default_gateway_url() : std::move(url)),
      handlers_(handlers ? std::move(handlers)
                         : std::make_unique<GatewayHandlers>(
                               getenv_gw_bool("OWN_DEADMAN", true),
                               getenv_feat_int("FUTURES_DEADMAN_S", 90))) {}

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
        struct stat st{};
        if (::fstat(listen_fd_, &st) == 0) unix_inode_ = st.st_ino;
        else unix_inode_ = 0;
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
    std::snprintf(buf, sizeof(buf), "gateway listening on %s (io_uring accept, rpc_iouring=%d)",
                  url_.c_str(), rpc_iouring_enabled() ? 1 : 0);
    log_info(buf);
}

void GatewayServer::maybe_start_shm() {
    if (!getenv_gw_bool("SHM", false)) return;
    shm_ = std::make_unique<ShmRpcServer>(*handlers_, shm_rpc_config_from_env());
    shm_->start();
}

void GatewayServer::serve_forever() {
    if (listen_fd_ < 0) bind();
    handlers_->start_background();
    maybe_start_shm();
    start_shared_notify_publisher();
    if (rpc_iouring_enabled()) {
        accept_loop_uring();
    } else {
        accept_loop_threaded();
    }
    stop();
}

void GatewayServer::process_client_line(RpcClient& client, std::string line) {
    if (line.empty()) return;
    nlohmann::json req_id = nullptr;
    std::string out;
    try {
        auto obj = parse_message(line);
        if (obj.contains("method") && !obj.contains("id")) return;
        auto req = parse_request(obj);
        req_id = req.id.has_value() ? *req.id : nlohmann::json(nullptr);
        auto result = handlers_->dispatch(req.method, req.params);
        out = encode_result(req_id, result);
    } catch (const RpcError& e) {
        out = encode_error(req_id, e.code(), e.message_str(), e.data());
    } catch (const std::exception& e) {
        out = encode_error(req_id, -32000, e.what());
    }
    client.write_buf.append(out);
}

void GatewayServer::close_client(RpcClient& client) {
    if (client.fd >= 0) {
        ::close(client.fd);
        client.fd = -1;
    }
    client.read_buf.clear();
    client.write_buf.clear();
    client.recv_inflight = false;
    client.send_inflight = false;
}

void GatewayServer::accept_loop_uring() {
    io_uring ring{};
    const int max_clients = rpc_max_clients();
    const unsigned ring_entries = static_cast<unsigned>(std::max(64, max_clients * 8));
    if (io_uring_queue_init(ring_entries, &ring, 0) < 0) {
        log_warn("io_uring_queue_init failed; falling back to threaded accept");
        accept_loop_threaded();
        return;
    }

    std::vector<RpcClient> clients(static_cast<size_t>(max_clients));
    const int efd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    wake_fd_.store(efd);
    __kernel_timespec idle_ts{.tv_sec = 0, .tv_nsec = 50'000'000L};
    bool accept_inflight = false;
    bool timeout_inflight = false;
    bool wake_inflight = false;

    auto get_sqe = [&]() -> io_uring_sqe* {
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (sqe) return sqe;
        io_uring_submit(&ring);
        return io_uring_get_sqe(&ring);
    };

    auto find_free_slot = [&]() -> int {
        for (int i = 0; i < max_clients; ++i) {
            if (clients[static_cast<size_t>(i)].fd < 0) return i;
        }
        return -1;
    };

    auto take_client = [&](int fd) -> int {
        if (fd < 0) return -1;
        const int s = find_free_slot();
        if (s < 0) {
            ::close(fd);
            return -1;
        }
        RpcClient& c = clients[static_cast<size_t>(s)];
        c.fd = fd;
        set_nonblock(fd);
        return s;
    };

    auto submit_accept = [&] {
        if (accept_inflight || stop_ || listen_fd_ < 0) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_accept(sqe, listen_fd_, nullptr, nullptr, SOCK_NONBLOCK);
#ifdef IORING_ACCEPT_POLL_FIRST
        sqe->ioprio |= IORING_ACCEPT_POLL_FIRST;
#endif
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Accept, -1));
        accept_inflight = true;
        io_uring_submit(&ring);
    };

    auto submit_recv = [&](int slot) {
        RpcClient& c = clients[static_cast<size_t>(slot)];
        if (c.fd < 0 || c.recv_inflight || stop_) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_recv(sqe, c.fd, c.scratch.data(), c.scratch.size(), 0);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Recv, slot));
        c.recv_inflight = true;
        io_uring_submit(&ring);
    };

    auto submit_send = [&](int slot) {
        RpcClient& c = clients[static_cast<size_t>(slot)];
        if (c.fd < 0 || c.write_buf.empty() || c.send_inflight || stop_) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_send(sqe, c.fd, c.write_buf.data(), c.write_buf.size(), MSG_NOSIGNAL);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Send, slot));
        c.send_inflight = true;
        io_uring_submit(&ring);
    };

    auto drain_listen = [&] {
        if (listen_fd_ < 0) return;
        for (;;) {
            const int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) break;
            const int s = take_client(fd);
            if (s >= 0) submit_recv(s);
        }
    };

    auto submit_timeout = [&] {
        if (timeout_inflight) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_timeout(sqe, &idle_ts, 0, 0);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Timeout, 0));
        timeout_inflight = true;
        io_uring_submit(&ring);
    };

    auto submit_wake_poll = [&] {
        if (wake_inflight || efd < 0) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_poll_add(sqe, efd, POLLIN);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Wake, 0));
        wake_inflight = true;
        io_uring_submit(&ring);
    };

    auto drain_read_buf = [&](RpcClient& c) {
        for (;;) {
            const auto pos = c.read_buf.find('\n');
            if (pos == std::string::npos) break;
            std::string line = c.read_buf.substr(0, pos);
            c.read_buf.erase(0, pos + 1);
            process_client_line(c, std::move(line));
            if (c.fd < 0) return;
        }
        if (c.read_buf.size() > 8'000'000) {
            c.write_buf.append(encode_error(nullptr, -32600, "line too long"));
            c.read_buf.clear();
        }
    };

    submit_wake_poll();
    submit_timeout();
    submit_accept();
    drain_listen();

    while (!stop_) {
        io_uring_cqe* cqe = nullptr;
        const int ret = io_uring_wait_cqe(&ring, &cqe);
        if (ret == -EINTR) {
            if (stop_) break;
            drain_listen();
            continue;
        }
        if (ret < 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "io_uring wait failed: %d", ret);
            log_error(buf);
            break;
        }

        const std::uint64_t ud = io_uring_cqe_get_data64(cqe);
        const RpcIoOp op = rpc_user_op(ud);
        const int slot = rpc_user_slot(ud);
        const int res = cqe->res;
        const unsigned cqe_flags = cqe->flags;
        io_uring_cqe_seen(&ring, cqe);

        if (op == RpcIoOp::Timeout) {
            timeout_inflight = false;
            drain_listen();
            if (!stop_) submit_timeout();
            continue;
        }

        if (op == RpcIoOp::Wake) {
            wake_inflight = false;
            if (efd >= 0) {
                std::uint64_t exp = 0;
                (void)::read(efd, &exp, sizeof(exp));
            }
            if (stop_) break;
            submit_wake_poll();
            continue;
        }

        if (op == RpcIoOp::Accept) {
            if ((cqe_flags & IORING_CQE_F_MORE) == 0) accept_inflight = false;
            if (res >= 0) {
                const int s = take_client(res);
                if (s >= 0) submit_recv(s);
            }
            drain_listen();
            if (!stop_) submit_accept();
            continue;
        }

        if (stop_) break;
        if (slot < 0 || slot >= max_clients) continue;
        RpcClient& c = clients[static_cast<size_t>(slot)];
        if (c.fd < 0) continue;

        if (op == RpcIoOp::Recv) {
            c.recv_inflight = false;
            if (res == -EINTR || res == -EAGAIN || res == -EWOULDBLOCK) {
                submit_recv(slot);
                continue;
            }
            if (res <= 0) {
                close_client(c);
                continue;
            }
            c.read_buf.append(c.scratch.data(), static_cast<size_t>(res));
            drain_read_buf(c);
            if (c.fd >= 0) {
                submit_send(slot);
                submit_recv(slot);
            }
            continue;
        }

        if (op == RpcIoOp::Send) {
            c.send_inflight = false;
            if (res == -EINTR || res == -EAGAIN || res == -EWOULDBLOCK) {
                submit_send(slot);
                continue;
            }
            if (res <= 0) {
                close_client(c);
                continue;
            }
            if (static_cast<size_t>(res) >= c.write_buf.size()) {
                c.write_buf.clear();
            } else {
                c.write_buf.erase(0, static_cast<size_t>(res));
            }
            if (!c.write_buf.empty()) {
                submit_send(slot);
            }
        }
    }

    for (auto& c : clients) close_client(c);
    wake_fd_.store(-1);
    if (efd >= 0) ::close(efd);
    io_uring_queue_exit(&ring);
}

void GatewayServer::accept_loop_threaded() {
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

    const int efd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    wake_fd_.store(efd);
    __kernel_timespec idle_ts{.tv_sec = 0, .tv_nsec = 50'000'000L};
    bool accept_inflight = false;
    bool timeout_inflight = false;
    bool wake_inflight = false;

    auto get_sqe = [&]() -> io_uring_sqe* {
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (sqe) return sqe;
        io_uring_submit(&ring);
        return io_uring_get_sqe(&ring);
    };

    auto spawn_client = [&](int fd) {
        if (fd >= 0) std::thread([this, fd] { handle_client(fd); }).detach();
    };

    auto drain_listen = [&] {
        if (listen_fd_ < 0) return;
        for (;;) {
            const int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) break;
            spawn_client(fd);
        }
    };

    auto submit_accept = [&] {
        if (accept_inflight || stop_ || listen_fd_ < 0) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_accept(sqe, listen_fd_, nullptr, nullptr, SOCK_NONBLOCK);
#ifdef IORING_ACCEPT_POLL_FIRST
        sqe->ioprio |= IORING_ACCEPT_POLL_FIRST;
#endif
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Accept, -1));
        accept_inflight = true;
        io_uring_submit(&ring);
    };

    auto submit_timeout = [&] {
        if (timeout_inflight) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_timeout(sqe, &idle_ts, 0, 0);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Timeout, 0));
        timeout_inflight = true;
        io_uring_submit(&ring);
    };

    auto submit_wake_poll = [&] {
        if (wake_inflight || efd < 0) return;
        io_uring_sqe* sqe = get_sqe();
        if (!sqe) return;
        io_uring_prep_poll_add(sqe, efd, POLLIN);
        io_uring_sqe_set_data64(sqe, rpc_user_data(RpcIoOp::Wake, 0));
        wake_inflight = true;
        io_uring_submit(&ring);
    };

    submit_wake_poll();
    submit_timeout();
    submit_accept();
    drain_listen();

    while (!stop_) {
        io_uring_cqe* cqe = nullptr;
        int ret = io_uring_wait_cqe(&ring, &cqe);
        if (ret == -EINTR) {
            drain_listen();
            continue;
        }
        if (ret < 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "io_uring wait failed: %d", ret);
            log_error(buf);
            break;
        }
        const std::uint64_t ud = io_uring_cqe_get_data64(cqe);
        const RpcIoOp op = rpc_user_op(ud);
        const int res = cqe->res;
        const unsigned cqe_flags = cqe->flags;
        io_uring_cqe_seen(&ring, cqe);

        if (op == RpcIoOp::Timeout) {
            timeout_inflight = false;
            drain_listen();
            if (!stop_) submit_timeout();
            continue;
        }
        if (op == RpcIoOp::Wake) {
            wake_inflight = false;
            if (efd >= 0) {
                std::uint64_t exp = 0;
                (void)::read(efd, &exp, sizeof(exp));
            }
            if (stop_) break;
            submit_wake_poll();
            continue;
        }
        if (op == RpcIoOp::Accept) {
            if ((cqe_flags & IORING_CQE_F_MORE) == 0) accept_inflight = false;
            if (res >= 0) spawn_client(res);
            drain_listen();
            if (!stop_) submit_accept();
        }
    }
    wake_fd_.store(-1);
    if (efd >= 0) ::close(efd);
    io_uring_queue_exit(&ring);
}

void GatewayServer::handle_client(int fd) {
    timeval tv{.tv_sec = 120, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    RpcClient client{};
    client.fd = fd;
    char tmp[8192];
    try {
        while (!stop_ && client.fd >= 0) {
            const ssize_t n = ::recv(client.fd, tmp, sizeof(tmp), 0);
            if (n == 0) break;
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                break;
            }
            client.read_buf.append(tmp, static_cast<size_t>(n));
            for (;;) {
                const auto pos = client.read_buf.find('\n');
                if (pos == std::string::npos) break;
                std::string line = client.read_buf.substr(0, pos);
                client.read_buf.erase(0, pos + 1);
                process_client_line(client, std::move(line));
                while (!client.write_buf.empty() && client.fd >= 0) {
                    const ssize_t sent =
                        ::send(client.fd, client.write_buf.data(), client.write_buf.size(), MSG_NOSIGNAL);
                    if (sent <= 0) {
                        if (errno == EINTR) continue;
                        if (errno == EAGAIN || errno == EWOULDBLOCK) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            continue;
                        }
                        close_client(client);
                        break;
                    }
                    if (static_cast<size_t>(sent) >= client.write_buf.size()) {
                        client.write_buf.clear();
                    } else {
                        client.write_buf.erase(0, static_cast<size_t>(sent));
                    }
                }
                if (client.fd < 0) break;
            }
            if (client.read_buf.size() > 8'000'000) {
                client.write_buf.append(encode_error(nullptr, -32600, "line too long"));
                while (!client.write_buf.empty() && client.fd >= 0) {
                    const ssize_t sent =
                        ::send(client.fd, client.write_buf.data(), client.write_buf.size(), MSG_NOSIGNAL);
                    if (sent <= 0) break;
                    if (static_cast<size_t>(sent) >= client.write_buf.size()) {
                        client.write_buf.clear();
                    } else {
                        client.write_buf.erase(0, static_cast<size_t>(sent));
                    }
                }
                break;
            }
        }
    } catch (...) {
    }
    close_client(client);
}

void GatewayServer::stop() {
    bool expected = false;
    if (!stop_.compare_exchange_strong(expected, true)) {
        const int w = wake_fd_.load();
        if (w >= 0) {
            const std::uint64_t one = 1;
            (void)::write(w, &one, sizeof(one));
        }
        return;
    }
    const int w = wake_fd_.load();
    if (w >= 0) {
        const std::uint64_t one = 1;
        (void)::write(w, &one, sizeof(one));
    }
    if (shm_) {
        shm_->stop();
        shm_.reset();
    }
    stop_shared_notify_publisher();
    handlers_->shutdown();
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (!unix_path_.empty()) {
        struct stat st{};
        if (unix_inode_ != 0 && ::stat(unix_path_.c_str(), &st) == 0 && st.st_ino == unix_inode_) {
            ::unlink(unix_path_.c_str());
        }
        unix_path_.clear();
        unix_inode_ = 0;
    }
    log_info("gateway stopped");
}

void install_signal_handlers(GatewayServer& server) {
    g_server_for_signal = &server;
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
}

}  // namespace stink::gateway
