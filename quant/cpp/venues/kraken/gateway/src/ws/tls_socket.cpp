#include "stink_gateway/tls_socket.hpp"

#include "stink_gateway/dns_cache.hpp"
#include "stink_gateway/io_uring_reactor.hpp"

#include <openssl/err.h>
#include <openssl/ssl.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace stink::gateway {

TlsSocket::TlsSocket() {
    SSL_library_init();
    SSL_load_error_strings();
    OpenSSL_add_all_algorithms();
}

TlsSocket::~TlsSocket() { close(); }

std::string TlsSocket::io_backend() { return tls_io_backend(); }

void TlsSocket::close() {
    if (ssl_) {
        SSL_shutdown(static_cast<SSL*>(ssl_));
        SSL_free(static_cast<SSL*>(ssl_));
        ssl_ = nullptr;
    }
    if (ssl_ctx_) {
        SSL_CTX_free(static_cast<SSL_CTX*>(ssl_ctx_));
        ssl_ctx_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    connected_ = false;
}

bool TlsSocket::wait_fd(int fd, bool write, double timeout_s) const {
    if (IoUringReactor::prefer_uring()) {
        auto& reactor = tls_io_reactor();
        if (reactor.ok()) {
            return reactor.wait_fd(fd, write, timeout_s);
        }
    }
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = write ? POLLOUT : POLLIN;
    const int ms = static_cast<int>(timeout_s * 1000.0);
    const int rc = ::poll(&pfd, 1, ms);
    return rc > 0;
}

void TlsSocket::connect_resolved(const std::string& host,
                                 const ResolvedAddrs& addrs,
                                 double timeout_s) {
    close();

    int sock = -1;
    for (const auto& entry : addrs.entries) {
        sock = ::socket(entry.family, entry.socktype, entry.protocol);
        if (sock < 0) continue;
        const int flags = fcntl(sock, F_GETFL, 0);
        fcntl(sock, F_SETFL, flags | O_NONBLOCK);
        const int rc =
            ::connect(sock, reinterpret_cast<const sockaddr*>(&entry.addr), entry.addrlen);
        if (rc == 0 || errno == EINPROGRESS) {
            if (!wait_fd(sock, true, timeout_s)) {
                ::close(sock);
                sock = -1;
                continue;
            }
            int err = 0;
            socklen_t len = sizeof(err);
            getsockopt(sock, SOL_SOCKET, SO_ERROR, &err, &len);
            if (err != 0) {
                ::close(sock);
                sock = -1;
                continue;
            }
            break;
        }
        ::close(sock);
        sock = -1;
    }
    if (sock < 0) throw std::runtime_error("TCP connect failed to " + host);

    fd_ = sock;

    SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) throw std::runtime_error("SSL_CTX_new failed");
    ssl_ctx_ = ctx;

    SSL* ssl = SSL_new(ctx);
    if (!ssl) throw std::runtime_error("SSL_new failed");
    ssl_ = ssl;

    SSL_set_fd(ssl, fd_);
    SSL_set_tlsext_host_name(ssl, host.c_str());
    SSL_set_mode(ssl, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER | SSL_MODE_ENABLE_PARTIAL_WRITE);

    while (true) {
        const int rc = SSL_connect(ssl);
        if (rc == 1) break;
        const int err = SSL_get_error(ssl, rc);
        if (err == SSL_ERROR_WANT_READ) {
            if (!wait_fd(fd_, false, timeout_s)) throw std::runtime_error("TLS connect read timeout");
            continue;
        }
        if (err == SSL_ERROR_WANT_WRITE) {
            if (!wait_fd(fd_, true, timeout_s)) throw std::runtime_error("TLS connect write timeout");
            continue;
        }
        throw std::runtime_error("SSL_connect failed");
    }

    connected_ = true;
}

void TlsSocket::connect(const std::string& host, int port, double timeout_s) {
    const ResolvedAddrs addrs = DnsCache::instance().resolve(host, port);
    connect_resolved(host, addrs, timeout_s);
}

void TlsSocket::write_all(const std::uint8_t* data, std::size_t len) {
    if (!connected_ || !ssl_) throw std::runtime_error("TlsSocket not connected");
    std::size_t sent = 0;
    while (sent < len) {
        const int rc = SSL_write(static_cast<SSL*>(ssl_), data + sent, static_cast<int>(len - sent));
        if (rc <= 0) {
            const int err = SSL_get_error(static_cast<SSL*>(ssl_), rc);
            if (err == SSL_ERROR_WANT_WRITE || err == SSL_ERROR_WANT_READ) {
                if (!wait_fd(fd_, err == SSL_ERROR_WANT_WRITE, write_timeout_s_)) {
                    throw std::runtime_error("TLS write timeout");
                }
                continue;
            }
            throw std::runtime_error("TLS write failed");
        }
        sent += static_cast<std::size_t>(rc);
    }
}

void TlsSocket::write_all(const std::string& data) {
    write_all(reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
}

std::vector<std::uint8_t> TlsSocket::read_some(std::size_t max_len, double timeout_s) {
    if (!connected_ || !ssl_) throw std::runtime_error("TlsSocket not connected");
    if (!wait_fd(fd_, false, timeout_s)) return {};

    std::vector<std::uint8_t> buf(max_len);
    const int rc = SSL_read(static_cast<SSL*>(ssl_), buf.data(), static_cast<int>(max_len));
    if (rc <= 0) {
        const int err = SSL_get_error(static_cast<SSL*>(ssl_), rc);
        if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) return {};
        throw std::runtime_error("TLS read failed");
    }
    buf.resize(static_cast<std::size_t>(rc));
    return buf;
}

std::string TlsSocket::read_until_headers(double timeout_s) {
    std::string acc;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (acc.find("\r\n\r\n") == std::string::npos) {
        const double rem = std::chrono::duration<double>(
                               deadline - std::chrono::steady_clock::now())
                               .count();
        if (rem <= 0) throw std::runtime_error("header read timeout");
        auto chunk = read_some(4096, rem);
        if (chunk.empty()) continue;
        acc.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
        if (acc.size() > 65536) throw std::runtime_error("header too large");
    }
    return acc;
}

}  // namespace stink::gateway
