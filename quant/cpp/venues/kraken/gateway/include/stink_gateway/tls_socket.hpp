#pragma once

#include "stink_gateway/dns_cache.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stink::gateway {

/**
 * Non-blocking TCP + OpenSSL TLS socket for WSS.
 *
 * Readiness waits use io_uring POLL_ADD when STINK_GATEWAY_WS_IOURING=1
 * (default) and ring init succeeds; otherwise ::poll.
 */
class TlsSocket {
public:
    TlsSocket();
    ~TlsSocket();

    TlsSocket(const TlsSocket&) = delete;
    TlsSocket& operator=(const TlsSocket&) = delete;

    void connect(const std::string& host, int port, double timeout_s = 20.0);
    /** TCP+TLS using pre-resolved addresses (skips getaddrinfo). */
    void connect_resolved(const std::string& host, const ResolvedAddrs& addrs, double timeout_s = 20.0);
    void close();

    bool connected() const { return connected_; }
    int fd() const { return fd_; }

    /** Write all bytes; throws on error/timeout. */
    void write_all(const std::uint8_t* data, std::size_t len);
    void write_all(const std::string& data);

    /**
     * Read up to `max_len` bytes with timeout.
     * Returns empty vector on timeout with no data.
     */
    std::vector<std::uint8_t> read_some(std::size_t max_len, double timeout_s);

    /** Read until `\r\n\r\n` appears (HTTP headers). */
    std::string read_until_headers(double timeout_s = 20.0);

    void set_read_timeout(double timeout_s) { read_timeout_s_ = timeout_s; }
    void set_write_timeout(double timeout_s) { write_timeout_s_ = timeout_s; }

    /** "io_uring" or "poll" for the wait path used by this socket. */
    static std::string io_backend();

private:
    bool wait_fd(int fd, bool write, double timeout_s) const;

    int fd_{-1};
    void* ssl_ctx_{nullptr};  // SSL_CTX*
    void* ssl_{nullptr};        // SSL*
    bool connected_{false};
    double read_timeout_s_{20.0};
    double write_timeout_s_{20.0};
};

}  // namespace stink::gateway
