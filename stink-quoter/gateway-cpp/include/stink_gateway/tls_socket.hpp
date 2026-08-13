#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace stink::gateway {

/** Blocking TCP+TLS socket for WSS (OpenSSL). */
class TlsSocket {
public:
    TlsSocket();
    ~TlsSocket();

    TlsSocket(const TlsSocket&) = delete;
    TlsSocket& operator=(const TlsSocket&) = delete;

    void connect(const std::string& host, int port, double timeout_s = 20.0);
    void close();

    bool connected() const { return connected_; }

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
