#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ull {

/**
 * Non-blocking TCP + OpenSSL TLS for WSS.
 *
 * Readiness waits use io_uring POLL_ADD when <prefix>_IO_URING=1
 * (default) and ring init succeeds; otherwise ::poll.
 */
class TlsSocket {
 public:
  TlsSocket();
  ~TlsSocket();

  TlsSocket(const TlsSocket&) = delete;
  TlsSocket& operator=(const TlsSocket&) = delete;

  void connect(const std::string& host, int port, double timeout_s = 20.0);
  void close();

  bool connected() const { return connected_; }
  int fd() const { return fd_; }

  void write_all(const std::uint8_t* data, std::size_t len);
  void write_all(const std::string& data);

  std::vector<std::uint8_t> read_some(std::size_t max_len, double timeout_s);
  std::string read_until_headers(double timeout_s = 20.0);

  /** "io_uring" or "poll" for the wait path used by this socket. */
  static std::string io_backend();

 private:
  bool wait_fd(bool write, double timeout_s) const;

  int fd_{-1};
  void* ssl_ctx_{nullptr};
  void* ssl_{nullptr};
  bool connected_{false};
};

}  // namespace ull
