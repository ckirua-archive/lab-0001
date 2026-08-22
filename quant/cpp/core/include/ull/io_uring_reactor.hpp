#pragma once

#include <cstdint>
#include <string>

namespace ull {

/**
 * Thin io_uring wrapper for OpenSSL readiness waits (POLL_ADD).
 *
 * TLS WANT_READ / WANT_WRITE are driven from completion events when
 * <prefix>_IO_URING=1 (default; prefix from ull::core_config()) and ring init
 * succeeds; otherwise TlsSocket falls back to ::poll. Each calling thread owns
 * its own ring (thread_local via tls_io_reactor()).
 */
class IoUringReactor {
 public:
  explicit IoUringReactor(unsigned entries = 64);
  ~IoUringReactor();

  IoUringReactor(const IoUringReactor&) = delete;
  IoUringReactor& operator=(const IoUringReactor&) = delete;

  bool ok() const { return ok_; }

  /** Wait until fd is readable (write=false) or writable (write=true). */
  bool wait_fd(int fd, bool write, double timeout_s);

  /** Backend label for status / health ("io_uring" or "poll"). */
  static const char* backend_name();

  /** True when <prefix>_IO_URING is on (default) and ring init succeeded. */
  static bool prefer_uring();

 private:
  void* ring_{nullptr};  // io_uring*
  bool ok_{false};
};

/** Thread-local reactor used by TlsSocket readiness waits. */
IoUringReactor& tls_io_reactor();

/** Report which wait path TlsSocket is using on this thread. */
std::string tls_io_backend();

}  // namespace ull
