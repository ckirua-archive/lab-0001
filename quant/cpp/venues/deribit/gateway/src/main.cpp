#include "deribit_gateway/core.hpp"
#include "deribit_gateway/deribit_ws.hpp"
#include "deribit_gateway/env.hpp"
#include "deribit_gateway/handlers.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <unistd.h>

namespace {

class SingletonLock {
 public:
  SingletonLock() {
    const char* configured = std::getenv("DERIBIT_GATEWAY_LOCK_FILE");
    if (configured && *configured) {
      path_ = configured;
    } else if (const char* runtime = std::getenv("XDG_RUNTIME_DIR"); runtime && *runtime) {
      path_ = std::string(runtime) + "/deribit-gateway-cpp.lock";
    } else {
      path_ = "/tmp/deribit-gateway-cpp-" + std::to_string(::getuid()) + ".lock";
    }

    fd_ = ::open(path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) {
      throw std::runtime_error("open singleton lock " + path_ + " failed: " +
                               std::strerror(errno));
    }
    if (::flock(fd_, LOCK_EX | LOCK_NB) < 0) {
      const int saved_errno = errno;
      ::close(fd_);
      fd_ = -1;
      if (saved_errno == EWOULDBLOCK || saved_errno == EAGAIN) {
        throw std::runtime_error("another deribit-gateway-cpp instance owns " + path_);
      }
      throw std::runtime_error("lock singleton " + path_ + " failed: " +
                               std::strerror(saved_errno));
    }

    const std::string pid = std::to_string(::getpid()) + "\n";
    if (::ftruncate(fd_, 0) < 0 || ::write(fd_, pid.data(), pid.size()) < 0) {
      const int saved_errno = errno;
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("write singleton lock " + path_ + " failed: " +
                               std::strerror(saved_errno));
    }
    std::fprintf(stderr, "[deribit-gateway-cpp] singleton lock acquired path=%s pid=%ld\n",
                 path_.c_str(), static_cast<long>(::getpid()));
  }

  ~SingletonLock() {
    if (fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
  }

  SingletonLock(const SingletonLock&) = delete;
  SingletonLock& operator=(const SingletonLock&) = delete;

 private:
  int fd_{-1};
  std::string path_;
};

}  // namespace

int main(int argc, char** argv) {
  using namespace deribit::gateway;

  // Venue config (env prefix / ring names / DBTG magic) before any ull use.
  ull::set_core_config(make_core_config());

  // Soft-load ~/.env without overwriting existing process env (systemd EnvironmentFile wins).
  load_dotenv();

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::fprintf(stderr,
                   "deribit-gateway-cpp — Deribit WSS + Unix JSON-RPC gateway\n"
                   "Env:\n"
                   "  DERIBIT_USE_PROD=1 (default for this binary) → wss://www.deribit.com/...\n"
                   "  DERIBIT_USE_PROD=0 → testnet\n"
                   "  DERIBIT_MM_LIVE_ORDERS=0 (default) → dry-run orders\n"
                   "  DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock\n"
                   "  DERIBIT_API_KEY / DERIBIT_API_SECRET (or CLIENT_*/KEY aliases)\n"
                   "  DERIBIT_GATEWAY_IO_URING=1 (default) → io_uring POLL_ADD waits; =0 → poll\n"
                   "  DERIBIT_GATEWAY_SHM=1 (default) → MD SPSC ring\n"
                   "  DERIBIT_GATEWAY_SHM_NOTIFY=1 (default) → packed notify SPSC ring\n"
                   "  DERIBIT_GATEWAY_BOOK_INTERVAL=100ms (use raw for densest book)\n"
                   "  DERIBIT_GATEWAY_METRICS=1 -> TSC OE latency histograms on health/metrics\n"
                   "  DERIBIT_GATEWAY_HOT_REQUOTE=1 -> in-process hot requote thread (dry)\n"
                   "  DERIBIT_GATEWAY_HOT_REQUOTE_LIVE=1 -> allow C++ OE (also needs LIVE_ORDERS)\n");
      return 0;
    }
  }

  // One process per user, independent of RPC socket choice. This prevents a
  // manual/smoke-test instance from opening a second authenticated venue session.
  std::unique_ptr<SingletonLock> singleton_lock;
  try {
    singleton_lock = std::make_unique<SingletonLock>();
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[deribit-gateway-cpp] startup refused: %s\n", ex.what());
    return 1;
  }

  const auto url = default_gateway_url();
  const bool live = live_orders_enabled();
  const bool prod = use_prod();
  std::fprintf(stderr,
               "[deribit-gateway-cpp] starting url=%s use_prod=%d live_orders=%d shm=%d notify=%d\n",
               url.c_str(), prod ? 1 : 0, live ? 1 : 0, shm_enabled_from_env() ? 1 : 0,
               notify_enabled_from_env() ? 1 : 0);
  if (live) {
    std::fprintf(stderr,
                 "[deribit-gateway-cpp] WARNING: DERIBIT_MM_LIVE_ORDERS=1 — real orders "
                 "will be sent to Deribit\n");
  }

  start_shared_notify_publisher();
  start_shared_md_publisher();

  auto ws = std::make_shared<DeribitWsClient>(config_from_env());
  auto handlers = std::make_shared<GatewayHandlers>(ws);
  GatewayServer server(url, handlers);
  install_signal_handlers(&server);
  server.bind();
  server.serve_forever();
  return 0;
}
