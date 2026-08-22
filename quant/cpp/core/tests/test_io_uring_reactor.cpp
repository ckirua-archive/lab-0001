#include "ull/io_uring_reactor.hpp"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>

using namespace ull;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, \
                    __LINE__);                                              \
      std::abort();                                                         \
    }                                                                       \
  } while (0)

static void test_reactor_init() {
  IoUringReactor r(16);
  CHECK(r.ok());
}

static void test_wait_pipe_readable() {
  int fds[2] = {-1, -1};
  CHECK(::pipe(fds) == 0);
  const int flags = fcntl(fds[0], F_GETFL, 0);
  fcntl(fds[0], F_SETFL, flags | O_NONBLOCK);

  IoUringReactor r(16);
  CHECK(r.ok());

  // Nothing to read yet — short timeout should fail.
  CHECK(!r.wait_fd(fds[0], false, 0.05));

  const char msg = 'x';
  CHECK(::write(fds[1], &msg, 1) == 1);
  CHECK(r.wait_fd(fds[0], false, 1.0));

  char buf = 0;
  CHECK(::read(fds[0], &buf, 1) == 1);
  CHECK(buf == 'x');

  ::close(fds[0]);
  ::close(fds[1]);
}

static void test_backend_name() {
  const char* name = IoUringReactor::backend_name();
  CHECK(name != nullptr);
  // Default env prefers uring; backend is io_uring when ring ok.
  CHECK(std::string(name) == "io_uring" || std::string(name) == "poll");
}

static void test_tls_io_backend() {
  const std::string b = tls_io_backend();
  CHECK(b == "io_uring" || b == "poll");
}

int main() {
  test_reactor_init();
  test_wait_pipe_readable();
  test_backend_name();
  test_tls_io_backend();
  std::puts("test_io_uring_reactor OK");
  return 0;
}
