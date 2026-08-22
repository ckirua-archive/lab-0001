#include "stink_gateway/io_uring_reactor.hpp"

#include <cassert>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <unistd.h>

using namespace stink::gateway;

static void test_reactor_init() {
    IoUringReactor r(16);
    assert(r.ok());
}

static void test_wait_pipe_readable() {
    int fds[2];
    assert(::pipe(fds) == 0);
    const int flags = fcntl(fds[0], F_GETFL, 0);
    fcntl(fds[0], F_SETFL, flags | O_NONBLOCK);

    IoUringReactor r(16);
    assert(r.ok());

    // Nothing to read yet — short timeout should fail.
    assert(!r.wait_fd(fds[0], false, 0.05));

    const char msg = 'x';
    assert(::write(fds[1], &msg, 1) == 1);
    assert(r.wait_fd(fds[0], false, 1.0));

    char buf = 0;
    assert(::read(fds[0], &buf, 1) == 1);
    assert(buf == 'x');

    ::close(fds[0]);
    ::close(fds[1]);
}

static void test_backend_name() {
    const char* name = IoUringReactor::backend_name();
    assert(name != nullptr);
    // Default env prefers uring; backend is io_uring when ring ok.
    assert(std::string(name) == "io_uring" || std::string(name) == "poll");
}

int main() {
    test_reactor_init();
    test_wait_pipe_readable();
    test_backend_name();
    std::puts("test_io_uring_reactor OK");
    return 0;
}
