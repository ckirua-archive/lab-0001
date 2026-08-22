#include "stink_gateway/io_uring_reactor.hpp"

#include "stink_gateway/env.hpp"

#include <liburing.h>

#include <poll.h>

#include <cmath>
#include <cstring>

namespace stink::gateway {

namespace {

bool env_prefer_uring() { return getenv_gw_bool("WS_IOURING", true); }

__kernel_timespec to_kernel_ts(double timeout_s) {
    if (timeout_s < 0.0) timeout_s = 0.0;
    const double whole = std::floor(timeout_s);
    __kernel_timespec ts{};
    ts.tv_sec = static_cast<__kernel_time64_t>(whole);
    ts.tv_nsec = static_cast<long long>((timeout_s - whole) * 1'000'000'000.0);
    if (ts.tv_nsec >= 1'000'000'000LL) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1'000'000'000LL;
    }
    return ts;
}

}  // namespace

IoUringReactor::IoUringReactor(unsigned entries) {
    auto* ring = new io_uring{};
    std::memset(ring, 0, sizeof(*ring));
    if (io_uring_queue_init(entries, ring, 0) < 0) {
        delete ring;
        ok_ = false;
        ring_ = nullptr;
        return;
    }
    ring_ = ring;
    ok_ = true;
}

IoUringReactor::~IoUringReactor() {
    if (ring_) {
        io_uring_queue_exit(static_cast<io_uring*>(ring_));
        delete static_cast<io_uring*>(ring_);
        ring_ = nullptr;
    }
    ok_ = false;
}

bool IoUringReactor::prefer_uring() { return env_prefer_uring(); }

const char* IoUringReactor::backend_name() {
    if (prefer_uring() && tls_io_reactor().ok()) return "io_uring";
    return "poll";
}

bool IoUringReactor::wait_fd(int fd, bool write, double timeout_s) {
    if (!ok_ || !ring_ || fd < 0) return false;

    auto* ring = static_cast<io_uring*>(ring_);
    io_uring_sqe* sqe = io_uring_get_sqe(ring);
    if (!sqe) return false;

    const unsigned mask = write ? POLLOUT : POLLIN;
    io_uring_prep_poll_add(sqe, fd, mask);
    constexpr std::uint64_t kUserData = 0x57414954ULL;  // 'WAIT'
    io_uring_sqe_set_data64(sqe, kUserData);
    io_uring_submit(ring);

    __kernel_timespec ts = to_kernel_ts(timeout_s);
    io_uring_cqe* cqe = nullptr;
    const int ret = io_uring_wait_cqe_timeout(ring, &cqe, &ts);

    if (ret == -ETIME || ret == -EINTR) {
        // Cancel the outstanding POLL_ADD so the CQ stays clean.
        io_uring_sqe* csqe = io_uring_get_sqe(ring);
        if (csqe) {
            io_uring_prep_poll_remove(csqe, kUserData);
            io_uring_sqe_set_data64(csqe, 0);
            io_uring_submit(ring);
            io_uring_cqe* cancel_cqe = nullptr;
            // Drain up to two CQEs (cancel result + original poll if it raced).
            for (int i = 0; i < 2; ++i) {
                __kernel_timespec short_ts{.tv_sec = 0, .tv_nsec = 50'000'000L};
                const int cr = io_uring_wait_cqe_timeout(ring, &cancel_cqe, &short_ts);
                if (cr < 0) break;
                io_uring_cqe_seen(ring, cancel_cqe);
            }
        }
        return false;
    }

    if (ret < 0 || !cqe) return false;

    const int res = cqe->res;
    io_uring_cqe_seen(ring, cqe);
    return res >= 0;
}

IoUringReactor& tls_io_reactor() {
    thread_local IoUringReactor reactor(32);
    return reactor;
}

std::string tls_io_backend() {
    if (IoUringReactor::prefer_uring() && tls_io_reactor().ok()) {
        return "io_uring";
    }
    return "poll";
}

}  // namespace stink::gateway
