#include "stink_gateway/shm_notify.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {

void require(bool c, const char* m) {
    if (!c) throw std::runtime_error(m);
}

}  // namespace

int main() {
    using namespace stink::gateway;

    NotifyRingConfig cfg;
    cfg.name = "stink_gateway_notify_test_phase6b";
    cfg.names = {cfg.name};
    cfg.slot_count = 32;
    cfg.slot_size = 256;

    SpscRing::unlink(cfg.name);

    {
        NotifyPublisher pub(cfg);
        require(pub.start(), "publisher start");
        require(pub.active(), "publisher active");

        NotifyConsumer cons(cfg);
        require(cons.attach(), "consumer attach");

        NotifyEvent ev;
        ev.kind = NotifyKind::FuturesFill;
        ev.hint = "fill-abc";
        require(pub.try_publish(ev), "publish");

        auto got = cons.try_consume();
        require(got.has_value(), "consume");
        require(got->kind == NotifyKind::FuturesFill, "kind");
        require(got->hint == "fill-abc", "hint");
        require(got->seq >= 1, "seq");

        // Futex wake: publish from another thread while waiting.
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            NotifyEvent late;
            late.kind = NotifyKind::SpotOpenOrders;
            late.hint = "oid-1";
            require(pub.try_publish(late), "late publish");
        });
        require(cons.wait(500), "wait woken");
        auto drained = cons.drain(8);
        require(!drained.empty(), "drain after wait");
        require(drained[0].kind == NotifyKind::SpotOpenOrders, "oo kind");
        t.join();

        // Fan-out: two rings get the same event.
        NotifyRingConfig multi;
        multi.names = {"stink_gateway_notify_test_a", "stink_gateway_notify_test_b"};
        multi.slot_count = 16;
        multi.slot_size = 256;
        for (const auto& n : multi.names) SpscRing::unlink(n);

        NotifyPublisher fan(multi);
        require(fan.start(), "fan start");
        NotifyRingConfig ca;
        ca.name = multi.names[0];
        NotifyRingConfig cb;
        cb.name = multi.names[1];
        NotifyConsumer a(ca);
        NotifyConsumer b(cb);
        require(a.attach() && b.attach(), "fan attach");
        NotifyEvent f;
        f.kind = NotifyKind::SpotBalance;
        f.hint = "ZUSD";
        require(fan.try_publish(f), "fan publish");
        require(a.try_consume().has_value(), "fan a");
        require(b.try_consume().has_value(), "fan b");

        for (const auto& n : multi.names) SpscRing::unlink(n);
    }

    SpscRing::unlink(cfg.name);
    std::cout << "test_shm_notify ok\n";
    return 0;
}
