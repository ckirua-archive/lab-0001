#include "ull/md_shm_ring.hpp"
#include "ull/notify_ring.hpp"
#include "ull/spsc_ring.hpp"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ull;

// Release builds define NDEBUG, so use a hard CHECK instead of CHECK().
#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__,   \
                   __LINE__);                                                \
      std::abort();                                                          \
    }                                                                        \
  } while (0)

static void test_spsc_roundtrip() {
  const std::string name = "ull_test_spsc_" + std::to_string(::getpid());
  SpscRing::unlink(name);
  SpscRing::Config cfg;
  cfg.name = name;
  cfg.slot_count = 8;
  cfg.slot_size = 128;
  cfg.schema_id = 99;
  {
    SpscRing pub(cfg, true);
    SpscRing sub(cfg, false);
    const char* msg = "hello-ull";
    CHECK(pub.try_publish(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(msg), std::strlen(msg))));
    auto got = sub.try_consume();
    CHECK(got.has_value());
    CHECK(got->size() == std::strlen(msg));
    CHECK(std::memcmp(got->data(), msg, got->size()) == 0);
  }
  SpscRing::unlink(name);
}

static void test_spsc_magic_mismatch() {
  const std::string name = "ull_test_magic_" + std::to_string(::getpid());
  SpscRing::unlink(name);
  SpscRing::Config cfg;
  cfg.name = name;
  cfg.slot_count = 8;
  cfg.slot_size = 128;
  cfg.magic = 0x44425447;  // "DBTG"
  SpscRing pub(cfg, true);

  SpscRing::Config other = cfg;
  other.magic = 0x54474C48;  // "HLGT"
  bool threw = false;
  try {
    SpscRing sub(other, false);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);

  SpscRing::Config same = cfg;
  SpscRing sub(same, false);
  (void)sub;
  SpscRing::unlink(name);
}

static void test_notify_publish_consume() {
  NotifyRingConfig cfg;
  cfg.name = "ull_test_notify_" + std::to_string(::getpid());
  NotifyPublisher pub(cfg);
  CHECK(pub.start());
  NotifyConsumer cons(cfg);
  CHECK(cons.attach());

  NotifyEvent ev;
  ev.kind = NotifyKind::Book;
  ev.hint = "BTC-PERPETUAL";
  CHECK(pub.try_publish(ev));
  CHECK(cons.wait(200));
  auto got = cons.try_consume();
  CHECK(got.has_value());
  CHECK(got->kind == NotifyKind::Book);
  CHECK(got->hint == "BTC-PERPETUAL");
  pub.stop();
}

static void test_md_publish_consume() {
  MdRingConfig cfg;
  cfg.name = "ull_test_md_" + std::to_string(::getpid());
  MdRingPublisher pub(cfg);
  CHECK(pub.start());
  MdRingConsumer cons(cfg);
  CHECK(cons.attach());

  MdTick tick;
  tick.instrument = "BTC-PERPETUAL";
  tick.bid = 100.0;
  tick.ask = 101.0;
  CHECK(pub.try_publish(tick));
  CHECK(cons.wait(200));
  auto got = cons.try_consume();
  CHECK(got.has_value());
  CHECK(got->instrument == "BTC-PERPETUAL");
  CHECK(got->bid == 100.0);
  CHECK(got->ask == 101.0);
  CHECK(got->mid == 100.5);
  pub.stop();
}

static void test_futex_wake() {
  NotifyRingConfig cfg;
  cfg.name = "ull_test_wake_" + std::to_string(::getpid());
  NotifyPublisher pub(cfg);
  CHECK(pub.start());
  NotifyConsumer cons(cfg);
  CHECK(cons.attach());

  std::atomic<bool> woken{false};
  std::thread waiter([&] {
    if (cons.wait(1000)) {
      woken = true;
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  NotifyEvent ev;
  ev.kind = NotifyKind::Ticker;
  ev.hint = "wake";
  CHECK(pub.try_publish(ev));
  waiter.join();
  CHECK(woken.load());
  pub.stop();
}

int main() {
  test_spsc_roundtrip();
  test_spsc_magic_mismatch();
  test_notify_publish_consume();
  test_md_publish_consume();
  test_futex_wake();
  std::puts("test_shm_rings OK");
  return 0;
}
