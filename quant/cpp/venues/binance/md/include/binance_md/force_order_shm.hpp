#pragma once
#include "binance_md/force_order.hpp"
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace binance::md {

inline constexpr std::uint16_t kForceOrderSchemaId = 10;
inline constexpr std::uint16_t kForceOrderSchemaVersion = 0;
inline constexpr std::size_t kForceOrderSymbolBytes = 24;
inline constexpr std::size_t kForceOrderEventBytes = 96;

struct ForceOrderRingConfig {
  std::string name;
  std::uint32_t slot_count = 1024;
  std::uint32_t slot_size = 128;
};

class ForceOrderPublisher {
 public:
  explicit ForceOrderPublisher(ForceOrderRingConfig cfg = {});
  ~ForceOrderPublisher();
  ForceOrderPublisher(const ForceOrderPublisher&) = delete;
  ForceOrderPublisher& operator=(const ForceOrderPublisher&) = delete;
  bool start();
  bool start_with(ForceOrderRingConfig cfg);
  void stop();
  bool active() const { return active_; }
  bool try_publish(const ForceOrderEvent& ev);
  std::uint64_t drop_count() const { return drops_.load(std::memory_order_relaxed); }
  std::uint64_t publish_count() const { return publishes_.load(std::memory_order_relaxed); }

 private:
  ForceOrderRingConfig cfg_;
  std::unique_ptr<ull::SpscRing> ring_;
  std::atomic<std::uint64_t> seq_{0};
  std::atomic<std::uint64_t> drops_{0};
  std::atomic<std::uint64_t> publishes_{0};
  bool active_ = false;
};

class ForceOrderConsumer {
 public:
  explicit ForceOrderConsumer(ForceOrderRingConfig cfg = {});
  ~ForceOrderConsumer();
  ForceOrderConsumer(const ForceOrderConsumer&) = delete;
  ForceOrderConsumer& operator=(const ForceOrderConsumer&) = delete;
  bool attach();
  void detach();
  bool attached() const { return attached_; }
  std::optional<ForceOrderEvent> try_consume();
  std::vector<ForceOrderEvent> drain(std::size_t max_n = 64);
  bool wait(int timeout_ms);

 private:
  ForceOrderRingConfig cfg_;
  std::unique_ptr<ull::SpscRing> ring_;
  bool attached_ = false;
};

ForceOrderRingConfig force_order_ring_config_from_env();
bool force_order_shm_enabled_from_env();
ForceOrderPublisher& shared_force_order_publisher();
bool start_shared_force_order_publisher();
void stop_shared_force_order_publisher();
bool try_publish_force_order(const ForceOrderEvent& ev);

}  // namespace binance::md
