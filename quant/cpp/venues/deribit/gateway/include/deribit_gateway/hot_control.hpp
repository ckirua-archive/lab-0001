#pragma once

/**
 * Wave 3 — Python→C++ hot-requote control plane over POSIX shm.
 *
 * Python deribit_mm publishes risk/α params (half-spread, clips, instrument set);
 * the in-gateway HotRequoter applies them on MD wakes. Not a full AS port.
 *
 * Ring name default: deribit_mm_hot_ctrl (override DERIBIT_MM_HOT_CTRL_SHM).
 */

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace deribit::gateway {

inline constexpr std::uint32_t kHotCtrlMagic = 0x44425448;  // "HDBT" LE
inline constexpr std::uint16_t kHotCtrlSchema = 1;
inline constexpr std::size_t kHotCtrlMaxInstruments = 16;
inline constexpr std::size_t kHotCtrlNameBytes = 48;
inline constexpr std::size_t kHotCtrlMaxLayers = 4;

struct HotInstrumentParams {
  std::string instrument;
  bool enabled{false};
  double half_spread_bps{0.0};
  double reservation_bps{0.0};  // mid skew: bid/ask around mid*(1+res/1e4)
  double layer_step_bps{0.0};
  double clip_amount{0.0};  // Deribit contracts per layer
  double tick_size{0.5};
  std::uint8_t n_bid_layers{1};
  std::uint8_t n_ask_layers{1};
};

struct HotControlSnapshot {
  std::uint64_t seq{0};
  std::uint64_t ts_ns{0};
  bool master_enabled{false};
  bool pause{false};  // risk pause — cancel path left to Python
  bool post_only{true};
  double requote_min_ms{400.0};
  double tick_eps{1.0};
  std::vector<HotInstrumentParams> instruments;
};

/** Writer (Python via ctypes / tests). Creates or maps the shm. */
class HotControlWriter {
 public:
  explicit HotControlWriter(std::string name = {});
  ~HotControlWriter();

  HotControlWriter(const HotControlWriter&) = delete;
  HotControlWriter& operator=(const HotControlWriter&) = delete;

  bool open(bool create = true);
  void close(bool unlink = false);
  bool active() const { return map_ != nullptr; }

  bool publish(const HotControlSnapshot& snap);

  const std::string& name() const { return name_; }

 private:
  std::string name_;
  int fd_{-1};
  void* map_{nullptr};
  std::size_t map_bytes_{0};
};

/** Reader (gateway hot-requote thread). Attach-only. */
class HotControlReader {
 public:
  explicit HotControlReader(std::string name = {});
  ~HotControlReader();

  HotControlReader(const HotControlReader&) = delete;
  HotControlReader& operator=(const HotControlReader&) = delete;

  bool attach();
  void detach();
  bool attached() const { return map_ != nullptr; }

  /** Latest snapshot; nullopt if unattached or magic mismatch. */
  std::optional<HotControlSnapshot> try_read() const;

  const std::string& name() const { return name_; }

 private:
  std::string name_;
  int fd_{-1};
  void* map_{nullptr};
  std::size_t map_bytes_{0};
};

std::string hot_ctrl_shm_name_from_env();
std::size_t hot_ctrl_shm_bytes();

}  // namespace deribit::gateway
