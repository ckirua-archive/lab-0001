#include "deribit_gateway/hot_control.hpp"

#include "deribit_gateway/env.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace deribit::gateway {
namespace {

#pragma pack(push, 1)
struct HotCtrlInstRaw {
  char instrument[kHotCtrlNameBytes];
  std::uint8_t enabled;
  std::uint8_t n_bid_layers;
  std::uint8_t n_ask_layers;
  std::uint8_t pad0;
  double half_spread_bps;
  double reservation_bps;
  double layer_step_bps;
  double clip_amount;
  double tick_size;
};

struct HotCtrlHeaderRaw {
  std::uint32_t magic;
  std::uint16_t schema;
  std::uint16_t version;
  std::uint64_t seq;
  std::uint64_t ts_ns;
  std::uint8_t master_enabled;
  std::uint8_t pause;
  std::uint8_t post_only;
  std::uint8_t n_instruments;
  float requote_min_ms;
  float tick_eps;
  std::uint8_t reserved[40];
};
#pragma pack(pop)

static_assert(sizeof(HotCtrlHeaderRaw) == 76, "HotCtrlHeaderRaw size");
static_assert(sizeof(HotCtrlInstRaw) == 92, "HotCtrlInstRaw size");

}  // namespace

std::string hot_ctrl_shm_name_from_env() {
  return getenv_string("DERIBIT_MM_HOT_CTRL_SHM", "deribit_mm_hot_ctrl");
}

std::size_t hot_ctrl_shm_bytes() {
  return sizeof(HotCtrlHeaderRaw) + kHotCtrlMaxInstruments * sizeof(HotCtrlInstRaw);
}

HotControlWriter::HotControlWriter(std::string name)
    : name_(name.empty() ? hot_ctrl_shm_name_from_env() : std::move(name)) {}

HotControlWriter::~HotControlWriter() { close(false); }

bool HotControlWriter::open(bool create) {
  if (map_) {
    return true;
  }
  map_bytes_ = hot_ctrl_shm_bytes();
  int flags = O_RDWR;
  if (create) {
    flags |= O_CREAT;
  }
  fd_ = ::shm_open(name_.c_str(), flags, 0660);
  if (fd_ < 0) {
    std::fprintf(stderr, "[hot_ctrl] shm_open(%s) failed errno=%d\n", name_.c_str(), errno);
    return false;
  }
  if (create) {
    if (::ftruncate(fd_, static_cast<off_t>(map_bytes_)) != 0) {
      std::fprintf(stderr, "[hot_ctrl] ftruncate failed errno=%d\n", errno);
      ::close(fd_);
      fd_ = -1;
      return false;
    }
  }
  map_ = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  if (map_ == MAP_FAILED) {
    std::fprintf(stderr, "[hot_ctrl] mmap failed errno=%d\n", errno);
    map_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    return false;
  }
  auto* hdr = static_cast<HotCtrlHeaderRaw*>(map_);
  if (create && hdr->magic != kHotCtrlMagic) {
    std::memset(map_, 0, map_bytes_);
    hdr->magic = kHotCtrlMagic;
    hdr->schema = kHotCtrlSchema;
    hdr->version = 0;
    hdr->post_only = 1;
    hdr->requote_min_ms = 400.0f;
    hdr->tick_eps = 1.0f;
  }
  return true;
}

void HotControlWriter::close(bool unlink) {
  if (map_ && map_ != MAP_FAILED) {
    ::munmap(map_, map_bytes_);
    map_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  if (unlink) {
    ::shm_unlink(name_.c_str());
  }
}

bool HotControlWriter::publish(const HotControlSnapshot& snap) {
  if (!map_) {
    return false;
  }
  auto* hdr = static_cast<HotCtrlHeaderRaw*>(map_);
  auto* insts = reinterpret_cast<HotCtrlInstRaw*>(static_cast<char*>(map_) + sizeof(HotCtrlHeaderRaw));

  const std::size_t n = std::min(snap.instruments.size(), kHotCtrlMaxInstruments);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& src = snap.instruments[i];
    HotCtrlInstRaw& dst = insts[i];
    std::memset(&dst, 0, sizeof(dst));
    const std::size_t len = std::min(src.instrument.size(), kHotCtrlNameBytes - 1);
    std::memcpy(dst.instrument, src.instrument.data(), len);
    dst.enabled = src.enabled ? 1 : 0;
    dst.n_bid_layers = src.n_bid_layers;
    dst.n_ask_layers = src.n_ask_layers;
    dst.half_spread_bps = src.half_spread_bps;
    dst.reservation_bps = src.reservation_bps;
    dst.layer_step_bps = src.layer_step_bps;
    dst.clip_amount = src.clip_amount;
    dst.tick_size = src.tick_size > 0 ? src.tick_size : 0.5;
  }
  for (std::size_t i = n; i < kHotCtrlMaxInstruments; ++i) {
    std::memset(&insts[i], 0, sizeof(insts[i]));
  }

  hdr->magic = kHotCtrlMagic;
  hdr->schema = kHotCtrlSchema;
  hdr->version = 0;
  hdr->ts_ns = snap.ts_ns;
  hdr->master_enabled = snap.master_enabled ? 1 : 0;
  hdr->pause = snap.pause ? 1 : 0;
  hdr->post_only = snap.post_only ? 1 : 0;
  hdr->n_instruments = static_cast<std::uint8_t>(n);
  hdr->requote_min_ms = static_cast<float>(snap.requote_min_ms);
  hdr->tick_eps = static_cast<float>(snap.tick_eps);
  // Seq last so readers see a coherent frame (best-effort; no seqlock yet).
  hdr->seq = snap.seq != 0 ? snap.seq : (hdr->seq + 1);
  return true;
}

HotControlReader::HotControlReader(std::string name)
    : name_(name.empty() ? hot_ctrl_shm_name_from_env() : std::move(name)) {}

HotControlReader::~HotControlReader() { detach(); }

bool HotControlReader::attach() {
  if (map_) {
    return true;
  }
  map_bytes_ = hot_ctrl_shm_bytes();
  fd_ = ::shm_open(name_.c_str(), O_RDONLY, 0660);
  if (fd_ < 0) {
    return false;
  }
  map_ = ::mmap(nullptr, map_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    return false;
  }
  return true;
}

void HotControlReader::detach() {
  if (map_ && map_ != MAP_FAILED) {
    ::munmap(map_, map_bytes_);
    map_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

std::optional<HotControlSnapshot> HotControlReader::try_read() const {
  if (!map_) {
    return std::nullopt;
  }
  const auto* hdr = static_cast<const HotCtrlHeaderRaw*>(map_);
  if (hdr->magic != kHotCtrlMagic || hdr->schema != kHotCtrlSchema) {
    return std::nullopt;
  }
  HotControlSnapshot out;
  out.seq = hdr->seq;
  out.ts_ns = hdr->ts_ns;
  out.master_enabled = hdr->master_enabled != 0;
  out.pause = hdr->pause != 0;
  out.post_only = hdr->post_only != 0;
  out.requote_min_ms = hdr->requote_min_ms > 0 ? hdr->requote_min_ms : 400.0;
  out.tick_eps = hdr->tick_eps > 0 ? hdr->tick_eps : 1.0;
  const auto* insts =
      reinterpret_cast<const HotCtrlInstRaw*>(static_cast<const char*>(map_) + sizeof(HotCtrlHeaderRaw));
  const std::size_t n = std::min<std::size_t>(hdr->n_instruments, kHotCtrlMaxInstruments);
  out.instruments.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& src = insts[i];
    HotInstrumentParams ip;
    ip.instrument.assign(src.instrument, strnlen(src.instrument, kHotCtrlNameBytes));
    ip.enabled = src.enabled != 0;
    ip.half_spread_bps = src.half_spread_bps;
    ip.reservation_bps = src.reservation_bps;
    ip.layer_step_bps = src.layer_step_bps;
    ip.clip_amount = src.clip_amount;
    ip.tick_size = src.tick_size > 0 ? src.tick_size : 0.5;
    ip.n_bid_layers = src.n_bid_layers ? src.n_bid_layers : 1;
    ip.n_ask_layers = src.n_ask_layers ? src.n_ask_layers : 1;
    if (ip.n_bid_layers > kHotCtrlMaxLayers) {
      ip.n_bid_layers = static_cast<std::uint8_t>(kHotCtrlMaxLayers);
    }
    if (ip.n_ask_layers > kHotCtrlMaxLayers) {
      ip.n_ask_layers = static_cast<std::uint8_t>(kHotCtrlMaxLayers);
    }
    out.instruments.push_back(std::move(ip));
  }
  return out;
}

}  // namespace deribit::gateway
