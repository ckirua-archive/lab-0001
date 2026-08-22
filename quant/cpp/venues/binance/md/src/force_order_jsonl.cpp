#include "binance_md/force_order_jsonl.hpp"
#include "ull/env.hpp"
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace binance::md {
namespace {

std::string iso_utc_from_ns(std::uint64_t ns) {
  if (ns == 0) {
    using clock = std::chrono::system_clock;
    ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch())
            .count());
  }
  const std::time_t sec = static_cast<std::time_t>(ns / 1'000'000'000ULL);
  const auto ms = (ns / 1'000'000ULL) % 1000ULL;
  std::tm tm{};
  gmtime_r(&sec, &tm);
  std::ostringstream oss;
  oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S") << '.' << std::setfill('0') << std::setw(3)
      << ms << 'Z';
  return oss.str();
}

}  // namespace

std::string force_order_jsonl_path_from_env() {
  auto resolve = [](const std::string& raw) -> std::string {
    std::string lower = raw;
    for (char& c : lower) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (lower.empty() || lower == "0" || lower == "off" || lower == "false" || lower == "no" ||
        lower == "none" || lower == "disabled") {
      return {};
    }
    if (lower == "1" || lower == "on" || lower == "true" || lower == "yes" ||
        lower == "default") {
      return std::string(kDefaultForceOrderJsonlPath);
    }
    return raw;
  };
  if (auto v = ull::getenv_string(ull::env_name("JSONL"))) {
    return resolve(*v);
  }
  if (auto v = ull::getenv_string(ull::env_name("JSONL_PATH"))) {
    return resolve(*v);
  }
  return std::string(kDefaultForceOrderJsonlPath);
}

ForceOrderJsonlWriter::ForceOrderJsonlWriter(std::string path) : path_(std::move(path)) {
  if (path_.empty()) return;
  try {
    std::filesystem::path p(path_);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  } catch (...) {
  }
  fh_ = std::fopen(path_.c_str(), "a");
  if (!fh_) {
    std::fprintf(stderr, "[binance-md-cpp] JSONL open failed path=%s\n", path_.c_str());
  } else {
    std::fprintf(stderr, "[binance-md-cpp] JSONL append path=%s\n", path_.c_str());
  }
}

ForceOrderJsonlWriter::~ForceOrderJsonlWriter() {
  if (fh_) {
    std::fclose(fh_);
    fh_ = nullptr;
  }
}

bool ForceOrderJsonlWriter::append(const ForceOrderEvent& ev) {
  if (!fh_) return false;
  const std::uint64_t recv_ns = ev.recv_ns ? ev.recv_ns : ev.ts_ns;
  const double recv_ts = static_cast<double>(recv_ns) / 1e9;
  const std::uint64_t event_ms = ev.ts_ns / 1'000'000ULL;
  // Uppercase side for Binance forceOrder parity (SELL/BUY).
  const char* S = (ev.side == ForceSide::Buy) ? "BUY" : "SELL";
  const std::string ts = iso_utc_from_ns(recv_ns);
  char line[1024];
  const int n = std::snprintf(
      line, sizeof(line),
      "{\"ts\":\"%s\",\"ts_epoch\":%.6f,\"recv_ts\":%.6f,\"src\":\"%s_forceOrder\","
      "\"event\":{\"e\":\"forceOrder\",\"E\":%llu,\"o\":{\"s\":\"%s\",\"S\":\"%s\","
      "\"ap\":\"%.10g\",\"z\":\"%.10g\",\"T\":%llu}}}\n",
      ts.c_str(), recv_ts, recv_ts, force_source_name(ev.source),
      static_cast<unsigned long long>(event_ms), ev.symbol.c_str(), S, ev.price, ev.qty,
      static_cast<unsigned long long>(event_ms));
  if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(line)) return false;
  std::lock_guard lock(mu_);
  if (std::fwrite(line, 1, static_cast<std::size_t>(n), fh_) != static_cast<std::size_t>(n)) {
    return false;
  }
  std::fflush(fh_);
  return true;
}

ForceOrderJsonlWriter& shared_force_order_jsonl_writer() {
  static ForceOrderJsonlWriter writer(force_order_jsonl_path_from_env());
  return writer;
}

bool try_append_force_order_jsonl(const ForceOrderEvent& ev) {
  return shared_force_order_jsonl_writer().append(ev);
}

}  // namespace binance::md
