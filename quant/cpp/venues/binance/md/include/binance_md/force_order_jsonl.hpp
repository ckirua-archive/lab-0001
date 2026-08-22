#pragma once
#include "binance_md/force_order.hpp"
#include <mutex>
#include <string>

namespace binance::md {

/** Default soak path under kraken_mm research/out. */
inline constexpr const char* kDefaultForceOrderJsonlPath =
    "/home/dev/dev/lab/quant/python/strategies/kraken_mm/research/out/"
    "binance_md_force_orders.jsonl";

/**
 * Append-only JSONL path.
 * ``BINANCE_MD_JSONL`` (or ``BINANCE_MD_JSONL_PATH``): unset → default path;
 * ``0`` / ``off`` / ``none`` → disabled; otherwise filesystem path.
 */
std::string force_order_jsonl_path_from_env();

/** Thread-safe append of one forceOrder-shaped row for Python ingest. */
class ForceOrderJsonlWriter {
 public:
  explicit ForceOrderJsonlWriter(std::string path);
  ~ForceOrderJsonlWriter();
  ForceOrderJsonlWriter(const ForceOrderJsonlWriter&) = delete;
  ForceOrderJsonlWriter& operator=(const ForceOrderJsonlWriter&) = delete;
  bool active() const { return !path_.empty() && fh_ != nullptr; }
  bool append(const ForceOrderEvent& ev);
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  FILE* fh_{nullptr};
  std::mutex mu_;
};

ForceOrderJsonlWriter& shared_force_order_jsonl_writer();
bool try_append_force_order_jsonl(const ForceOrderEvent& ev);

}  // namespace binance::md
