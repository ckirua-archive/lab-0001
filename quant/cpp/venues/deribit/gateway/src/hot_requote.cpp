#include "deribit_gateway/hot_requote.hpp"

#include "deribit_gateway/env.hpp"
#include "deribit_gateway/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace deribit::gateway {

bool HotRequoter::enabled_from_env() {
  return getenv_bool("DERIBIT_GATEWAY_HOT_REQUOTE", false);
}

bool HotRequoter::live_from_env() {
  return getenv_bool("DERIBIT_GATEWAY_HOT_REQUOTE_LIVE", false);
}

HotRequoter::HotRequoter(std::shared_ptr<DeribitWsClient> ws) : ws_(std::move(ws)) {
  live_oe_ = live_from_env();
}

HotRequoter::~HotRequoter() { stop(); }

void HotRequoter::start() {
  if (running_.exchange(true)) {
    return;
  }
  stop_ = false;
  if (!ctrl_.attach()) {
    std::fprintf(stderr,
                 "[hot_requote] control shm attach deferred name=%s (Python publishes later)\n",
                 ctrl_.name().c_str());
  } else {
    std::fprintf(stderr, "[hot_requote] control shm attached name=%s live_oe=%d\n",
                 ctrl_.name().c_str(), live_oe_ ? 1 : 0);
  }
  thread_ = std::thread([this] { thread_main(); });
}

void HotRequoter::stop() {
  if (!running_.exchange(false)) {
    return;
  }
  stop_ = true;
  cv_.notify_all();
  if (thread_.joinable()) {
    thread_.join();
  }
  ctrl_.detach();
}

void HotRequoter::wake(std::string_view instrument_hint, std::uint64_t wake_ns) {
  if (!running_.load(std::memory_order_acquire)) {
    return;
  }
  const std::uint64_t ns = wake_ns != 0 ? wake_ns : tsc_now_ns();
  {
    std::lock_guard lock(mu_);
    pending_ = true;
    if (!instrument_hint.empty()) {
      pending_hint_.assign(instrument_hint.data(), instrument_hint.size());
    }
    pending_wake_ns_ = ns;
  }
  cv_.notify_one();
  MetricsRegistry::instance().inc_counter("hot.wake");
}

void HotRequoter::thread_main() {
  std::fprintf(stderr, "[hot_requote] thread started dry=%d\n", live_oe_ ? 0 : 1);
  while (!stop_) {
    std::string hint;
    std::uint64_t wake_ns = 0;
    {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, std::chrono::milliseconds(200), [this] {
        return stop_.load(std::memory_order_relaxed) || pending_;
      });
      if (stop_) {
        break;
      }
      if (!pending_) {
        // Retry control attach periodically.
        if (!ctrl_.attached()) {
          (void)ctrl_.attach();
        }
        continue;
      }
      pending_ = false;
      hint = pending_hint_;
      wake_ns = pending_wake_ns_;
      pending_hint_.clear();
    }
    try {
      process_wake(hint, wake_ns);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[hot_requote] cycle error: %s\n", ex.what());
      MetricsRegistry::instance().inc_counter("hot.error");
    }
  }
  std::fprintf(stderr, "[hot_requote] thread stopped\n");
}

void HotRequoter::process_wake(const std::string& hint, std::uint64_t wake_ns) {
  if (!ctrl_.attached()) {
    (void)ctrl_.attach();
  }
  auto snap = ctrl_.try_read();
  if (!snap || !snap->master_enabled || snap->pause) {
    MetricsRegistry::instance().inc_counter("hot.skip_ctrl");
    return;
  }
  {
    std::lock_guard lock(stats_mu_);
    ++wakes_;
    ctrl_seq_ = snap->seq;
  }

  ScopedTimer decision_timer("hot.wake_to_decision");

  for (const auto& ip : snap->instruments) {
    if (!ip.enabled || ip.instrument.empty()) {
      continue;
    }
    if (!hint.empty() && hint != ip.instrument) {
      // Coalesce: only requote the hinted name when present in control set.
      // Empty hint → all enabled instruments.
      continue;
    }
    // Per-instrument min gap.
    {
      std::lock_guard lock(stats_mu_);
      auto it = last_quote_ns_.find(ip.instrument);
      if (it != last_quote_ns_.end()) {
        const double elapsed_ms =
            static_cast<double>(wake_ns - it->second) / 1'000'000.0;
        if (elapsed_ms < snap->requote_min_ms) {
          ++skips_;
          MetricsRegistry::instance().inc_counter("hot.skip_min_ms");
          continue;
        }
      }
    }
    requote_instrument(ip, *snap, wake_ns);
  }

  {
    std::lock_guard lock(stats_mu_);
    ++cycles_;
  }
}

double HotRequoter::round_to_tick(double px, double tick) const {
  if (!(tick > 0.0) || !std::isfinite(px)) {
    return px;
  }
  return std::round(px / tick) * tick;
}

bool HotRequoter::within_tick(double opx, double oamt, double px, double amt, double tick) const {
  const double eps = tick > 0 ? tick : 0.5;
  if (std::fabs(opx - px) > eps + 1e-9) {
    return false;
  }
  if (std::fabs(oamt - amt) > 0.5 + 1e-9) {
    return false;
  }
  return true;
}

void HotRequoter::emit_oe(const std::string& method, const nlohmann::json& params,
                          std::uint64_t wake_ns) {
  const bool do_live = live_oe_ && live_orders_enabled();
  if (!do_live) {
    static const bool verbose = getenv_bool("DERIBIT_GATEWAY_HOT_REQUOTE_VERBOSE", false);
    if (verbose) {
      std::fprintf(stderr, "[hot_requote] dry %s params=%s\n", method.c_str(), params.dump().c_str());
    }
    if (method == "edit") {
      std::lock_guard lock(stats_mu_);
      ++dry_edits_;
    } else {
      std::lock_guard lock(stats_mu_);
      ++dry_places_;
    }
    MetricsRegistry::instance().inc_counter(method == "edit" ? "hot.dry_edit" : "hot.dry_place");
    if (wake_ns != 0) {
      MetricsRegistry::instance().record_ns("hot.wake_to_ack", tsc_now_ns() - wake_ns);
    }
    return;
  }
  if (!ws_) {
    return;
  }
  ScopedTimer oe_timer(method == "edit" ? "hot.oe.edit" : (method == "buy" ? "hot.oe.buy" : "hot.oe.sell"));
  try {
    if (method == "edit") {
      (void)ws_->edit(params);
      std::lock_guard lock(stats_mu_);
      ++live_edits_;
    } else if (method == "buy") {
      (void)ws_->buy(params);
      std::lock_guard lock(stats_mu_);
      ++live_places_;
    } else if (method == "sell") {
      (void)ws_->sell(params);
      std::lock_guard lock(stats_mu_);
      ++live_places_;
    }
    MetricsRegistry::instance().inc_counter(method == "edit" ? "hot.live_edit" : "hot.live_place");
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[hot_requote] LIVE %s failed: %s\n", method.c_str(), ex.what());
    MetricsRegistry::instance().inc_counter("hot.oe_error");
  }
  if (wake_ns != 0) {
    MetricsRegistry::instance().record_ns("hot.wake_to_ack", tsc_now_ns() - wake_ns);
  }
}

void HotRequoter::requote_instrument(const HotInstrumentParams& ip, const HotControlSnapshot& ctrl,
                                     std::uint64_t wake_ns) {
  if (!ws_ || ip.clip_amount <= 0.0 || ip.half_spread_bps < 0.0) {
    return;
  }
  auto bbo = ws_->cache().get_bbo(ip.instrument);
  if (!bbo || !bbo->bid || !bbo->ask) {
    MetricsRegistry::instance().inc_counter("hot.skip_no_bbo");
    return;
  }
  const double mid = 0.5 * (*bbo->bid + *bbo->ask);
  if (!(mid > 0.0)) {
    return;
  }
  const double fair = mid * (1.0 + ip.reservation_bps / 10'000.0);
  const double tick = ip.tick_size > 0 ? ip.tick_size : 0.5;
  const double tick_gate = tick * (ctrl.tick_eps > 0 ? ctrl.tick_eps : 1.0);

  std::vector<std::pair<double, double>> want_bids;  // px, amt
  std::vector<std::pair<double, double>> want_asks;
  const int nb = std::max(1, static_cast<int>(ip.n_bid_layers));
  const int na = std::max(1, static_cast<int>(ip.n_ask_layers));
  for (int i = 0; i < nb; ++i) {
    const double hs = ip.half_spread_bps + static_cast<double>(i) * ip.layer_step_bps;
    const double px = round_to_tick(fair * (1.0 - hs / 10'000.0), tick);
    if (px > 0) {
      want_bids.emplace_back(px, ip.clip_amount);
    }
  }
  for (int i = 0; i < na; ++i) {
    const double hs = ip.half_spread_bps + static_cast<double>(i) * ip.layer_step_bps;
    const double px = round_to_tick(fair * (1.0 + hs / 10'000.0), tick);
    if (px > 0) {
      want_asks.emplace_back(px, ip.clip_amount);
    }
  }

  auto resting = ws_->cache().open_orders(ip.instrument);
  std::vector<OpenOrder> buys;
  std::vector<OpenOrder> sells;
  for (const auto& o : resting) {
    if (!o.is_open()) {
      continue;
    }
    if (o.direction == "buy") {
      buys.push_back(o);
    } else if (o.direction == "sell") {
      sells.push_back(o);
    }
  }
  std::sort(buys.begin(), buys.end(),
            [](const OpenOrder& a, const OpenOrder& b) { return a.price > b.price; });
  std::sort(sells.begin(), sells.end(),
            [](const OpenOrder& a, const OpenOrder& b) { return a.price < b.price; });

  auto reconcile = [&](const char* side, std::vector<std::pair<double, double>>& want,
                       std::vector<OpenOrder>& have) {
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double px = want[i].first;
      const double amt = want[i].second;
      if (i < have.size()) {
        const auto& o = have[i];
        if (within_tick(o.price, o.amount, px, amt, tick_gate)) {
          continue;
        }
        if (!o.order_id.empty()) {
          nlohmann::json params = {{"order_id", o.order_id}, {"amount", amt}, {"price", px}};
          emit_oe("edit", params, wake_ns);
          continue;
        }
      }
      nlohmann::json params = {{"instrument_name", ip.instrument},
                               {"amount", amt},
                               {"type", "limit"},
                               {"price", px},
                               {"post_only", ctrl.post_only}};
      emit_oe(side, params, wake_ns);
    }
    // Excess cancels left to Python risk path in dry MVP (avoid fighting LIVE Python).
  };

  reconcile("buy", want_bids, buys);
  reconcile("sell", want_asks, sells);

  {
    std::lock_guard lock(stats_mu_);
    last_quote_ns_[ip.instrument] = wake_ns != 0 ? wake_ns : tsc_now_ns();
  }
  MetricsRegistry::instance().inc_counter("hot.requote");
}

nlohmann::json HotRequoter::status_json() const {
  std::lock_guard lock(stats_mu_);
  return nlohmann::json{
      {"enabled", running_.load(std::memory_order_relaxed)},
      {"live_oe", live_oe_},
      {"ctrl_attached", ctrl_.attached()},
      {"ctrl_name", ctrl_.name()},
      {"ctrl_seq", ctrl_seq_},
      {"wakes", wakes_},
      {"cycles", cycles_},
      {"dry_edits", dry_edits_},
      {"dry_places", dry_places_},
      {"live_edits", live_edits_},
      {"live_places", live_places_},
      {"skips", skips_},
  };
}

}  // namespace deribit::gateway
