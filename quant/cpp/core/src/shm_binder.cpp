/** Shared implementation behind the venue C ABI binders (see ull/shm_binder.hpp). */

#include "ull/shm_binder.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace ull::binder {

namespace {

thread_local std::string g_last_error;
std::mutex g_notify_mu;
std::mutex g_md_mu;
std::unique_ptr<NotifyConsumer> g_notify;
std::unique_ptr<MdRingConsumer> g_md;

void set_err(const char* msg) { g_last_error = msg ? msg : ""; }

}  // namespace

const char* last_error() { return g_last_error.c_str(); }

int notify_open(const char* name) {
  std::lock_guard lock(g_notify_mu);
  NotifyRingConfig cfg = notify_ring_config_from_env();
  if (name && name[0]) {
    cfg.name = name;
  }
  g_notify = std::make_unique<NotifyConsumer>(cfg);
  if (!g_notify->attach()) {
    set_err("notify attach failed");
    g_notify.reset();
    return 0;
  }
  set_err("");
  return 1;
}

void notify_close() {
  std::lock_guard lock(g_notify_mu);
  if (g_notify) {
    g_notify->detach();
  }
  g_notify.reset();
}

int notify_attached() {
  std::lock_guard lock(g_notify_mu);
  return g_notify && g_notify->attached() ? 1 : 0;
}

int notify_wait(int timeout_ms) {
  std::lock_guard lock(g_notify_mu);
  if (!g_notify || !g_notify->attached()) {
    return 0;
  }
  return g_notify->wait(timeout_ms) ? 1 : 0;
}

int notify_poll_json(char* buf, unsigned buf_len, unsigned max_n) {
  if (!buf || buf_len < 3) {
    return -1;
  }
  std::lock_guard lock(g_notify_mu);
  if (!g_notify || !g_notify->attached()) {
    std::snprintf(buf, buf_len, "[]");
    return 0;
  }
  const auto events = g_notify->drain(max_n == 0 ? 64 : max_n);
  std::string json = "[";
  for (std::size_t i = 0; i < events.size(); ++i) {
    if (i) {
      json += ',';
    }
    const auto& e = events[i];
    char item[512];
    std::snprintf(item, sizeof(item),
                  "{\"kind\":\"%s\",\"seq\":%llu,\"ts_ns\":%llu,\"hint\":\"",
                  notify_kind_name(e.kind),
                  static_cast<unsigned long long>(e.seq),
                  static_cast<unsigned long long>(e.ts_ns));
    json += item;
    for (char c : e.hint) {
      if (c == '"' || c == '\\') {
        json += '\\';
      }
      if (static_cast<unsigned char>(c) >= 32) {
        json += c;
      }
    }
    json += "\"}";
  }
  json += ']';
  if (json.size() + 1 > buf_len) {
    set_err("notify poll buffer too small");
    return -1;
  }
  std::memcpy(buf, json.data(), json.size() + 1);
  return static_cast<int>(events.size());
}

int md_open(const char* name) {
  std::lock_guard lock(g_md_mu);
  MdRingConfig cfg = md_ring_config_from_env();
  if (name && name[0]) {
    cfg.name = name;
  }
  g_md = std::make_unique<MdRingConsumer>(cfg);
  if (!g_md->attach()) {
    set_err("md attach failed");
    g_md.reset();
    return 0;
  }
  set_err("");
  return 1;
}

void md_close() {
  std::lock_guard lock(g_md_mu);
  if (g_md) {
    g_md->detach();
  }
  g_md.reset();
}

int md_attached() {
  std::lock_guard lock(g_md_mu);
  return g_md && g_md->attached() ? 1 : 0;
}

int md_wait(int timeout_ms) {
  std::lock_guard lock(g_md_mu);
  if (!g_md || !g_md->attached()) {
    return 0;
  }
  return g_md->wait(timeout_ms) ? 1 : 0;
}

int md_poll_json(char* buf, unsigned buf_len, unsigned max_n) {
  if (!buf || buf_len < 3) {
    return -1;
  }
  std::lock_guard lock(g_md_mu);
  if (!g_md || !g_md->attached()) {
    std::snprintf(buf, buf_len, "[]");
    return 0;
  }
  const auto ticks = g_md->drain(max_n == 0 ? 64 : max_n);
  std::string json = "[";
  for (std::size_t i = 0; i < ticks.size(); ++i) {
    if (i) {
      json += ',';
    }
    const auto& t = ticks[i];
    char item[512];
    std::snprintf(item, sizeof(item),
                  "{\"instrument\":\"%s\",\"bid\":%.10g,\"ask\":%.10g,\"mid\":%.10g,"
                  "\"seq\":%llu,\"ts_ns\":%llu}",
                  t.instrument.c_str(), t.bid, t.ask, t.mid,
                  static_cast<unsigned long long>(t.seq),
                  static_cast<unsigned long long>(t.ts_ns));
    json += item;
  }
  json += ']';
  if (json.size() + 1 > buf_len) {
    set_err("md poll buffer too small");
    return -1;
  }
  std::memcpy(buf, json.data(), json.size() + 1);
  return static_cast<int>(ticks.size());
}

}  // namespace ull::binder
