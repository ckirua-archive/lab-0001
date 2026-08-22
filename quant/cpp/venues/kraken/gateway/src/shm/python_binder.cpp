/** C ABI for Python ctypes binder (Phase 2 shm+SBE client + Phase 6b notify). */

#include "stink_gateway/env.hpp"
#include "stink_gateway/md_shm_ring.hpp"
#include "stink_gateway/shm_notify.hpp"
#include "stink_gateway/shm_rpc.hpp"

#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using stink::gateway::MdRingConsumer;
using stink::gateway::MdRingConfig;
using stink::gateway::MdTick;
using stink::gateway::NotifyConsumer;
using stink::gateway::NotifyEvent;
using stink::gateway::NotifyRingConfig;
using stink::gateway::ShmRpcClient;
using stink::gateway::ShmRpcConfig;
using stink::gateway::md_ring_config_from_env;
using stink::gateway::notify_kind_name;
using stink::gateway::notify_ring_config_from_env;
using stink::gateway::notify_ring_name_for;
using stink::gateway::shm_rpc_config_from_env;

namespace {

std::mutex g_mu;
std::unique_ptr<ShmRpcClient> g_client;
std::unique_ptr<NotifyConsumer> g_notify;
std::unique_ptr<MdRingConsumer> g_md;
thread_local std::string g_last_error;

void set_err(const std::string& msg) { g_last_error = msg; }

ShmRpcConfig cfg_from_c(const char* req, const char* resp, unsigned slots, unsigned slot_size) {
    ShmRpcConfig cfg = shm_rpc_config_from_env();
    if (req && req[0]) cfg.req_name = req;
    if (resp && resp[0]) cfg.resp_name = resp;
    if (slots > 1) cfg.slot_count = slots;
    if (slot_size >= 64) cfg.slot_size = slot_size;
    return cfg;
}

std::string event_to_json(const NotifyEvent& ev) {
    std::string s = "{\"kind\":\"";
    s += notify_kind_name(ev.kind);
    s += "\",\"seq\":";
    s += std::to_string(ev.seq);
    s += ",\"ts_ns\":";
    s += std::to_string(ev.ts_ns);
    s += ",\"hint\":\"";
    for (char c : ev.hint) {
        if (c == '"' || c == '\\') s += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        s += c;
    }
    s += "\"}";
    return s;
}

std::string md_tick_to_json(const MdTick& t) {
    std::string s = "{\"venue\":\"";
    s += t.venue;
    s += "\",\"symbol\":\"";
    for (char c : t.symbol) {
        if (c == '"' || c == '\\') s += '\\';
        s += c;
    }
    s += "\",\"bid\":";
    s += std::to_string(t.bid);
    s += ",\"ask\":";
    s += std::to_string(t.ask);
    s += ",\"mid\":";
    s += std::to_string(t.mid);
    s += ",\"ts_ns\":";
    s += std::to_string(t.ts_ns);
    s += "}";
    return s;
}

}  // namespace

extern "C" {

const char* kraken_shm_last_error(void) { return g_last_error.c_str(); }

int kraken_shm_open(const char* req_name, const char* resp_name, unsigned slots,
                   unsigned slot_size) {
    std::lock_guard lock(g_mu);
    try {
        g_client = std::make_unique<ShmRpcClient>(cfg_from_c(req_name, resp_name, slots, slot_size));
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        g_client.reset();
        return -1;
    }
}

void kraken_shm_close(void) {
    std::lock_guard lock(g_mu);
    g_client.reset();
}

int kraken_shm_notify_open(const char* ring_name) {
    std::lock_guard lock(g_mu);
    try {
        NotifyRingConfig cfg = notify_ring_config_from_env();
        if (ring_name && ring_name[0]) {
            cfg.name = notify_ring_name_for(ring_name);
        }
        g_notify = std::make_unique<NotifyConsumer>(cfg);
        if (!g_notify->attach()) {
            set_err("notify ring attach failed");
            g_notify.reset();
            return -1;
        }
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        g_notify.reset();
        return -1;
    }
}

void kraken_shm_notify_close(void) {
    std::lock_guard lock(g_mu);
    if (g_notify) {
        g_notify->detach();
        g_notify.reset();
    }
}

int kraken_shm_notify_attached(void) {
    std::lock_guard lock(g_mu);
    return (g_notify && g_notify->attached()) ? 1 : 0;
}

/** Drain up to max_n events into a JSON array. Returns event count, or -1 on error. */
int kraken_shm_notify_poll_json(char* out_json, unsigned out_cap, unsigned max_n) {
    std::lock_guard lock(g_mu);
    if (!g_notify || !g_notify->attached()) {
        if (out_json && out_cap > 2) {
            out_json[0] = '[';
            out_json[1] = ']';
            out_json[2] = '\0';
        }
        return 0;
    }
    try {
        const auto events = g_notify->drain(max_n == 0 ? 64 : max_n);
        std::string s = "[";
        for (std::size_t i = 0; i < events.size(); ++i) {
            if (i) s += ",";
            s += event_to_json(events[i]);
        }
        s += "]";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return static_cast<int>(events.size());
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

/** Futex wait then optional drain. Returns 1 if readable/woken, 0 on timeout, -1 on error. */
int kraken_shm_notify_wait(int timeout_ms) {
    NotifyConsumer* consumer = nullptr;
    {
        std::lock_guard lock(g_mu);
        if (!g_notify || !g_notify->attached()) {
            set_err("notify ring not attached");
            return -1;
        }
        consumer = g_notify.get();
    }
    try {
        return consumer->wait(timeout_ms) ? 1 : 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_ping(unsigned long long timestamp_ns, unsigned long long* out_ts_ns, int* out_ok) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->ping(timestamp_ns);
        if (out_ts_ns) *out_ts_ns = r.timestamp_ns;
        if (out_ok) *out_ok = r.ok;
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

/** Write JSON-ish compact dict into out_json (null-terminated). Returns 0 on success. */
int kraken_shm_spot_balance_json(char* out_json, unsigned out_cap) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->spot_balance();
        std::string s = "{";
        for (std::size_t i = 0; i < r.balances.size(); ++i) {
            if (i) s += ",";
            s += "\"";
            s += r.balances[i].asset;
            s += "\":";
            s += std::to_string(r.balances[i].amount);
        }
        s += "}";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_futures_open_orders_json(char* out_json, unsigned out_cap) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->futures_open_orders();
        std::string s = "[";
        for (std::size_t i = 0; i < r.orders.size(); ++i) {
            if (i) s += ",";
            const auto& o = r.orders[i];
            s += "{\"order_id\":\"" + o.order_id + "\",\"symbol\":\"" + o.symbol +
                 "\",\"side\":\"" + o.side + "\",\"qty\":" + std::to_string(o.qty) +
                 ",\"price\":" + std::to_string(o.price) + ",\"cli_ord_id\":\"" + o.cli_ord_id +
                 "\"}";
        }
        s += "]";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return static_cast<int>(r.orders.size());
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_spot_open_orders_json(char* out_json, unsigned out_cap) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->spot_open_orders();
        std::string s = "{";
        for (std::size_t i = 0; i < r.orders.size(); ++i) {
            if (i) s += ",";
            const auto& o = r.orders[i];
            s += "\"" + o.order_id + "\":{\"pair\":\"" + o.symbol + "\",\"type\":\"" + o.side +
                 "\",\"vol\":" + std::to_string(o.qty) + ",\"price\":" + std::to_string(o.price) +
                 ",\"cl_ord_id\":\"" + o.cli_ord_id + "\"}";
        }
        s += "}";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return static_cast<int>(r.orders.size());
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_futures_fills_since_json(int cursor, char* out_json, unsigned out_cap) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->futures_fills_since(cursor);
        std::string s = "{\"cursor\":" + std::to_string(r.cursor) + ",\"fills\":[";
        for (std::size_t i = 0; i < r.fills.size(); ++i) {
            if (i) s += ",";
            const auto& f = r.fills[i];
            s += "{\"seq\":" + std::to_string(f.seq) + ",\"fill_id\":\"" + f.fill_id +
                 "\",\"symbol\":\"" + f.symbol + "\",\"side\":\"" + f.side +
                 "\",\"qty\":" + std::to_string(f.qty) + ",\"price\":" + std::to_string(f.price) +
                 "}";
        }
        s += "]}";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_spot_fills_since_json(int cursor, char* out_json, unsigned out_cap) {
    std::lock_guard lock(g_mu);
    if (!g_client) {
        set_err("shm client not open");
        return -1;
    }
    try {
        auto r = g_client->spot_fills_since(cursor);
        std::string s = "{\"cursor\":" + std::to_string(r.cursor) + ",\"fills\":[";
        for (std::size_t i = 0; i < r.fills.size(); ++i) {
            if (i) s += ",";
            const auto& f = r.fills[i];
            s += "{\"seq\":" + std::to_string(f.seq) + ",\"fill_id\":\"" + f.fill_id +
                 "\",\"pair\":\"" + f.symbol + "\",\"side\":\"" + f.side +
                 "\",\"qty\":" + std::to_string(f.qty) + ",\"price\":" + std::to_string(f.price) +
                 "}";
        }
        s += "]}";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

int kraken_shm_md_open(const char* ring_name) {
    std::lock_guard lock(g_mu);
    try {
        stink::gateway::MdRingConfig cfg = stink::gateway::md_ring_config_from_env();
        if (ring_name && ring_name[0]) cfg.name = ring_name;
        g_md = std::make_unique<MdRingConsumer>(cfg);
        if (!g_md->attach()) {
            set_err("md ring attach failed");
            g_md.reset();
            return -1;
        }
        g_last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        g_md.reset();
        return -1;
    }
}

void kraken_shm_md_close(void) {
    std::lock_guard lock(g_mu);
    if (g_md) {
        g_md->detach();
        g_md.reset();
    }
}

int kraken_shm_md_attached(void) {
    std::lock_guard lock(g_mu);
    return (g_md && g_md->attached()) ? 1 : 0;
}

int kraken_shm_md_poll_json(char* out_json, unsigned out_cap, unsigned max_n) {
    std::lock_guard lock(g_mu);
    if (!g_md || !g_md->attached()) {
        if (out_json && out_cap > 2) {
            out_json[0] = '[';
            out_json[1] = ']';
            out_json[2] = '\0';
        }
        return 0;
    }
    try {
        const auto ticks = g_md->drain(max_n == 0 ? 64 : max_n);
        std::string s = "[";
        for (std::size_t i = 0; i < ticks.size(); ++i) {
            if (i) s += ",";
            s += md_tick_to_json(ticks[i]);
        }
        s += "]";
        if (s.size() + 1 > out_cap) {
            set_err("output buffer too small");
            return -1;
        }
        std::memcpy(out_json, s.data(), s.size() + 1);
        return static_cast<int>(ticks.size());
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}

/** Futex wait on MD ring. Returns 1 if readable/woken, 0 on timeout, -1 on error. */
int kraken_shm_md_wait(int timeout_ms) {
    MdRingConsumer* consumer = nullptr;
    {
        std::lock_guard lock(g_mu);
        if (!g_md || !g_md->attached()) {
            set_err("md ring not attached");
            return -1;
        }
        consumer = g_md.get();
    }
    try {
        return consumer->wait(timeout_ms) ? 1 : 0;
    } catch (const std::exception& e) {
        set_err(e.what());
        return -1;
    }
}


/* Legacy ABI aliases (stink-quoter clients). */
const char* stink_shm_last_error(void) { return kraken_shm_last_error(); }
int stink_shm_open(const char* req_name, const char* resp_name, unsigned slots, unsigned slot_size) {
    return kraken_shm_open(req_name, resp_name, slots, slot_size);
}
void stink_shm_close(void) { kraken_shm_close(); }
int stink_shm_notify_open(const char* ring_name) { return kraken_shm_notify_open(ring_name); }
void stink_shm_notify_close(void) { kraken_shm_notify_close(); }
int stink_shm_notify_attached(void) { return kraken_shm_notify_attached(); }
int stink_shm_notify_poll_json(char* out_json, unsigned out_cap, unsigned max_n) {
    return kraken_shm_notify_poll_json(out_json, out_cap, max_n);
}
int stink_shm_notify_wait(int timeout_ms) { return kraken_shm_notify_wait(timeout_ms); }
int stink_shm_ping(unsigned long long timestamp_ns, unsigned long long* out_ts_ns, int* out_ok) {
    return kraken_shm_ping(timestamp_ns, out_ts_ns, out_ok);
}
int stink_shm_spot_balance_json(char* out_json, unsigned out_cap) {
    return kraken_shm_spot_balance_json(out_json, out_cap);
}
int stink_shm_futures_open_orders_json(char* out_json, unsigned out_cap) {
    return kraken_shm_futures_open_orders_json(out_json, out_cap);
}
int stink_shm_spot_open_orders_json(char* out_json, unsigned out_cap) {
    return kraken_shm_spot_open_orders_json(out_json, out_cap);
}
int stink_shm_futures_fills_since_json(int cursor, char* out_json, unsigned out_cap) {
    return kraken_shm_futures_fills_since_json(cursor, out_json, out_cap);
}
int stink_shm_spot_fills_since_json(int cursor, char* out_json, unsigned out_cap) {
    return kraken_shm_spot_fills_since_json(cursor, out_json, out_cap);
}
int stink_shm_md_open(const char* ring_name) { return kraken_shm_md_open(ring_name); }
void stink_shm_md_close(void) { kraken_shm_md_close(); }
int stink_shm_md_attached(void) { return kraken_shm_md_attached(); }
int stink_shm_md_wait(int timeout_ms) { return kraken_shm_md_wait(timeout_ms); }
int stink_shm_md_poll_json(char* out_json, unsigned out_cap, unsigned max_n) {
    return kraken_shm_md_poll_json(out_json, out_cap, max_n);
}

}  // extern "C"
