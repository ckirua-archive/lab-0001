#include "stink_gateway/log.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace stink::gateway {

namespace {

std::mutex g_log_mutex;
LogLevel g_log_level = LogLevel::Info;

const char* level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Debug:
            return "DEBUG";
        case LogLevel::Info:
            return "INFO";
        case LogLevel::Warn:
            return "WARN";
        case LogLevel::Error:
            return "ERROR";
    }
    return "INFO";
}

std::string timestamp_now() {
    using clock = std::chrono::system_clock;
    const auto now = clock::now();
    const std::time_t t = clock::to_time_t(now);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;

    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%S") << '.' << std::setfill('0') << std::setw(3)
        << ms.count();
    return oss.str();
}

}  // namespace

void log_set_level(LogLevel level) { g_log_level = level; }

LogLevel log_get_level() { return g_log_level; }

void log_write(LogLevel level, std::string_view message) {
    if (static_cast<int>(level) < static_cast<int>(g_log_level)) {
        return;
    }

    std::lock_guard lock(g_log_mutex);
    std::fprintf(stderr, "%s [%s] [tid=%zu] %.*s\n", timestamp_now().c_str(), level_name(level),
                 std::hash<std::thread::id>{}(std::this_thread::get_id()),
                 static_cast<int>(message.size()), message.data());
    std::fflush(stderr);
}

}  // namespace stink::gateway
