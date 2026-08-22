#include "stink_gateway/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace stink::gateway {

namespace {

std::mutex g_log_mutex;
LogLevel g_log_level = LogLevel::Info;

std::string g_log_path;
std::ofstream g_log_ofs;
std::size_t g_log_max_bytes = 10 * 1024 * 1024;
int g_log_max_files = 5;
std::size_t g_log_bytes_written = 0;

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

/** Priority token for journald/syslog-style grepping (<3>=err, <4>=warn, …). */
const char* journal_priority(LogLevel level) {
    switch (level) {
        case LogLevel::Debug:
            return "<7>";  // debug
        case LogLevel::Info:
            return "<6>";  // info
        case LogLevel::Warn:
            return "<4>";  // warning
        case LogLevel::Error:
            return "<3>";  // err
    }
    return "<6>";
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

void rotate_locked() {
    if (!g_log_ofs.is_open() || g_log_path.empty() || g_log_max_files < 1) return;
    g_log_ofs.flush();
    g_log_ofs.close();

    namespace fs = std::filesystem;
    const fs::path base(g_log_path);
    const int keep = std::max(1, g_log_max_files);
    try {
        fs::remove(base.string() + "." + std::to_string(keep));
        for (int i = keep - 1; i >= 1; --i) {
            const fs::path src = base.string() + "." + std::to_string(i);
            const fs::path dst = base.string() + "." + std::to_string(i + 1);
            if (fs::exists(src)) fs::rename(src, dst);
        }
        if (fs::exists(base)) fs::rename(base, base.string() + ".1");
    } catch (...) {
        // Best-effort rotation; reopen below even if rename failed.
    }

    g_log_ofs.open(g_log_path, std::ios::app);
    g_log_bytes_written = 0;
    if (g_log_ofs) {
        try {
            g_log_bytes_written = static_cast<std::size_t>(fs::file_size(g_log_path));
        } catch (...) {
            g_log_bytes_written = 0;
        }
    }
}

}  // namespace

void log_set_level(LogLevel level) { g_log_level = level; }

LogLevel log_get_level() { return g_log_level; }

void log_set_file(const std::string& path, std::size_t max_bytes, int max_files) {
    std::lock_guard lock(g_log_mutex);
    if (g_log_ofs.is_open()) g_log_ofs.close();
    g_log_path = path;
    g_log_max_bytes = max_bytes > 0 ? max_bytes : 10 * 1024 * 1024;
    g_log_max_files = max_files > 0 ? max_files : 5;
    g_log_bytes_written = 0;
    if (path.empty()) return;
    try {
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
    } catch (...) {
    }
    g_log_ofs.open(path, std::ios::app);
    if (g_log_ofs) {
        try {
            g_log_bytes_written = static_cast<std::size_t>(std::filesystem::file_size(path));
        } catch (...) {
            g_log_bytes_written = 0;
        }
    }
}

void log_close_file() {
    std::lock_guard lock(g_log_mutex);
    if (g_log_ofs.is_open()) g_log_ofs.close();
    g_log_path.clear();
    g_log_bytes_written = 0;
}

void log_write(LogLevel level, std::string_view message) {
    if (static_cast<int>(level) < static_cast<int>(g_log_level)) {
        return;
    }

    const std::string ts = timestamp_now();
    const std::size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id());

    // journal-friendly: priority prefix + structured level tag (stderr → journald).
    char header[160];
    std::snprintf(header, sizeof(header), "%s%s [%s] [tid=%zu] ", journal_priority(level), ts.c_str(),
                  level_name(level), tid);

    std::lock_guard lock(g_log_mutex);
    std::fputs(header, stderr);
    std::fwrite(message.data(), 1, message.size(), stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);

    if (g_log_ofs.is_open()) {
        if (g_log_bytes_written >= g_log_max_bytes) rotate_locked();
        if (g_log_ofs.is_open()) {
            g_log_ofs << header << message << '\n';
            g_log_ofs.flush();
            g_log_bytes_written += std::string_view(header).size() + message.size() + 1;
        }
    }
}

}  // namespace stink::gateway
