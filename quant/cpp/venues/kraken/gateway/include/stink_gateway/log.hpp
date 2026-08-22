#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace stink::gateway {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

void log_set_level(LogLevel level);
LogLevel log_get_level();

/** Dual stderr (journald) + optional rotating file sink. */
void log_set_file(const std::string& path,
                  std::size_t max_bytes = 10 * 1024 * 1024,
                  int max_files = 5);
void log_close_file();

void log_write(LogLevel level, std::string_view message);

inline void log_debug(std::string_view message) { log_write(LogLevel::Debug, message); }
inline void log_info(std::string_view message) { log_write(LogLevel::Info, message); }
inline void log_warn(std::string_view message) { log_write(LogLevel::Warn, message); }
inline void log_error(std::string_view message) { log_write(LogLevel::Error, message); }

}  // namespace stink::gateway
