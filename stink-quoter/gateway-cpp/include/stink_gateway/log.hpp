#pragma once

#include <string_view>

namespace stink::gateway {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

void log_set_level(LogLevel level);
LogLevel log_get_level();

void log_write(LogLevel level, std::string_view message);

inline void log_debug(std::string_view message) { log_write(LogLevel::Debug, message); }
inline void log_info(std::string_view message) { log_write(LogLevel::Info, message); }
inline void log_warn(std::string_view message) { log_write(LogLevel::Warn, message); }
inline void log_error(std::string_view message) { log_write(LogLevel::Error, message); }

}  // namespace stink::gateway
