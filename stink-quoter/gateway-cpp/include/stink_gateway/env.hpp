#pragma once

#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace stink::gateway {

inline std::optional<std::string> getenv_string(std::string_view name) {
    const char* raw = std::getenv(std::string(name).c_str());
    if (raw == nullptr) {
        return std::nullopt;
    }
    const std::string value(raw);
    if (value.empty()) {
        return std::nullopt;
    }
    return value;
}

inline std::string getenv_string(std::string_view name, std::string_view default_value) {
    if (auto v = getenv_string(name)) {
        return *v;
    }
    return std::string(default_value);
}

inline bool getenv_bool(std::string_view name, bool default_value = false) {
    if (auto v = getenv_string(name)) {
        const std::string s = *v;
        if (s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "YES" || s == "on" ||
            s == "ON") {
            return true;
        }
        if (s == "0" || s == "false" || s == "FALSE" || s == "no" || s == "NO" || s == "off" ||
            s == "OFF") {
            return false;
        }
    }
    return default_value;
}

inline int getenv_int(std::string_view name, int default_value) {
    if (auto v = getenv_string(name)) {
        try {
            return std::stoi(*v);
        } catch (...) {
            return default_value;
        }
    }
    return default_value;
}

inline double getenv_double(std::string_view name, double default_value) {
    if (auto v = getenv_string(name)) {
        try {
            return std::stod(*v);
        } catch (...) {
            return default_value;
        }
    }
    return default_value;
}

inline void load_dotenv(const std::string& path = {}) {
    std::string env_path = path;
    if (env_path.empty()) {
        const char* home = std::getenv("HOME");
        if (home == nullptr || home[0] == '\0') {
            return;
        }
        env_path = std::string(home) + "/.env";
    }

    std::ifstream in(env_path);
    if (!in.is_open()) {
        return;
    }

    std::string line;
    while (std::getline(in, line)) {
        std::string s = line;
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
            s.pop_back();
        }
        size_t start = 0;
        while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) {
            ++start;
        }
        if (start >= s.size() || s[start] == '#') {
            continue;
        }
        const std::string trimmed = s.substr(start);
        const auto eq = trimmed.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string key = trimmed.substr(0, eq);
        std::string value = trimmed.substr(eq + 1);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) {
            key.pop_back();
        }
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
            value.erase(value.begin());
        }
        if (value.size() >= 2) {
            const char q0 = value.front();
            const char q1 = value.back();
            if ((q0 == '\'' && q1 == '\'') || (q0 == '"' && q1 == '"')) {
                value = value.substr(1, value.size() - 2);
            }
        }
        if (key.empty()) {
            continue;
        }
        ::setenv(key.c_str(), value.c_str(), /*overwrite=*/0);
    }
}

}  // namespace stink::gateway
