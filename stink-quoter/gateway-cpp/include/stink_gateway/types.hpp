#pragma once

#include <functional>
#include <string>

namespace stink::gateway {

using AcquireFn = std::function<void()>;
using RateLimitHook = std::function<void(const std::string& message, double cooldown_s)>;

}  // namespace stink::gateway
