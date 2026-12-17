#pragma once

// Thin logging facade over spdlog. All components share one logger named "qwr"; the level is
// read once from QWR_LOG (trace|debug|info|warning|error|critical|off) and defaults to info.
#include <memory>
#include <string>
#include <string_view>

#include <spdlog/spdlog.h>

namespace qwr::log {

enum class Level { Trace, Debug, Info, Warning, Error, Critical, Off };

// Creates (or reconfigures) the process-wide logger. Idempotent.
std::shared_ptr<spdlog::logger> init(std::string_view name = "qwr", Level level = Level::Info);
[[nodiscard]] Level level_from_string(std::string_view value);
[[nodiscard]] Level level_from_env();

[[nodiscard]] std::shared_ptr<spdlog::logger> get();

} // namespace qwr::log
