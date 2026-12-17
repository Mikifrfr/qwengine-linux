#include "core/log.h"

#include <spdlog/sinks/stdout_color_sinks.h>

#include <cstdlib>
#include <stdexcept>

namespace qwr::log {
namespace {

spdlog::level::level_enum to_spdlog(Level level) {
    switch (level) {
    case Level::Trace: return spdlog::level::trace;
    case Level::Debug: return spdlog::level::debug;
    case Level::Info: return spdlog::level::info;
    case Level::Warning: return spdlog::level::warn;
    case Level::Error: return spdlog::level::err;
    case Level::Critical: return spdlog::level::critical;
    case Level::Off: return spdlog::level::off;
    }
    return spdlog::level::info;
}

std::shared_ptr<spdlog::logger> g_logger;

} // namespace

Level level_from_string(std::string_view value) {
    if (value == "trace") return Level::Trace;
    if (value == "debug") return Level::Debug;
    if (value == "info") return Level::Info;
    if (value == "warning" || value == "warn") return Level::Warning;
    if (value == "error") return Level::Error;
    if (value == "critical") return Level::Critical;
    if (value == "off") return Level::Off;
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

Level level_from_env() {
    if (const char* env = std::getenv("QWR_LOG"); env != nullptr && *env != '\0') {
        try {
            return level_from_string(env);
        } catch (const std::exception&) {
            // fall through to info
        }
    }
    return Level::Info;
}

std::shared_ptr<spdlog::logger> init(std::string_view name, Level level) {
    auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    auto logger = std::make_shared<spdlog::logger>(std::string(name), std::move(sink));
    logger->set_level(to_spdlog(level));
    logger->set_pattern("%Y-%m-%d %H:%M:%S.%e %^%l%$ [%n] %v");
    logger->flush_on(spdlog::level::warn);
    g_logger = std::move(logger);
    return g_logger;
}

std::shared_ptr<spdlog::logger> get() {
    if (!g_logger) { init(); }
    return g_logger;
}

} // namespace qwr::log
