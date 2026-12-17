#pragma once

// Win32 portability shim force-included into the vendored llama-jinja target, which was written
// against POSIX. Nothing in ext/qwengine is modified; this header supplies the one symbol its
// template runtime uses.
#if defined(_WIN32)

#    include <ctime>

inline std::tm* localtime_r(const std::time_t* time, std::tm* out) {
    return ::localtime_s(out, time) == 0 ? out : nullptr;
}

#endif
