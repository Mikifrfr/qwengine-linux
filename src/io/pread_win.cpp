#include "io/pread_win.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwr::io {
namespace {

#if defined(_WIN32)
std::string win32_error(DWORD code) {
    char buffer[256] = {};
    const DWORD n = ::FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, code, 0, buffer, sizeof(buffer), nullptr);
    if (n == 0) { return "error " + std::to_string(code); }
    std::string text(buffer, n);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) { text.pop_back(); }
    return text;
}

// One event per thread: reads are serialized within a thread anyway, and the loader pool gives
// each worker its own thread.
HANDLE thread_event() {
    thread_local HANDLE event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    return event;
}
#else
int fd_of(void* handle) {
    return static_cast<int>(reinterpret_cast<std::intptr_t>(handle));
}
#endif

} // namespace

RandomAccessFile::RandomAccessFile(const std::filesystem::path& path) { open(path); }

RandomAccessFile::~RandomAccessFile() { close(); }

RandomAccessFile::RandomAccessFile(RandomAccessFile&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)), size_(other.size_),
      path_(std::move(other.path_)) {}

RandomAccessFile& RandomAccessFile::operator=(RandomAccessFile&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = std::exchange(other.handle_, nullptr);
        size_   = other.size_;
        path_   = std::move(other.path_);
    }
    return *this;
}

#if defined(_WIN32)
void RandomAccessFile::open(const std::filesystem::path& path) {
    close();
    HANDLE handle = ::CreateFileW(path.c_str(), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open " + path.string() + ": " +
                                 win32_error(::GetLastError()));
    }
    LARGE_INTEGER size{};
    if (!::GetFileSizeEx(handle, &size)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(handle);
        throw std::runtime_error("GetFileSizeEx failed for " + path.string() + ": " +
                                 win32_error(error));
    }
    handle_ = handle;
    size_   = static_cast<std::uint64_t>(size.QuadPart);
    path_   = path;
}

void RandomAccessFile::close() noexcept {
    if (handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    size_ = 0;
}

void RandomAccessFile::read_at(void* dst, std::size_t bytes, std::uint64_t offset) const {
    if (handle_ == nullptr) { throw std::logic_error("read_at on a closed file"); }
    if (bytes == 0) { return; }
    if (offset > size_ || bytes > size_ - offset) {
        throw std::runtime_error("read_at beyond EOF in " + path_.string());
    }
    pread_exact(handle_, dst, bytes, offset, path_.string().c_str());
}

void pread_exact(void* handle, void* dst, std::size_t bytes, std::uint64_t offset,
                 const char* label) {
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    const HANDLE event = thread_event();
    if (event == nullptr) { throw std::runtime_error("CreateEventW failed"); }

    while (done < bytes) {
        const std::uint64_t absolute = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset     = static_cast<DWORD>(absolute & 0xFFFFFFFFull);
        overlapped.OffsetHigh = static_cast<DWORD>(absolute >> 32);
        overlapped.hEvent     = event;

        // ReadFile takes a DWORD count; chunk very large tensors (all ours are < 4 GiB except
        // the 11.5 GB engram, which is mapped rather than read).
        const DWORD want = static_cast<DWORD>(std::min<std::size_t>(bytes - done, 0x40000000ull));
        ::ResetEvent(event);
        const BOOL ok = ::ReadFile(static_cast<HANDLE>(handle), out + done, want, nullptr,
                                   &overlapped);
        DWORD got = 0;
        if (!ok) {
            const DWORD error = ::GetLastError();
            if (error != ERROR_IO_PENDING) {
                throw std::runtime_error(std::string("ReadFile failed on ") + label + " at " +
                                         std::to_string(absolute) + ": " + win32_error(error));
            }
            if (!::GetOverlappedResult(static_cast<HANDLE>(handle), &overlapped, &got, TRUE)) {
                throw std::runtime_error(std::string("GetOverlappedResult failed on ") + label +
                                         " at " + std::to_string(absolute) + ": " +
                                         win32_error(::GetLastError()));
            }
        } else {
            got = overlapped.InternalHigh;
        }
        if (got == 0) {
            throw std::runtime_error(std::string("unexpected EOF reading ") + label);
        }
        done += static_cast<std::size_t>(got);
    }
}
#else
void RandomAccessFile::open(const std::filesystem::path& path) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int error = errno;
        ::close(fd);
        throw std::runtime_error("fstat failed for " + path.string() + ": " +
                                 std::strerror(error));
    }
    handle_ = reinterpret_cast<void*>(static_cast<std::intptr_t>(fd));
    size_   = static_cast<std::uint64_t>(st.st_size);
    path_   = path;
}

void RandomAccessFile::close() noexcept {
    if (handle_ != nullptr) {
        ::close(fd_of(handle_));
        handle_ = nullptr;
    }
    size_ = 0;
}

void RandomAccessFile::read_at(void* dst, std::size_t bytes, std::uint64_t offset) const {
    if (handle_ == nullptr) { throw std::logic_error("read_at on a closed file"); }
    if (bytes == 0) { return; }
    if (offset > size_ || bytes > size_ - offset) {
        throw std::runtime_error("read_at beyond EOF in " + path_.string());
    }
    pread_exact(handle_, dst, bytes, offset, path_.string().c_str());
}

void pread_exact(void* handle, void* dst, std::size_t bytes, std::uint64_t offset,
                 const char* label) {
    const int fd     = fd_of(handle);
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const std::uint64_t absolute = offset + done;
        const ssize_t got = ::pread(fd, out + done, bytes - done, static_cast<off_t>(absolute));
        if (got < 0) {
            if (errno == EINTR) { continue; }
            throw std::runtime_error(std::string("pread failed on ") + label + " at " +
                                     std::to_string(absolute) + ": " + std::strerror(errno));
        }
        if (got == 0) {
            throw std::runtime_error(std::string("unexpected EOF reading ") + label);
        }
        done += static_cast<std::size_t>(got);
    }
}
#endif

} // namespace qwr::io
