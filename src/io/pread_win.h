#pragma once

// Win32 positional I/O: the replacement for POSIX open/pread/fstat (Q4 blueprint §1.4 L4).
//
// A RandomAccessFile is opened with FILE_FLAG_OVERLAPPED so every read carries a 64-bit
// OVERLAPPED.Offset; this is a true pread (file pointer untouched) and safe to call from many
// threads at once. read_at() blocks until the requested range is complete.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace qwr::io {

class RandomAccessFile {
public:
    RandomAccessFile() noexcept = default;
    explicit RandomAccessFile(const std::filesystem::path& path);
    ~RandomAccessFile();

    RandomAccessFile(const RandomAccessFile&)            = delete;
    RandomAccessFile& operator=(const RandomAccessFile&) = delete;
    RandomAccessFile(RandomAccessFile&& other) noexcept;
    RandomAccessFile& operator=(RandomAccessFile&& other) noexcept;

    void open(const std::filesystem::path& path);
    void close() noexcept;
    [[nodiscard]] bool is_open() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] void* native_handle() const noexcept { return handle_; }

    // Exact positional read; throws std::runtime_error on short read or Win32 failure.
    void read_at(void* dst, std::size_t bytes, std::uint64_t offset) const;

private:
    void* handle_ = nullptr;  // HANDLE without pulling <windows.h> into every includer
    std::uint64_t size_ = 0;
    std::filesystem::path path_;
};

// Free helpers mirroring the POSIX call shapes used by the source project.
void pread_exact(void* handle, void* dst, std::size_t bytes, std::uint64_t offset,
                 const char* label);

// Reads `bytes` at `offset` into `dst` using `file`.
inline void pread_exact(const RandomAccessFile& file, void* dst, std::size_t bytes,
                        std::uint64_t offset) {
    file.read_at(dst, bytes, offset);
}

} // namespace qwr::io
