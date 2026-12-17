#pragma once

// Large host memory regions for the RAM expert tier and device-mapped exchange buffers.
//
// Win32 replacement for the Linux mmap/MADV_HUGEPAGE path (Q4 blueprint Â§1.4 L1-L3):
//   VirtualAlloc(MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE)   <- mmap(MAP_ANONYMOUS|MAP_NORESERVE)
//   optional MEM_LARGE_PAGES behind SeLockMemoryPrivilege   <- madvise(MADV_HUGEPAGE)
//   hipHostRegister(portable|mapped)                        <- the source-project registration call
//   GlobalMemoryStatusEx(ullAvailPhys)                      <- /proc/meminfo MemAvailable
#include <cstddef>
#include <cstdint>

namespace qwr {

inline constexpr std::size_t kHugePageBytes = 2ull << 20;

// One 2 MiB-aligned anonymous region. Callers fill it and then register it with HIP so the GPU
// can read it over PCIe. Registration failure is not fatal: the region stays usable by the CPU,
// registered() returns false and a warning is logged.
class HostRegion {
public:
    HostRegion() noexcept = default;
    // Reserves align_up(bytes, 2 MiB) bytes. Pages are not touched (no prefault).
    explicit HostRegion(std::size_t bytes);
    ~HostRegion();

    HostRegion(const HostRegion&)            = delete;
    HostRegion& operator=(const HostRegion&) = delete;
    HostRegion(HostRegion&& other) noexcept;
    HostRegion& operator=(HostRegion&& other) noexcept;

    // hipHostRegister(portable | mapped). Returns registered(). Idempotent.
    bool register_with_hip();
    void unregister() noexcept;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool registered() const noexcept { return registered_; }
    // Device-visible alias of data() when registered (HIP UVA: usually equal), else nullptr.
    [[nodiscard]] void* device_ptr() const noexcept { return device_; }
    // Seconds the last register_with_hip() call took.
    [[nodiscard]] double register_seconds() const noexcept { return register_seconds_; }
    [[nodiscard]] bool large_pages() const noexcept { return large_pages_; }

private:
    void release() noexcept;

    std::byte* data_         = nullptr;
    void* raw_               = nullptr;  // VirtualAlloc base (may precede data_ for alignment)
    std::size_t span_        = 0;        // reserved span
    std::size_t size_        = 0;
    bool registered_         = false;
    bool large_pages_        = false;
    void* device_            = nullptr;
    double register_seconds_ = 0;
};

// Pinned host allocation mapped into the device address space (hipHostAlloc portable|mapped),
// for host<->device exchange structures (doorbells, step inputs/outputs, staging rows).
// Zero-filled on construction. Throws on failure.
class MappedHostBuffer {
public:
    MappedHostBuffer() noexcept = default;
    explicit MappedHostBuffer(std::size_t bytes);
    ~MappedHostBuffer();

    MappedHostBuffer(const MappedHostBuffer&)            = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;
    MappedHostBuffer(MappedHostBuffer&& other) noexcept;
    MappedHostBuffer& operator=(MappedHostBuffer&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] void* device_ptr() const noexcept { return device_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept;

    void* data_       = nullptr;
    void* device_     = nullptr;
    std::size_t size_ = 0;
};

// ullAvailPhys in bytes (0 when the query fails).
std::uint64_t mem_available_bytes();

// Total physical RAM in bytes.
std::uint64_t mem_total_bytes();

} // namespace qwr
