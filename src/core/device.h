// Port of ext/qwengine/src/core/device.h to HIP. No GPU-runtime-specific symbols.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace qwr {

void hip_check(hipError_t err, const char* expr, const char* file, int line);

#define QWR_HIP_CHECK(expr) ::qwr::hip_check((expr), #expr, __FILE__, __LINE__)

// Non-owning execution facts passed to Ops whose launch policy depends on physical device
// capacity (60 CUs / 60 workgroup slots on gfx1101).
struct DeviceExecutionView {
    hipStream_t stream               = nullptr;
    std::int32_t multiprocessor_count = 0;
};

// A second compute stream, at the compute stream's priority, for work that a sequence of Ops
// forks from `stream` and joins back into it through `events`.
struct ConcurrentStream {
    static constexpr std::size_t kEvents = 3;
    hipStream_t stream                   = nullptr;
    std::array<hipEvent_t, kEvents> events{};
};

struct DeviceContext {
    int device                   = 0;
    hipStream_t stream           = nullptr;
    hipStream_t transfer_stream  = nullptr;
    ConcurrentStream concurrent;
    hipDeviceProp_t props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    // gfx1101 -> 1101 (kept for parity with the source port's compute_capability()).
    int compute_capability() const noexcept;
    int multiprocessor_count() const noexcept;
    int wavefront_size() const noexcept;
    const char* gcn_arch_name() const noexcept;
    DeviceExecutionView execution_view() const noexcept;
    std::size_t total_vram() const noexcept;
    std::size_t free_vram() const;
    void synchronize() const;
};

class HipEventTimer {
public:
    explicit HipEventTimer(const DeviceContext& ctx);
    HipEventTimer(const DeviceContext& ctx, hipStream_t stream);
    ~HipEventTimer();

    HipEventTimer(const HipEventTimer&)            = delete;
    HipEventTimer& operator=(const HipEventTimer&) = delete;
    HipEventTimer(HipEventTimer&& other) noexcept;
    HipEventTimer& operator=(HipEventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    hipStream_t stream_ = nullptr;
    hipEvent_t start_   = nullptr;
    hipEvent_t stop_    = nullptr;
};

// Reusable non-timing event for worker-driven asynchronous control transactions.
class HipCompletionEvent {
public:
    explicit HipCompletionEvent(const DeviceContext& ctx);
    ~HipCompletionEvent();

    HipCompletionEvent(const HipCompletionEvent&)            = delete;
    HipCompletionEvent& operator=(const HipCompletionEvent&) = delete;
    HipCompletionEvent(HipCompletionEvent&& other) noexcept;
    HipCompletionEvent& operator=(HipCompletionEvent&& other) noexcept;

    void record(hipStream_t stream);
    void wait(hipStream_t stream) const;
    [[nodiscard]] bool ready() const;
    void synchronize() const;

private:
    int device_        = 0;
    hipEvent_t event_  = nullptr;
};

} // namespace qwr
