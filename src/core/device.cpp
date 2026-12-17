// Port of ext/qwengine/src/core/device.cu to HIP. No GPU-runtime-specific symbols anywhere.
#include "core/device.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwr {
namespace {

std::string hip_error_message(const char* prefix, hipError_t err) {
    return std::string(prefix) + ": " + hipGetErrorName(err) + ": " + hipGetErrorString(err);
}

void log_hip_error(const char* op, hipError_t err) noexcept {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err),
                     hipGetErrorString(err));
    }
}

void destroy_stream(hipStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_hip_error("hipStreamDestroy", hipStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(hipEvent_t& event) noexcept {
    if (event != nullptr) {
        log_hip_error("hipEventDestroy", hipEventDestroy(event));
        event = nullptr;
    }
}

void destroy_concurrent(ConcurrentStream& concurrent) noexcept {
    for (hipEvent_t& event : concurrent.events) { destroy_event(event); }
    destroy_stream(concurrent.stream);
}

} // namespace

void hip_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err == hipSuccess) { return; }
    std::fprintf(stderr, "%s:%d: QWR_HIP_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 hipGetErrorName(err), hipGetErrorString(err));
    std::abort();
}

DeviceContext::DeviceContext(int device_id) : device(device_id) {
    int count      = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no HIP devices available"); }
    if (device_id < 0 || device_id >= count) { throw std::runtime_error("invalid HIP device id"); }

    bind_to_current_thread();

    err = hipGetDeviceProperties(&props, device_id);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipGetDeviceProperties failed", err));
    }

    hipStream_t compute = nullptr;
    hipStream_t load    = nullptr;
    int least_priority    = 0;
    int greatest_priority = 0;
    err = hipDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
    if (err != hipSuccess) {
        throw std::runtime_error(
            hip_error_message("hipDeviceGetStreamPriorityRange failed", err));
    }
    err = hipStreamCreateWithPriority(&compute, hipStreamNonBlocking, greatest_priority);
    if (err != hipSuccess) {
        throw std::runtime_error(
            hip_error_message("hipStreamCreateWithPriority(stream) failed", err));
    }

    err = hipStreamCreateWithFlags(&load, hipStreamNonBlocking);
    if (err != hipSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            hip_error_message("hipStreamCreateWithFlags(transfer_stream) failed", err));
    }

    ConcurrentStream side;
    err = hipStreamCreateWithPriority(&side.stream, hipStreamNonBlocking, greatest_priority);
    for (hipEvent_t& event : side.events) {
        if (err == hipSuccess) { err = hipEventCreateWithFlags(&event, hipEventDisableTiming); }
    }
    if (err != hipSuccess) {
        destroy_concurrent(side);
        destroy_stream(load);
        destroy_stream(compute);
        throw std::runtime_error(hip_error_message("concurrent stream creation failed", err));
    }

    stream          = compute;
    transfer_stream = load;
    concurrent      = side;
}

DeviceContext::~DeviceContext() {
    if (stream != nullptr || transfer_stream != nullptr || concurrent.stream != nullptr) {
        bind_to_current_thread_noexcept();
    }
    destroy_concurrent(concurrent);
    destroy_stream(transfer_stream);
    destroy_stream(stream);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device(other.device), stream(other.stream), transfer_stream(other.transfer_stream),
      concurrent(other.concurrent), props(other.props) {
    other.stream          = nullptr;
    other.transfer_stream = nullptr;
    other.concurrent      = {};
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream != nullptr || transfer_stream != nullptr || concurrent.stream != nullptr) {
        bind_to_current_thread_noexcept();
    }
    destroy_concurrent(concurrent);
    destroy_stream(transfer_stream);
    destroy_stream(stream);

    device          = other.device;
    props           = other.props;
    stream          = other.stream;
    transfer_stream = other.transfer_stream;
    concurrent      = other.concurrent;

    other.stream          = nullptr;
    other.transfer_stream = nullptr;
    other.concurrent      = {};
    return *this;
}

void DeviceContext::bind_to_current_thread() const {
    const hipError_t err = hipSetDevice(device);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_hip_error("hipSetDevice", hipSetDevice(device));
}

int DeviceContext::compute_capability() const noexcept { return props.major * 10 + props.minor; }

int DeviceContext::multiprocessor_count() const noexcept { return props.multiProcessorCount; }

int DeviceContext::wavefront_size() const noexcept { return props.warpSize; }

const char* DeviceContext::gcn_arch_name() const noexcept { return props.gcnArchName; }

DeviceExecutionView DeviceContext::execution_view() const noexcept {
    return {.stream = stream, .multiprocessor_count = multiprocessor_count()};
}

std::size_t DeviceContext::total_vram() const noexcept { return props.totalGlobalMem; }

std::size_t DeviceContext::free_vram() const {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    QWR_HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

void DeviceContext::synchronize() const { QWR_HIP_CHECK(hipStreamSynchronize(stream)); }

HipEventTimer::HipEventTimer(const DeviceContext& ctx) : HipEventTimer(ctx, ctx.stream) {}

HipEventTimer::HipEventTimer(const DeviceContext& ctx, hipStream_t stream) : stream_(stream) {
    if (stream == nullptr) { throw std::invalid_argument("HIP timer stream is null"); }
    ctx.bind_to_current_thread();

    hipEvent_t start = nullptr;
    hipEvent_t stop  = nullptr;
    hipError_t err   = hipEventCreate(&start);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipEventCreate(start) failed", err));
    }

    err = hipEventCreate(&stop);
    if (err != hipSuccess) {
        destroy_event(start);
        throw std::runtime_error(hip_error_message("hipEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

HipEventTimer::~HipEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

HipEventTimer::HipEventTimer(HipEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

HipEventTimer& HipEventTimer::operator=(HipEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void HipEventTimer::start() { QWR_HIP_CHECK(hipEventRecord(start_, stream_)); }

void HipEventTimer::record_stop() { QWR_HIP_CHECK(hipEventRecord(stop_, stream_)); }

float HipEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    QWR_HIP_CHECK(hipEventElapsedTime(&ms, start_, stop_));
    return ms;
}

float HipEventTimer::stop_ms() {
    record_stop();
    QWR_HIP_CHECK(hipEventSynchronize(stop_));
    return elapsed_ms();
}

HipCompletionEvent::HipCompletionEvent(const DeviceContext& ctx) : device_(ctx.device) {
    ctx.bind_to_current_thread();
    const hipError_t err = hipEventCreateWithFlags(&event_, hipEventDisableTiming);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipEventCreateWithFlags failed", err));
    }
}

HipCompletionEvent::~HipCompletionEvent() { destroy_event(event_); }

HipCompletionEvent::HipCompletionEvent(HipCompletionEvent&& other) noexcept
    : device_(other.device_), event_(std::exchange(other.event_, nullptr)) {}

HipCompletionEvent& HipCompletionEvent::operator=(HipCompletionEvent&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_event(event_);
    device_ = other.device_;
    event_  = std::exchange(other.event_, nullptr);
    return *this;
}

void HipCompletionEvent::record(hipStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("HIP completion event is not recordable");
    }
    QWR_HIP_CHECK(hipEventRecord(event_, stream));
}

void HipCompletionEvent::wait(hipStream_t stream) const {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("HIP completion event is not waitable");
    }
    QWR_HIP_CHECK(hipStreamWaitEvent(stream, event_, 0));
}

bool HipCompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("HIP completion event is empty"); }
    const hipError_t status = hipEventQuery(event_);
    if (status == hipSuccess) { return true; }
    if (status == hipErrorNotReady) { return false; }
    QWR_HIP_CHECK(status);
    return false;
}

void HipCompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("HIP completion event is empty"); }
    QWR_HIP_CHECK(hipEventSynchronize(event_));
}

} // namespace qwr
