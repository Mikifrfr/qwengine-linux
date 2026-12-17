// Port of ext/qwengine/src/core/decode_graph.cpp to HIP graphs. No GPU-runtime-specific symbols.
#include "core/graph.h"

#include "core/device.h"
#include "core/nvtx.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwr {
namespace {

void log_hip_error(const char* op, hipError_t err) noexcept {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err),
                     hipGetErrorString(err));
    }
}

void destroy_graph_exec(hipGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_hip_error("hipGraphExecDestroy", hipGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(hipGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_hip_error("hipGraphDestroy", hipGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(hipStream_t stream) noexcept {
    hipGraph_t discard = nullptr;
    log_hip_error("hipStreamEndCapture(discard)", hipStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

std::pair<std::size_t, std::uint64_t> DecodeGraphDefinition::topology_signature() const {
    if (graph_ == nullptr) { return {0, 0}; }
    std::size_t count = 0;
    QWR_HIP_CHECK(hipGraphGetNodes(graph_, nullptr, &count));
    std::vector<hipGraphNode_t> nodes(count);
    QWR_HIP_CHECK(hipGraphGetNodes(graph_, nodes.data(), &count));
    std::uint64_t hash = 1469598103934665603ULL;
    for (hipGraphNode_t node : nodes) {
        hipGraphNodeType type = hipGraphNodeTypeEmpty;
        QWR_HIP_CHECK(hipGraphNodeGetType(node, &type));
        std::uint64_t payload = static_cast<std::uint64_t>(type) + 1U;
        if (type == hipGraphNodeTypeKernel) {
            hipKernelNodeParams params{};
            QWR_HIP_CHECK(hipGraphKernelNodeGetParams(node, &params));
            payload = payload * 1000003ULL ^ reinterpret_cast<std::uintptr_t>(params.func);
        }
        hash = (hash ^ payload) * 1099511628211ULL;
    }
    return {count, hash};
}

void DecodeGraphDefinition::capture(hipStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::HipGraphCapture, nvtx::Category::Graph);
    reset();

    QWR_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));

    try {
        body();
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    hipGraph_t graph = nullptr;

    hipError_t err = hipStreamEndCapture(stream, &graph);
    if (err != hipSuccess) {
        destroy_graph(graph);
        QWR_HIP_CHECK(err);
    }

    graph_ = graph;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept { destroy_graph(graph_); }

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::HipGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty HIP graph definition");
    }
    reset();

    hipGraphExec_t exec = nullptr;
    hipGraphNode_t error_node = nullptr;
    char log_buffer[256] = {};
    const hipError_t err =
        hipGraphInstantiate(&exec, definition.graph_, &error_node, log_buffer, sizeof(log_buffer));
    if (err != hipSuccess) {
        destroy_graph_exec(exec);
        QWR_HIP_CHECK(err);
    }
    exec_ = exec;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::HipGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("HIP graph update requires a definition and executable");
    }

    hipGraphNode_t error_node = nullptr;
    hipGraphExecUpdateResult result = hipGraphExecUpdateSuccess;
    const hipError_t err = hipGraphExecUpdate(exec_, definition.graph_, &error_node, &result);
    if (err != hipSuccess || result != hipGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "HIP graph executable update failed: " + std::string(hipGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result)) + ")");
    }
}

void DecodeGraphExecutable::upload(hipStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::HipGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty HIP graph executable"); }
    QWR_HIP_CHECK(hipGraphUpload(exec_, stream));
}

void DecodeGraphExecutable::launch(hipStream_t stream) {
    nvtx::ScopedRange launch_range(nvtx::Name::HipGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty HIP graph executable"); }
    QWR_HIP_CHECK(hipGraphLaunch(exec_, stream));
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

} // namespace qwr
