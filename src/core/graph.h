// Port of ext/qwengine/src/core/decode_graph.{h,cpp} to HIP graphs.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <functional>
#include <utility>

namespace qwr {

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(hipStream_t stream, const std::function<void()>& body);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

    // Node count and an order-sensitive hash of the captured node sequence. A graph executable
    // can be updated across profiles only while the topology is unchanged.
    [[nodiscard]] std::pair<std::size_t, std::uint64_t> topology_signature() const;

private:
    friend class DecodeGraphExecutable;
    hipGraph_t graph_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    void upload(hipStream_t stream);
    void launch(hipStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    hipGraphExec_t exec_ = nullptr;
};

} // namespace qwr
