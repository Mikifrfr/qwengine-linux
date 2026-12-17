#pragma once

// Session snapshots for prompt-prefix reuse across requests (single sequence).
#include "core/arena.h"
#include "io/ple_store.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qwr::model {
class ModelRuntime;
}

namespace qwr::engine {

inline constexpr std::int32_t kSnapshotInterval = 4096;

[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;
[[nodiscard]] std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                                         std::size_t lcp, std::size_t prompt_len);

class SessionStore {
public:
    explicit SessionStore(std::uint32_t slots) : slots_(slots) {}

    struct Entry {
        std::int32_t position = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);
    bool take(model::ModelRuntime& rt);
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    [[nodiscard]] std::optional<std::int32_t> newest_position() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    std::uint32_t slots_;
    std::uint64_t clock_ = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
};

}  // namespace qwr::engine
