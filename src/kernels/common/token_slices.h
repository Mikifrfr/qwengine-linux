// Port of ext/qwengine/src/kernels/common/token_slices.h.
#pragma once

// Private host utility for completing one logical Op call through as many launches as its
// selected kernel needs. The callback runs once unless a kernel's grid.y would exceed the
// device's launch limit.

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qwr::kernels::detail {

inline constexpr std::int32_t kGridYLimit = 65'535;  // ROCm HSA grid.y limit

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

}  // namespace qwr::kernels::detail
