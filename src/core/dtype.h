// Modified for qwr from cinference:src/core/dtype.h @ 383e5db. See NOTICE.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwr {

enum class DType : std::uint8_t {
    BF16       = 0,
    FP32       = 1,
    I32        = 2,
    U8         = 3,
    I64        = 4,
    I8         = 5,
    FP16       = 6,
    FP8_E4M3FN = 7,
};

std::size_t dtype_size(DType dtype);

} // namespace qwr
