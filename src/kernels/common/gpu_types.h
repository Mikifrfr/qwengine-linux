// Portable BF16 element type for the kernel interfaces.
//
// This ROCm SDK exposes a single `hip_bfloat16` spelling in both host and device builds (there is
// no `hip_bfloat16` alias), so the kernel interfaces use qwr::kernels::Bf16 and the helpers
// below, which are pure 16-bit bit moves and therefore valid in both worlds.
#pragma once

#include <hip/hip_bfloat16.h>

#include <cstdint>
#include <cstring>

namespace qwr::kernels {

using Bf16 = hip_bfloat16;

static_assert(sizeof(Bf16) == 2);

inline std::uint16_t bf16_bits(Bf16 v) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline Bf16 bf16_from_bits(std::uint16_t bits) {
    Bf16 v{};
    std::memcpy(&v, &bits, sizeof(bits));
    return v;
}

inline float bf16_to_float(Bf16 v) {
    std::uint32_t bits = static_cast<std::uint32_t>(bf16_bits(v)) << 16;
    float f            = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline Bf16 float_to_bf16(float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    return bf16_from_bits(static_cast<std::uint16_t>(bits >> 16));
}

}  // namespace qwr::kernels
