// Port of ext/qwengine/src/kernels/common/math.cuh to HIP.
//
// This ROCm SDK ships hip_bfloat16 without the CUDA-style `hip_bfloat162` vector intrinsics
// (and without `cvt.rn.bf16x2.f32` on gfx11), so the BF16 packing helpers are written with the
// documented round-to-nearest-even bit rule instead.
#pragma once

#include "kernels/common/math.h"
#include "kernels/common/memory.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// v_exp_f32 approximation, exact enough for epilogues that round to BF16 immediately.
__device__ __forceinline__ float exp2_approx(float x) { return exp2f(x); }

// silu for a caller that rounds the result to BF16 immediately. The exponential is folded onto
// the side that cannot overflow: 1 + exp(-x) stays in [1, 2], where __fdividef carries its
// documented 2 ulp.
__device__ __forceinline__ float silu_approx(float x) {
    const float e = __expf(-fabsf(x));
    const float r = __fdividef(1.0f, 1.0f + e);
    return (x >= 0.0f ? x : x * e) * r;
}

__device__ __forceinline__ std::uint16_t bf16_bits_of(float x) {
    const hip_bfloat16 v(x);
    std::uint16_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ hip_bfloat16 bf16_dev_from_bits(std::uint16_t bits) {
    hip_bfloat16 v{};
    __builtin_memcpy(&v, &bits, sizeof(bits));
    return v;
}

__device__ __forceinline__ hip_bfloat16 bf16_from_float(float x) { return hip_bfloat16(x); }

__device__ __forceinline__ float bf16_to_float_d(hip_bfloat16 v) {
    return static_cast<float>(v);
}

// Two BF16 values packed into one 32-bit word (lo in the low half).
__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return static_cast<std::uint32_t>(bf16_bits_of(lo)) |
           (static_cast<std::uint32_t>(bf16_bits_of(hi)) << 16);
}

__device__ __forceinline__ std::uint32_t pack_f16x2(float lo, float hi) {
    const __half2 packed = __floats2half2_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
}

__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const float lo = bf16_to_float_d(bf16_dev_from_bits(static_cast<std::uint16_t>(bits & 0xFFFFu)));
    const float hi = bf16_to_float_d(bf16_dev_from_bits(static_cast<std::uint16_t>(bits >> 16)));
    return pack_f16x2(lo, hi);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return make_float2(bf16_to_float_d(bf16_dev_from_bits(static_cast<std::uint16_t>(bits & 0xFFFFu))),
                       bf16_to_float_d(bf16_dev_from_bits(static_cast<std::uint16_t>(bits >> 16))));
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

}  // namespace qwr::kernels
