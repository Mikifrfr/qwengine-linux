// Wave32 register-only 128-point Walsh-Hadamard transform (natural / Sylvester order), matching
// had_hf_r_128_inner in ref_hadamard_inner.cuh bit for bit.
//
// One wave of 32 lanes holds the 128 values as 4 per lane (element 4*lane + i). The transform is
// two stages: the 4-point butterfly inside the lane, then five __shfl_xor stages with the sign
// flipped for lanes where (lane & i) != 0. The 1/sqrt(128) normalisation is a single multiply.
// No LDS, no barriers.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels::exl3 {

inline constexpr float kHad128Scale = 0.08838834764831845f;  // 1/sqrt(128)

// In-place 128-point transform of v (4 values per lane, one wave).
__device__ __forceinline__ void had128_wave(float (&v)[4], std::int32_t lane) {
    const float s0 = v[0] + v[1];
    const float d0 = v[0] - v[1];
    const float s1 = v[2] + v[3];
    const float d1 = v[2] - v[3];
    v[0]           = s0 + s1;
    v[1]           = d0 + d1;
    v[2]           = s0 - s1;
    v[3]           = d0 - d1;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor(v[0], i);
        const float p1 = __shfl_xor(v[1], i);
        const float p2 = __shfl_xor(v[2], i);
        const float p3 = __shfl_xor(v[3], i);
        // -x >> 31 is all ones when (lane & i) != 0; xor with it flips the sign bit.
        const std::uint32_t m =
            static_cast<std::uint32_t>(-static_cast<std::int32_t>(lane & i) >> 31) & 0x80000000u;
        v[0] = __uint_as_float(__float_as_uint(v[0]) ^ m) + p0;
        v[1] = __uint_as_float(__float_as_uint(v[1]) ^ m) + p1;
        v[2] = __uint_as_float(__float_as_uint(v[2]) ^ m) + p2;
        v[3] = __uint_as_float(__float_as_uint(v[3]) ^ m) + p3;
    }
}

// Transform then normalise (the common "just rotate" case).
__device__ __forceinline__ void had128_wave_scaled(float (&v)[4], std::int32_t lane) {
    had128_wave(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad128Scale;
}

// H128 applied to a 128-value chunk of a matrix row: reads `src[base + lane*4 + i]`, multiplies by
// the fp16 pre-scale vector (or not) and writes `dst` through the caller's functor.
template <bool PreScale>
__device__ __forceinline__ void had128_load_row(const __half* __restrict__ src, std::int32_t lane,
                                                const __half* __restrict__ pre, float (&v)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        const float x = __half2float(src[idx]);
        v[i]          = PreScale ? x * __half2float(pre[idx]) : x;
    }
}

}  // namespace qwr::kernels::exl3
