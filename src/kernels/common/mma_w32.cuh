// RDNA3 (gfx1101) 16x16x16 Wave32 WMMA primitives, lifted from
// engines/qwen4-hip-b13007/ggml/src/ggml-cuda/mma.cuh (AMD_WMMA_256B_AVAILABLE branch).
//
// WMMA is confined to prefill (T >= 64): at T <= 8 the step is weight-bandwidth bound and the
// GEMV path in linear/gemv_q.cuh is the right shape.
//
// Fragment layouts on wave32 (one 16-lane subgroup holds one tile, the second subgroup mirrors
// it for A and B; the accumulator is not mirrored):
//   A  16x16: lane%16 is the row, the lane holds the 16 contiguous K values of that row
//             (two 16 B chunks), lanes 16..31 duplicate rows 0..15.
//   B  16x16: lane%16 is the K row, the lane holds the 16 contiguous N values of that row.
//   C  16x16: lane%16 is the row; element l of the lane is column 2*l + (lane/16).
// A is an [M][K] row-major tile, B is a [K][N] row-major tile. All loads are 16 B and the tile
// pointers must be 16 B aligned.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace qwr::kernels::wmma {

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;

using Bf16x16 = __attribute__((ext_vector_type(16))) short;
using F16x16  = __attribute__((ext_vector_type(16))) _Float16;
using F32x8   = __attribute__((ext_vector_type(8))) float;

// One 32 B A or B fragment (16 bf16/f16 values).
template <class T>
struct alignas(32) FragmentAB {
    static_assert(std::is_same_v<T, hip_bfloat16> || std::is_same_v<T, _Float16>);
    T x[16];
};

// One 32 B C/D fragment (8 floats).
struct alignas(32) FragmentC {
    float x[8];
};

// Lane geometry of the RDNA3 A/B fragments.
__device__ __forceinline__ int ab_row(int lane) { return lane & 15; }

// Lane geometry of the RDNA3 C/D fragment.
__device__ __forceinline__ int c_row(int lane) { return lane & 15; }
__device__ __forceinline__ int c_col(int l, int lane) { return 2 * l + (lane >> 4); }

// Loads one 16 B chunk of row (lane%16) at column `col` from an LDS or global tile.
template <class T>
__device__ __forceinline__ void load_ab_chunk(FragmentAB<T>& frag, int chunk, const T* base,
                                              int stride) {
    constexpr int kPerChunk = 8;  // 16 B = 8 bf16/f16
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const T* src            = base + static_cast<std::int64_t>(ab_row(lane)) * stride +
                   static_cast<std::int64_t>(chunk) * kPerChunk;
    // 16-byte move: ext_vector_type cannot take hip_bfloat16, so copy through uint4.
    *reinterpret_cast<uint4*>(frag.x + chunk * kPerChunk) =
        *reinterpret_cast<const uint4*>(src);
}

// A tile: [16][K] row-major. B tile: [16][N] row-major (K on rows). `stride` is in elements.
template <class T>
__device__ __forceinline__ void load_ldmatrix(FragmentAB<T>& frag, const T* base, int stride) {
    load_ab_chunk(frag, 0, base, stride);
    load_ab_chunk(frag, 1, base, stride);
}

template <class T>
__device__ __forceinline__ void mma_f32(FragmentC& d, const FragmentAB<T>& a,
                                        const FragmentAB<T>& b) {
    F32x8& acc = *reinterpret_cast<F32x8*>(d.x);
    if constexpr (std::is_same_v<T, hip_bfloat16>) {
        const Bf16x16& af = *reinterpret_cast<const Bf16x16*>(a.x);
        const Bf16x16& bf = *reinterpret_cast<const Bf16x16*>(b.x);
        acc               = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
    } else {
        const F16x16& af = *reinterpret_cast<const F16x16*>(a.x);
        const F16x16& bf = *reinterpret_cast<const F16x16*>(b.x);
        acc              = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
    }
}

// Stores the accumulator tile to `dst` [rows][dst_stride] (row-major), lane-parallel.
__device__ __forceinline__ void store_c(float* dst, int dst_stride, const FragmentC& d, int lane) {
    const int row = c_row(lane);
    float* base   = dst + static_cast<std::int64_t>(row) * dst_stride;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        base[c_col(l, lane)] = d.x[l];
    }
}

// Convenience: one warp computes D = A(16xK) * B(Kx16) in FP32 for one K step.
template <class T>
__device__ __forceinline__ void mma_step(FragmentC& d, const T* a_tile, int a_stride,
                                         const T* b_tile, int b_stride) {
    FragmentAB<T> a;
    FragmentAB<T> b;
    load_ldmatrix(a, a_tile, a_stride);
    load_ldmatrix(b, b_tile, b_stride);
    mma_f32(d, a, b);
}

// Static contract checks used by the prefill GEMM: 16x16 WMMA only, wave32.
static_assert(sizeof(FragmentAB<hip_bfloat16>) == 32);
static_assert(sizeof(FragmentC) == 32);

}  // namespace qwr::kernels::wmma
