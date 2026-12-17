#pragma once

// Shared device primitives for the gdn / gr / ple kernel areas (QR4). Pure HIP: Wave32 shuffles,
// no CUDA PTX, no `cuda*` symbol. Everything here is header-only and `__forceinline__`, so it can
// be included by more than one translation unit under `-fno-gpu-rdc`.
//
// Numerics policy (all three areas):
//   * every transcendental is the plain FP32 libm form (`expf`, `log1pf`, `sqrtf`, `rsqrtf`), never
//     a fast-math intrinsic, so the decode / record / fold paths agree bit for bit;
//   * bf16 rounding is round-to-nearest-even on the f32 mantissa, written out by hand: ROCm's HIP
//     has no `__float2bfloat16_rn` (that spelling only exists on the NVIDIA path);
//   * reductions use a fixed shuffle tree (no atomics), so a result never depends on the grid.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels::hip {

// ---------------------------------------------------------------------------------------------
// Wave / warp basics
// ---------------------------------------------------------------------------------------------

inline constexpr int kWaveSize = 32;
inline constexpr unsigned long long kWaveMask = 0xffffffffull;

// Sum over the whole wave, xor butterfly (5 shuffles, fixed order).
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kWaveMask, v, offset);
    }
    return v;
}

// Sum over the low `n` lanes of a contiguous lane group (n a power of two <= 32).
template <int N>
__device__ __forceinline__ float warp_sum_n(float v) {
    static_assert(N > 0 && N <= kWaveSize && (N & (N - 1)) == 0);
#pragma unroll
    for (int offset = N / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(kWaveMask, v, offset);
    }
    return v;
}

// Deterministic block sum: wave butterflies, then the `kWarps` wave totals in ascending order.
// Returns the same value in every thread. `scratch` must hold kWarps floats.
template <int kWarps>
__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = static_cast<int>(threadIdx.x) & (kWaveSize - 1);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) scratch[wave] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += scratch[w];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------------------------
// bf16 (storage type of every activation buffer) and fp16 (GGUF block scale)
// ---------------------------------------------------------------------------------------------

using bf16_t = hip_bfloat16;

union F32Bits {
    float f;
    std::uint32_t u;
};

__device__ __host__ __forceinline__ std::uint32_t f32_bits(float v) {
    F32Bits b;
    b.f = v;
    return b.u;
}

__device__ __host__ __forceinline__ float bits_f32(std::uint32_t v) {
    F32Bits b;
    b.u = v;
    return b.f;
}

// Round-to-nearest-even of an f32 into bf16 bits (NaN stays NaN, inf stays inf).
__device__ __host__ __forceinline__ std::uint16_t bf16_bits_from_f32(float v) {
    const std::uint32_t x = f32_bits(v);
    const std::uint32_t lsb = (x >> 16) & 1u;
    const std::uint32_t rounded = x + 0x7fffu + lsb;
    return static_cast<std::uint16_t>(rounded >> 16);
}

__device__ __host__ __forceinline__ hip_bfloat16 bf16_from_bits(std::uint16_t v) {
    hip_bfloat16 out;
    out.data = v;
    return out;
}

__device__ __host__ __forceinline__ std::uint16_t bf16_bits(hip_bfloat16 v) { return v.data; }

__device__ __host__ __forceinline__ float bf16_to_f32(hip_bfloat16 v) {
    return bits_f32(static_cast<std::uint32_t>(v.data) << 16);
}

__device__ __host__ __forceinline__ hip_bfloat16 to_bf16(float v) {
    return bf16_from_bits(bf16_bits_from_f32(v));
}

// bf16 round trip of an f32 in one step (the value a bf16 buffer would hold).
__device__ __host__ __forceinline__ float round_bf16(float v) {
    return bits_f32(static_cast<std::uint32_t>(bf16_bits_from_f32(v)) << 16);
}

__device__ __host__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return static_cast<std::uint32_t>(bf16_bits_from_f32(lo)) |
           (static_cast<std::uint32_t>(bf16_bits_from_f32(hi)) << 16);
}

__device__ __host__ __forceinline__ float2 unpack_bf16x2(std::uint32_t v) {
    return make_float2(bits_f32((v & 0xffffu) << 16), bits_f32(v & 0xffff0000u));
}

// IEEE binary16 -> f32, exact (subnormals included). GGUF stores every block scale this way.
__device__ __host__ __forceinline__ float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1fu;
    std::uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        std::uint32_t e = 127 - 15 + 1;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ffu;
        return bits_f32(sign | (e << 23) | (mant << 13));
    }
    if (exp == 31) return bits_f32(sign | 0x7f800000u | (mant << 13));
    return bits_f32(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

// ---------------------------------------------------------------------------------------------
// Elementwise math shared by the three areas (plain FP32, no fast-math)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// softplus with the same overflow guard the ggml / hydrogen kernels use.
__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------------------------------------
// Vector load / store (all buffers are at least 16-byte aligned at row granularity)
// ---------------------------------------------------------------------------------------------

template <class T>
__device__ __forceinline__ T load_vec(const void* p) {
    return *reinterpret_cast<const T*>(p);
}

template <class T>
__device__ __forceinline__ void store_vec(void* p, const T& v) {
    *reinterpret_cast<T*>(p) = v;
}

__device__ __forceinline__ float4 ld_f4(const float* p) { return load_vec<float4>(p); }

__device__ __forceinline__ void st_f4(float* p, float4 v) { store_vec<float4>(p, v); }

// ---------------------------------------------------------------------------------------------
// GGUF Q4_K (144 B / 256 values): the weight format of hc_*_down_inject and hc_*_up.
//   x[v] = d * sc * q - dmin * m,  q the 4-bit code
// Block layout: fp16 d, fp16 dmin, 12 B packed (sc,m) 6-bit pairs, 128 B quads.
// ---------------------------------------------------------------------------------------------

inline constexpr int kQkK = 256;   // values per super-block
inline constexpr int kQ4KBytes = 144;
inline constexpr int kQ4KValuesPerByte = 2;

struct BlockQ4K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};

static_assert(sizeof(BlockQ4K) == kQ4KBytes, "Q4_K block must be 144 bytes");

// ggml's 6-bit (scale, min) unpacking.
__device__ __host__ __forceinline__ void get_scale_min_k4(int j, const std::uint8_t* q,
                                                          std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------------------------
// GGUF IQ4_NL (18 B / 32 values): the PLE engram row format (72 B = 4 blocks = 128 values).
// ---------------------------------------------------------------------------------------------

inline constexpr int kQk4Nl = 32;
inline constexpr int kIq4NlBytes = 18;

struct BlockIQ4NL {
    std::uint16_t d;
    std::uint8_t qs[16];
};

static_assert(sizeof(BlockIQ4NL) == kIq4NlBytes, "IQ4_NL block must be 18 bytes");

// ggml-common.h kvalues_iq4nl: the non-linear 4-bit codebook (scaled by the block d).
inline constexpr std::int8_t kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                 1,    13,   25,  38,  53,  69,  89,  113};

}  // namespace qwr::kernels::hip
