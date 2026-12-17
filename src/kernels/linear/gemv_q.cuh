// Shared GEMV primitives over GGUF block-quantized weights. Published as a header so QR3 (MoE),
// QR4 (GR/HC) and QR5 (QSA/MTP) instantiate the same code without touching QR2's sources.
//
// Geometry of the T=1 path: one warp per output row (or per 2-row SwiGlu pair / 4-row GrMix
// group), lane l walks chunks l, l+32, ..., then a 5-shuffle xor butterfly distributes the total
// to every lane so the epilogue can write from lane 0. Chunk order inside a row is fixed, so
// repeated calls are bitwise identical.
//
// The T=2..8 path runs the same geometry over Q8_1-quantized activations (`acts[t * chunks + c]`):
// every weight chunk is decoded ONCE into packed int32 dp4a operands (DecodedChunk) and then
// dotted against every token row, so the weight bytes are read exactly once per verify round and
// the per-token work is pure `__builtin_amdgcn_sudot4` instead of 32 scalar `fmaf`. The
// per-(row, token, chunk) arithmetic is the same expression the T=1 path evaluates, so a batched
// launch over the same Q8_1 blocks is bitwise identical to T single-row launches.
//
// Both kernels are templated on the epilogue's unit count (1 = elementwise, 2 = SwiGlu pair,
// 4 = GrMix group) so an elementwise row keeps `float acc[MaxTokens]` (8 VGPRs) live instead of
// the clamped `float acc[4][MaxTokens]` (32 VGPRs) the runtime unit count would need.
#pragma once

#include "kernels/common/ggml_dequant.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

// Per-type full-row dot against Q8_1 activations (the primitive QR3/QR4/QR5 call directly).
template <ggml::GgmlType T>
__device__ __forceinline__ float dot_row_q8_1(const void* row, const ggml::block_q8_1* acts,
                                              int k) {
    return ggml::dot_row<T>(row, acts, k);
}

namespace detail {

// T=1 GEMV: 4 warps/block (4 rows, or 4 SwiGlu pairs / 4 GrMix groups per CTA). RDNA3 fills the
// CU with these blocks at 32 VGPRs/wave, and the tail block of a 248320-row projection wastes at
// most three rows.
inline constexpr int kGemvWarps        = 4;
inline constexpr int kGemvBlockThreads = kGemvWarps * 32;
// T=2..8 batched GEMV: same 4-warp geometry, one row per warp, weights read once.
inline constexpr int kBatchWarps        = 4;
inline constexpr int kBatchBlockThreads = kBatchWarps * 32;
inline constexpr int kMaxUnits          = 4;

static_assert(kGemvBlockThreads <= 1024);
static_assert(kBatchBlockThreads <= 1024);

__host__ __device__ __forceinline__ int epilogue_units(LinearEpilogue kind) {
    if (kind == LinearEpilogue::SwiGlu) return 2;
    if (kind == LinearEpilogue::GrMix) return 4;
    return 1;
}

// Host-side LD of the policy's output tile, given the weight row count.
__host__ __device__ __forceinline__ int epilogue_ld(LinearEpilogue kind, int n) {
    if (kind == LinearEpilogue::SwiGlu) return n / 2;
    if (kind == LinearEpilogue::GrMix) return n / 4;
    return n;
}

// Weight row consumed by lane group `g` of stored unit `row`.
__host__ __device__ __forceinline__ int epilogue_weight_row(LinearEpilogue kind, int row, int units,
                                                            int g) {
    if (kind == LinearEpilogue::SwiGlu) return row + g * units;
    if (kind == LinearEpilogue::GrMix) return row * 4 + g;
    return row;
}

// Same row mapping with the unit count known at compile time.
template <int UnitRows>
__host__ __device__ __forceinline__ int unit_weight_row(LinearEpilogue kind, int row, int units,
                                                        int g) {
    if constexpr (UnitRows == 2) {
        return row + g * units;
    } else if constexpr (UnitRows == 4) {
        return row * 4 + g;
    } else {
        static_cast<void>(kind);
        static_cast<void>(units);
        static_cast<void>(g);
        return row;
    }
}

__device__ __forceinline__ void apply_single(const LinearEpilogueParams& p, int n, int row, int t,
                                             float v) {
    switch (p.kind) {
    case LinearEpilogue::StoreBf16: {
        OutBf16 o{static_cast<hip_bfloat16*>(p.out), n};
        o.store(row, t, v);
        break;
    }
    case LinearEpilogue::StoreF32: {
        OutF32 o{static_cast<float*>(p.out), n};
        o.store(row, t, v);
        break;
    }
    case LinearEpilogue::GrWrite: {
        OutGrWrite o{static_cast<float*>(p.out), p.inj, n};
        o.store(row, t, v);
        break;
    }
    case LinearEpilogue::SharedScale: {
        OutSharedScale o{static_cast<float*>(p.out), p.gate_logit, p.gate_stride, n};
        o.store(row, t, v);
        break;
    }
    case LinearEpilogue::SiluQuarter: {
        OutSiluQuarter o{static_cast<hip_bfloat16*>(p.out), dims::kGrLowRankPadded};
        o.store(row, t, v);
        break;
    }
    default: break;
    }
}

__device__ __forceinline__ void apply_pair(const LinearEpilogueParams& p, int n, int row, int t,
                                           float gate, float up) {
    OutSwiGlu o{static_cast<hip_bfloat16*>(p.out), n / 2};
    o.store_pair(row, t, gate, up);
}

__device__ __forceinline__ void apply_group4(const LinearEpilogueParams& p, int n, int row, int t,
                                             float v0, float v1, float v2, float v3) {
    OutGrMix o{static_cast<hip_bfloat16*>(p.out), p.xn, n / 4};
    o.store_group4(row, t, make_float4(v0, v1, v2, v3));
}

// Runtime dispatch over the unit count (elementwise, SwiGlu pair, or GrMix 4-row group).
__device__ __forceinline__ void apply_units(const LinearEpilogueParams& p, int n, int row, int t,
                                            const float* totals, int units) {
    if (units == 2) {
        apply_pair(p, n, row, t, totals[0], totals[1]);
    } else if (units == 4) {
        apply_group4(p, n, row * 4, t, totals[0], totals[1], totals[2], totals[3]);
    } else {
        apply_single(p, n, row, t, totals[0]);
    }
}

// Compile-time unit-count epilogue (the kernels below resolve it from `LinearEpilogue` once, so
// the elementwise case never materializes the GrMix temporaries).
template <int UnitRows>
__device__ __forceinline__ void apply_unit_row(const LinearEpilogueParams& p, int n, int row, int t,
                                               const float (&totals)[UnitRows]) {
    if constexpr (UnitRows == 4) {
        apply_group4(p, n, row * 4, t, totals[0], totals[1], totals[2], totals[3]);
    } else if constexpr (UnitRows == 2) {
        apply_pair(p, n, row, t, totals[0], totals[1]);
    } else {
        apply_single(p, n, row, t, totals[0]);
    }
}

// ---------------------------------------------------------------------------------------------
// Decode-once chunk primitives (T = 2..8)
//
// One 32-value weight chunk unpacks into the eight packed int32 operands a Q8_1 block dots with
// (`q[j]` pairs with the activation block's word j) plus the chunk's scale/min factors. The
// decode (nibble split, 5th-bit insert, IQ grid lookup) is the only per-weight work; dot_decoded
// then costs 8-16 dp4a per token and evaluates the same expression dot_chunk<T> does.

struct DecodedChunk {
    int q[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // dp4a operands in Q8_1 word order
    float d    = 0.0f;                    // __half2float(block d)
    float dmin = 0.0f;                    // __half2float(block dmin), K-quant min scale
    int sub[4] = {0, 0, 0, 0};            // integer sub-block (scale, min) / IQ level factors
};

template <ggml::GgmlType T>
__device__ __forceinline__ DecodedChunk decode_chunk(const void* block, int chunk) {
    DecodedChunk dec;
    if constexpr (T == ggml::GgmlType::Q8_0) {
        const auto* b = static_cast<const ggml::block_q8_0*>(block);
        dec.d         = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = ggml::get_int_b4(b->qs, j);
    } else if constexpr (T == ggml::GgmlType::Q4_0) {
        const auto* b = static_cast<const ggml::block_q4_0*>(block);
        dec.d         = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = ggml::get_int_b4(b->qs, j);
            dec.q[j]     = v & 0x0F0F0F0F;
            dec.q[j + 4] = (v >> 4) & 0x0F0F0F0F;
        }
    } else if constexpr (T == ggml::GgmlType::IQ4_NL) {
        const auto* b = static_cast<const ggml::block_iq4_nl*>(block);
        dec.d         = __half2float(b->d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = ggml::get_int_from_table_16(ggml::get_int_b4(b->qs, i),
                                                      iq_tables::kvalues_iq4nl);
            dec.q[i]     = v.x;
            dec.q[i + 4] = v.y;
        }
    } else if constexpr (T == ggml::GgmlType::Q2_K) {
        const auto* b         = static_cast<const ggml::block_q2_K*>(block);
        const int n           = chunk >> 2;
        const int kk          = chunk & 3;
        const int sh          = 2 * kk;
        const std::uint8_t* q = b->qs + 32 * n;
        const int s0          = 8 * n + 2 * kk;
        const int s1          = s0 + 1;
        dec.d                 = __half2float(b->d);
        dec.dmin              = __half2float(b->dmin);
        dec.sub[0]            = b->scales[s0] & 0xF;
        dec.sub[1]            = b->scales[s1] & 0xF;
        dec.sub[2]            = b->scales[s0] >> 4;
        dec.sub[3]            = b->scales[s1] >> 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = (ggml::get_int_b4(q, j) >> sh) & 0x03030303;
    } else if constexpr (T == ggml::GgmlType::Q4_K) {
        const auto* b         = static_cast<const ggml::block_q4_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        ggml::get_scale_min_k4(chunk, b->scales, sc, m);
        dec.d      = __half2float(b->d);
        dec.dmin   = __half2float(b->dmin);
        dec.sub[0] = sc;
        dec.sub[1] = m;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int raw = ggml::get_int_b4(q, j);
            dec.q[j]      = high ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
        }
    } else if constexpr (T == ggml::GgmlType::Q5_K) {
        const auto* b         = static_cast<const ggml::block_q5_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        ggml::get_scale_min_k4(chunk, b->scales, sc, m);
        dec.d      = __half2float(b->d);
        dec.dmin   = __half2float(b->dmin);
        dec.sub[0] = sc;
        dec.sub[1] = m;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int raw = ggml::get_int_b4(q, j);
            int v         = high ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
            const int hb  = (ggml::get_int_b4(b->qh, j) >> chunk) & 0x01010101;
            dec.q[j]      = v | (hb << 4);
        }
    } else if constexpr (T == ggml::GgmlType::IQ2_XXS) {
        const auto sub = ggml::decode_iq2_xxs_subblock(block, 0, 2 * chunk);
        dec.d          = sub.d_w;
        dec.sub[0]     = sub.ls;
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = sub.g[j];
    } else if constexpr (T == ggml::GgmlType::IQ2_XS) {
        const auto sub = ggml::decode_iq2_xs_subblock(block, 0, 2 * chunk);
        dec.d          = sub.d_w;
        dec.sub[0]     = sub.ls0;
        dec.sub[1]     = sub.ls1;
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = sub.g[j];
    } else if constexpr (T == ggml::GgmlType::IQ2_S) {
        const auto sub = ggml::decode_iq2_s_subblock(block, 0, 2 * chunk);
        dec.d          = sub.d_w;
        dec.sub[0]     = sub.ls0;
        dec.sub[1]     = sub.ls1;
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = sub.g[j];
    } else if constexpr (T == ggml::GgmlType::IQ3_XXS) {
        const auto sub = ggml::decode_iq3_xxs_subblock(block, 0, 2 * chunk);
        dec.d          = sub.d_w;
        dec.sub[0]     = sub.ls;
#pragma unroll
        for (int j = 0; j < 8; ++j) dec.q[j] = sub.g[j];
    } else {
        static_assert(T != T, "decode_chunk: unsupported ggml type");
    }
    return dec;
}

// 32-value int8 dot with two independent 4-word chains (int addition is exact, so the result is
// identical to the single 8-deep chain dot_chunk<T> walks, but the dependency chain is half).
__device__ __forceinline__ int dot_words8(const int (&q)[8], const ggml::block_q8_1* a) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) s0 = ggml::dp4a(q[j], ggml::get_int_b4(a->qs, j), s0);
#pragma unroll
    for (int j = 4; j < 8; ++j) s1 = ggml::dp4a(q[j], ggml::get_int_b4(a->qs, j), s1);
    return s0 + s1;
}

template <ggml::GgmlType T>
__device__ __forceinline__ float dot_decoded(const DecodedChunk& dec,
                                             const ggml::block_q8_1* a) {
    const float da = __half2float(a->d);
    if constexpr (T == ggml::GgmlType::Q8_0 || T == ggml::GgmlType::IQ4_NL) {
        return dec.d * da * static_cast<float>(dot_words8(dec.q, a));
    } else if constexpr (T == ggml::GgmlType::Q4_0) {
        return dec.d *
               (da * static_cast<float>(dot_words8(dec.q, a)) - 8.0f * __half2float(a->s));
    } else if constexpr (T == ggml::GgmlType::Q2_K) {
        int sumi0 = 0, sumi1 = 0, sumq0 = 0, sumq1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = ggml::get_int_b4(a->qs, j);
            sumi0       = ggml::dp4a(dec.q[j], u, sumi0);
            sumq0       = ggml::dp4a(0x01010101, u, sumq0);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            const int u = ggml::get_int_b4(a->qs, j);
            sumi1       = ggml::dp4a(dec.q[j], u, sumi1);
            sumq1       = ggml::dp4a(0x01010101, u, sumq1);
        }
        return dec.d * da * static_cast<float>(dec.sub[0] * sumi0 + dec.sub[1] * sumi1) -
               dec.dmin * da * static_cast<float>(dec.sub[2] * sumq0 + dec.sub[3] * sumq1);
    } else if constexpr (T == ggml::GgmlType::Q4_K || T == ggml::GgmlType::Q5_K) {
        int sumi0 = 0, sumi1 = 0, sumq0 = 0, sumq1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = ggml::get_int_b4(a->qs, j);
            sumi0       = ggml::dp4a(dec.q[j], u, sumi0);
            sumq0       = ggml::dp4a(0x01010101, u, sumq0);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            const int u = ggml::get_int_b4(a->qs, j);
            sumi1       = ggml::dp4a(dec.q[j], u, sumi1);
            sumq1       = ggml::dp4a(0x01010101, u, sumq1);
        }
        return dec.d * da * static_cast<float>(dec.sub[0]) *
                   static_cast<float>(sumi0 + sumi1) -
               dec.dmin * da * static_cast<float>(dec.sub[1]) *
                   static_cast<float>(sumq0 + sumq1);
    } else if constexpr (T == ggml::GgmlType::IQ2_XXS) {
        int sumi = dot_words8(dec.q, a);
        sumi     = sumi * dec.sub[0] / 8;
        return dec.d * da * static_cast<float>(sumi);
    } else if constexpr (T == ggml::GgmlType::IQ2_XS || T == ggml::GgmlType::IQ2_S) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = ggml::dp4a(dec.q[j], ggml::get_int_b4(a->qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = ggml::dp4a(dec.q[j], ggml::get_int_b4(a->qs, j), sumi1);
        const int sumi = (sumi0 * dec.sub[0] + sumi1 * dec.sub[1] + (sumi0 + sumi1) / 2) / 4;
        return dec.d * da * static_cast<float>(sumi);
    } else if constexpr (T == ggml::GgmlType::IQ3_XXS) {
        int sumi = dot_words8(dec.q, a);
        sumi     = (dec.sub[0] * sumi + sumi / 2) / 2;
        return dec.d * da * static_cast<float>(sumi);
    } else {
        static_assert(T != T, "dot_decoded: unsupported ggml type");
        return 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------
// T = 1: dp4a GEMV

template <ggml::GgmlType T, int UnitRows, int Warps = kGemvWarps>
__launch_bounds__(Warps * 32) __global__
    void gemv_q_kernel(const std::uint8_t* __restrict__ w, const ggml::block_q8_1* __restrict__ acts,
                       std::int32_t k, std::int32_t n, std::uint32_t row_bytes,
                       LinearEpilogueParams params) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units = n / UnitRows;
    if (row >= units) return;

    constexpr ggml::Traits<T> tr;
    const int chunks = k / 32;
    float totals[UnitRows];

#pragma unroll
    for (int g = 0; g < UnitRows; ++g) {
        const int wr                = unit_weight_row<UnitRows>(params.kind, row, units, g);
        const std::uint8_t* row_ptr = w + static_cast<std::int64_t>(wr) * row_bytes;
        float partial               = 0.0f;
        for (int c = lane; c < chunks; c += 32) {
            const int blk = c / tr.kChunksPerBlock;
            const int ch  = c % tr.kChunksPerBlock;
            partial += ggml::dot_chunk<T>(
                row_ptr + static_cast<std::int64_t>(blk) * tr.kBytesPerBlock, ch, acts + c);
        }
        totals[g] = warp_sum(partial);
    }

    if (lane != 0) return;
    apply_unit_row<UnitRows>(params, n, row, 0, totals);
}

// ---------------------------------------------------------------------------------------------
// T = 2..8: decode once, dp4a every token row

template <ggml::GgmlType T, int MaxTokens, int UnitRows, int Warps = kBatchWarps>
__launch_bounds__(Warps * 32) __global__
    void gemv_q_batch_kernel(const std::uint8_t* __restrict__ w,
                             const ggml::block_q8_1* __restrict__ acts, std::int32_t k,
                             std::int32_t n, std::int32_t tokens, std::uint32_t row_bytes,
                             LinearEpilogueParams params) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units = n / UnitRows;
    if (row >= units || tokens <= 0 || tokens > MaxTokens) return;

    constexpr ggml::Traits<T> tr;
    const int chunks = k / 32;
    float acc[UnitRows][MaxTokens];
#pragma unroll
    for (int g = 0; g < UnitRows; ++g)
#pragma unroll
        for (int t = 0; t < MaxTokens; ++t) acc[g][t] = 0.0f;

    for (int g = 0; g < UnitRows; ++g) {
        const int wr                = unit_weight_row<UnitRows>(params.kind, row, units, g);
        const std::uint8_t* row_ptr = w + static_cast<std::int64_t>(wr) * row_bytes;
        for (int c = lane; c < chunks; c += 32) {
            const int blk         = c / tr.kChunksPerBlock;
            const int ch          = c % tr.kChunksPerBlock;
            const DecodedChunk dc = decode_chunk<T>(
                row_ptr + static_cast<std::int64_t>(blk) * tr.kBytesPerBlock, ch);
            const ggml::block_q8_1* a0 = acts + c;
#pragma unroll
            for (int t = 0; t < MaxTokens; ++t) {
                if (t < tokens) {
                    acc[g][t] += dot_decoded<T>(dc, a0 + static_cast<std::int64_t>(t) * chunks);
                }
            }
        }
    }

#pragma unroll
    for (int g = 0; g < UnitRows; ++g)
#pragma unroll
        for (int t = 0; t < MaxTokens; ++t) {
            if (t < tokens) acc[g][t] = warp_sum(acc[g][t]);
        }

    if (lane != 0) return;
#pragma unroll
    for (int t = 0; t < MaxTokens; ++t) {
        if (t < tokens) {
            float totals[UnitRows];
#pragma unroll
            for (int g = 0; g < UnitRows; ++g) totals[g] = acc[g][t];
            apply_unit_row<UnitRows>(params, n, row, t, totals);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill epilogue: one thread per stored unit over the raw FP32 tile

template <int Threads = 256>
__launch_bounds__(Threads) __global__ void apply_epilogue_kernel(
    const float* __restrict__ raw, std::int32_t n, std::int32_t tokens,
    LinearEpilogueParams params) {
    const int units = n / epilogue_units(params.kind);
    const std::int64_t total = static_cast<std::int64_t>(units) * tokens;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * Threads + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * Threads) {
        const int t   = static_cast<int>(idx / units);
        const int row = static_cast<int>(idx % units);
        const float* src = raw + static_cast<std::int64_t>(t) * n;
        if (params.kind == LinearEpilogue::GrMix) {
            const int g = row * 4;
            apply_group4(params, n, g, t, src[g + 0], src[g + 1], src[g + 2], src[g + 3]);
        } else if (params.kind == LinearEpilogue::SwiGlu) {
            apply_pair(params, n, row, t, src[row], src[row + units]);
        } else {
            apply_single(params, n, row, t, src[row]);
        }
    }
}

}  // namespace detail

}  // namespace qwr::kernels
