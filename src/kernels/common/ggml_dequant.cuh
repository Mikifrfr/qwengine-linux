// Standalone ggml block-quant decode/dot primitives for gfx1101.
//
// Arithmetic and scale layouts are lifted from
// engines/qwen4-hip-b13007/ggml/src/ggml-cuda/vecdotq.cuh and ggml-common.h, with the CUDA
// helpers replaced by their HIP equivalents:
//   __vcmpne4/__vsub4        -> byte-wise bit tricks (defined below)
//   ggml_cuda_dp4a           -> __builtin_amdgcn_sudot4 on RDNA3
//   ggml_hip_perm            -> __builtin_amdgcn_perm
//   nv_bfloat16/half2        -> __hop_bfloat16/__half2
//
// Two primitives per type:
//   dot_chunk<T>(block, chunk, a)      exact dp4a dot of 32 values against one Q8_1 block
//   dequant_chunk<T>(block, chunk, y)  32 floats, used by the batched GEMV and the WMMA prefill
// A "chunk" is always 32 contiguous values: the whole block for Q4_0/Q8_0/IQ4_NL, one of eight
// for the 256-value super-block formats.
#pragma once

#include "kernels/common/ggml_types.h"
#include "kernels/common/iq_tables.cuh"
#include "kernels/common/math.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels::ggml {

// ---------------------------------------------------------------------------------------------
// Integer / byte helpers

__device__ __forceinline__ int get_int_b1(const void* x, const int& i32) {
    const std::uint8_t* x8 = static_cast<const std::uint8_t*>(x);
    int x32                = x8[4 * i32 + 0] << 0;
    x32 |= x8[4 * i32 + 1] << 8;
    x32 |= x8[4 * i32 + 2] << 16;
    x32 |= x8[4 * i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const std::uint16_t* x16 = static_cast<const std::uint16_t*>(x);
    int x32                  = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return static_cast<const int*>(x)[i32];
}

__device__ __forceinline__ unsigned int vcmpne4(unsigned int a, unsigned int b) {
    const unsigned int x            = a ^ b;
    const unsigned int ne_low_7bits = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) & 0x80808080u;
    const unsigned int ne_high_1bit = x & 0x80808080u;
    const unsigned int ne_any_bit   = ne_low_7bits | ne_high_1bit;
    return (ne_any_bit >> 7) * 0xffu;
}

__device__ __forceinline__ unsigned int vsub4(unsigned int a, unsigned int b) {
    // Byte-wise a - b without cross-byte borrow (lifted from ggml vendors/hip.h).
    const unsigned int a_large               = a | 0x80808080u;
    const unsigned int b_small               = b & 0x7f7f7f7fu;
    const unsigned int result_low_7bits      = a_large - b_small;
    const unsigned int should_flip_high_1bit = (a ^ ~b) & 0x80808080u;
    return result_low_7bits ^ should_flip_high_1bit;
}

// v_perm_b32 with selector bytes in [0, 7]: 0-3 pick bytes of lo, 4-7 pick bytes of hi.
__device__ __forceinline__ std::uint32_t hip_perm(const std::uint32_t hi, const std::uint32_t lo,
                                                  const std::uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}

// q4 contains 8 indices with 4 bits each; returns the table bytes of the even (x) and odd (y)
// indices.
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const std::int8_t* table) {
    const std::uint32_t* values = reinterpret_cast<const std::uint32_t*>(table);

    const std::uint32_t q_even = q4;
    const std::uint32_t q_odd  = (q4 >> 4);

    const std::uint32_t v_even_low  = hip_perm(values[1], values[0], q_even & 0x07070707u);
    const std::uint32_t v_odd_low   = hip_perm(values[1], values[0], q_odd & 0x07070707u);
    const std::uint32_t v_even_high = hip_perm(values[3], values[2], q_even & 0x07070707u);
    const std::uint32_t v_odd_high  = hip_perm(values[3], values[2], q_odd & 0x07070707u);

    const std::uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const std::uint32_t res_x     = hip_perm(v_even_high, v_even_low, mask_even);
    const std::uint32_t mask_odd  = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
    const std::uint32_t res_y     = hip_perm(v_odd_high, v_odd_low, mask_odd);

    return make_int2(static_cast<int>(res_x), static_cast<int>(res_y));
}

// 7-bit sign word -> one sign bit per byte (bit 7 = odd parity of low 7 bits).
__device__ __forceinline__ std::uint32_t unpack_ksigns(std::uint8_t v) {
    const std::uint32_t low7 = static_cast<std::uint32_t>(v) & 0x7Fu;
    const std::uint32_t p    = static_cast<std::uint32_t>(__popc(low7)) & 1u;
    const std::uint32_t s    = low7 | (p << 7);
    return s * 0x01010101u;
}

// Exact signed int8 dot product with 32-bit accumulate.
__device__ __forceinline__ int dp4a(const int a, const int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ float half_to_float(__half h) { return __half2float(h); }

// get_scale_min_k4: 6-bit scale and min of 32-value sub-block j from block_q4_K::scales.
__device__ __forceinline__ void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d,
                                                 std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------------------------
// IQ decode-once subblock helpers (lifted from vecdotq.cuh:1449-1613).
// iqs is the sub-block index; IQ2_XXS/IQ2_XS use iqs, IQ2_S/IQ3_XXS use 2*iqs.

struct iq_decoded_subblock_1s {
    int g[8];
    int ls;
    float d_w;
};

struct iq_decoded_subblock_2s {
    int g[8];
    int ls0;
    int ls1;
    float d_w;
};

__device__ __forceinline__ iq_decoded_subblock_1s decode_iq2_xxs_subblock(const void* vbq,
                                                                         int kbx, int iqs) {
    const block_iq2_xxs* bq2 = static_cast<const block_iq2_xxs*>(vbq) + kbx;

    const int q2              = get_int_b2(bq2->qs, iqs);
    const std::uint8_t* aux8  = reinterpret_cast<const std::uint8_t*>(&q2);
    const std::uint32_t aux32 = static_cast<std::uint32_t>(get_int_b2(bq2->qs, iqs + 1));

    iq_decoded_subblock_1s dec;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos =
            reinterpret_cast<const uint2*>(iq_tables::iq2xxs_grid)[aux8[k0 / 2]];
        const std::uint32_t signs = unpack_ksigns(static_cast<std::uint8_t>(aux32 >> (7 * k0 / 2)));

        const int signs0 = static_cast<int>(vcmpne4(signs & 0x08040201u, 0));
        dec.g[k0 + 0]    = static_cast<int>(vsub4(grid_pos.x ^ static_cast<unsigned>(signs0),
                                                  static_cast<unsigned>(signs0)));

        const int signs1 = static_cast<int>(vcmpne4(signs & 0x80402010u, 0));
        dec.g[k0 + 1]    = static_cast<int>(vsub4(grid_pos.y ^ static_cast<unsigned>(signs1),
                                                  static_cast<unsigned>(signs1)));
    }

    dec.ls  = static_cast<int>(aux32 >> 27) | 1;  // (scale * 2 + 1)
    dec.d_w = __half2float(bq2->d);
    return dec;
}

__device__ __forceinline__ iq_decoded_subblock_2s decode_iq2_xs_subblock(const void* vbq, int kbx,
                                                                        int iqs) {
    const block_iq2_xs* bq2 = static_cast<const block_iq2_xs*>(vbq) + kbx;

    const int2 q2_packed    = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const std::uint16_t* q2 = reinterpret_cast<const std::uint16_t*>(&q2_packed);

    iq_decoded_subblock_2s dec;
    dec.ls0 = bq2->scales[iqs / 2] & 0x0F;
    dec.ls1 = bq2->scales[iqs / 2] >> 4;
    dec.d_w = __half2float(bq2->d);

#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos =
            reinterpret_cast<const uint2*>(iq_tables::iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const std::uint32_t signs = unpack_ksigns(static_cast<std::uint8_t>(q2[l0 / 2] >> 9));

        const int signs0 = static_cast<int>(vcmpne4(signs & 0x08040201u, 0));
        dec.g[l0 + 0]    = static_cast<int>(vsub4(grid_pos.x ^ static_cast<unsigned>(signs0),
                                                  static_cast<unsigned>(signs0)));

        const int signs1 = static_cast<int>(vcmpne4(signs & 0x80402010u, 0));
        dec.g[l0 + 1]    = static_cast<int>(vsub4(grid_pos.y ^ static_cast<unsigned>(signs1),
                                                  static_cast<unsigned>(signs1)));
    }
    return dec;
}

__device__ __forceinline__ iq_decoded_subblock_2s decode_iq2_s_subblock(const void* vbq, int kbx,
                                                                       int iqs) {
    const block_iq2_s* bq2 = static_cast<const block_iq2_s*>(vbq) + kbx;

    const int qs_packed          = get_int_b2(bq2->qs, iqs / 2);
    const std::uint8_t* qs       = reinterpret_cast<const std::uint8_t*>(&qs_packed);
    const int qh                 = bq2->qh[iqs / 2];
    const int signs_packed_32    = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const std::uint8_t* signs_packed_8 = reinterpret_cast<const std::uint8_t*>(&signs_packed_32);

    iq_decoded_subblock_2s dec;
    dec.ls0 = bq2->scales[iqs / 2] & 0x0F;
    dec.ls1 = bq2->scales[iqs / 2] >> 4;
    dec.d_w = __half2float(bq2->d);

#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = reinterpret_cast<const int*>(
            iq_tables::iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));

        const int signs0 = static_cast<int>(
            vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) |
                        ((signs_packed_8[l0 / 2] & 0x0C) << 21),
                    0x00000000));
        const int signs1 = static_cast<int>(
            vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) |
                        ((signs_packed_8[l0 / 2] & 0xC0) << 17),
                    0x00000000));

        dec.g[l0 + 0] = static_cast<int>(vsub4(
            static_cast<unsigned>(grid_pos[0]) ^ static_cast<unsigned>(signs0),
            static_cast<unsigned>(signs0)));
        dec.g[l0 + 1] = static_cast<int>(vsub4(
            static_cast<unsigned>(grid_pos[1]) ^ static_cast<unsigned>(signs1),
            static_cast<unsigned>(signs1)));
    }
    return dec;
}

__device__ __forceinline__ iq_decoded_subblock_1s decode_iq3_xxs_subblock(const void* vbq, int kbx,
                                                                         int iqs) {
    const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vbq) + kbx;

    const int2 q3_packed      = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const std::uint8_t* q3    = reinterpret_cast<const std::uint8_t*>(&q3_packed);
    const std::uint32_t aux32 = static_cast<std::uint32_t>(get_int_b2(bq3->qs, QK_K / 16 + iqs / 2));

    iq_decoded_subblock_1s dec;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(static_cast<int>(iq_tables::iq3xxs_grid[q3[l0 + 0]]),
                                        static_cast<int>(iq_tables::iq3xxs_grid[q3[l0 + 1]]));
        const std::uint32_t signs = unpack_ksigns(static_cast<std::uint8_t>(aux32 >> (7 * l0 / 2)));

        const int signs0 = static_cast<int>(vcmpne4(signs & 0x08040201u, 0));
        dec.g[l0 + 0]    = static_cast<int>(vsub4(
            static_cast<unsigned>(grid_pos.x) ^ static_cast<unsigned>(signs0),
            static_cast<unsigned>(signs0)));

        const int signs1 = static_cast<int>(vcmpne4(signs & 0x80402010u, 0));
        dec.g[l0 + 1]    = static_cast<int>(vsub4(
            static_cast<unsigned>(grid_pos.y) ^ static_cast<unsigned>(signs1),
            static_cast<unsigned>(signs1)));
    }

    dec.ls  = static_cast<int>(aux32 >> 28);
    dec.d_w = __half2float(bq3->d);
    return dec;
}

__device__ __forceinline__ float dot_iq2_xxs_subblock(const iq_decoded_subblock_1s& dec,
                                                      const block_q8_1* a) {
    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sumi = dp4a(dec.g[k], get_int_b4(a->qs, k), sumi);
    }
    sumi = sumi * dec.ls / 8;
    return dec.d_w * __half2float(a->d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_iq2_xs_s_subblock(const iq_decoded_subblock_2s& dec,
                                                       const block_q8_1* a) {
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sumi0 = dp4a(dec.g[k], get_int_b4(a->qs, k), sumi0);
    }
#pragma unroll
    for (int k = 4; k < 8; ++k) {
        sumi1 = dp4a(dec.g[k], get_int_b4(a->qs, k), sumi1);
    }
    const int sumi = (sumi0 * dec.ls0 + sumi1 * dec.ls1 + (sumi0 + sumi1) / 2) / 4;
    return dec.d_w * __half2float(a->d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_iq3_xxs_subblock(const iq_decoded_subblock_1s& dec,
                                                      const block_q8_1* a) {
    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sumi = dp4a(dec.g[k], get_int_b4(a->qs, k), sumi);
    }
    sumi = (dec.ls * sumi + sumi / 2) / 2;
    return dec.d_w * __half2float(a->d) * static_cast<float>(sumi);
}

// ---------------------------------------------------------------------------------------------
// Exact 32-value dp4a dot against one Q8_1 block

template <GgmlType T>
__device__ __forceinline__ float dot_chunk(const void* block, int chunk, const block_q8_1* a) {
    if constexpr (T == GgmlType::Q8_0) {
        const auto* b = static_cast<const block_q8_0*>(block);
        int sumi      = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sumi = dp4a(get_int_b4(b->qs, j), get_int_b4(a->qs, j), sumi);
        }
        return __half2float(b->d) * __half2float(a->d) * static_cast<float>(sumi);
    } else if constexpr (T == GgmlType::Q4_0) {
        const auto* b = static_cast<const block_q4_0*>(block);
        int sumi      = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v  = get_int_b4(b->qs, j);
            const int lo = v & 0x0F0F0F0F;
            const int hi = (v >> 4) & 0x0F0F0F0F;
            const int u0 = get_int_b4(a->qs, j);
            const int u1 = get_int_b4(a->qs, j + 4);
            sumi         = dp4a(lo, u0, sumi);
            sumi         = dp4a(hi, u1, sumi);
        }
        return __half2float(b->d) *
               (__half2float(a->d) * static_cast<float>(sumi) - 8.0f * __half2float(a->s));
    } else if constexpr (T == GgmlType::IQ4_NL) {
        const auto* b = static_cast<const block_iq4_nl*>(block);
        int sumi      = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = get_int_from_table_16(get_int_b4(b->qs, i), iq_tables::kvalues_iq4nl);
            sumi         = dp4a(v.x, get_int_b4(a->qs, i + 0), sumi);
            sumi         = dp4a(v.y, get_int_b4(a->qs, i + 4), sumi);
        }
        return __half2float(b->d) * __half2float(a->d) * static_cast<float>(sumi);
    } else if constexpr (T == GgmlType::Q2_K) {
        const auto* b         = static_cast<const block_q2_K*>(block);
        const int n           = chunk >> 2;
        const int kk          = chunk & 3;
        const int sh          = 2 * kk;
        const std::uint8_t* q = b->qs + 32 * n;
        int sumi0 = 0, sumi1 = 0, sumq0 = 0, sumq1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int v = (get_int_b4(q, j) >> sh) & 0x03030303;
            const int u = get_int_b4(a->qs, j);
            if (j < 4) {
                sumi0 = dp4a(v, u, sumi0);
                sumq0 = dp4a(0x01010101, u, sumq0);
            } else {
                sumi1 = dp4a(v, u, sumi1);
                sumq1 = dp4a(0x01010101, u, sumq1);
            }
        }
        const int s0     = 8 * n + 2 * kk;
        const int s1     = s0 + 1;
        const float dall = __half2float(b->d);
        const float dmin = __half2float(b->dmin);
        const float da   = __half2float(a->d);
        return dall * da * static_cast<float>((b->scales[s0] & 0xF) * sumi0 +
                                             (b->scales[s1] & 0xF) * sumi1) -
               dmin * da * static_cast<float>((b->scales[s0] >> 4) * sumq0 +
                                             (b->scales[s1] >> 4) * sumq1);
    } else if constexpr (T == GgmlType::Q4_K) {
        const auto* b         = static_cast<const block_q4_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        get_scale_min_k4(chunk, b->scales, sc, m);
        int sumi = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int raw = get_int_b4(q, j);
            const int v   = high ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
            const int u   = get_int_b4(a->qs, j);
            sumi          = dp4a(v, u, sumi);
            sumq          = dp4a(0x01010101, u, sumq);
        }
        const float da = __half2float(a->d);
        return __half2float(b->d) * da * sc * static_cast<float>(sumi) -
               __half2float(b->dmin) * da * m * static_cast<float>(sumq);
    } else if constexpr (T == GgmlType::Q5_K) {
        const auto* b         = static_cast<const block_q5_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        get_scale_min_k4(chunk, b->scales, sc, m);
        int sumi = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int raw = get_int_b4(q, j);
            int v         = high ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
            const int hb  = (get_int_b4(b->qh, j) >> chunk) & 0x01010101;
            v |= hb << 4;
            const int u = get_int_b4(a->qs, j);
            sumi        = dp4a(v, u, sumi);
            sumq        = dp4a(0x01010101, u, sumq);
        }
        const float da = __half2float(a->d);
        return __half2float(b->d) * da * sc * static_cast<float>(sumi) -
               __half2float(b->dmin) * da * m * static_cast<float>(sumq);
    } else if constexpr (T == GgmlType::IQ2_XXS) {
        return dot_iq2_xxs_subblock(decode_iq2_xxs_subblock(block, 0, 2 * chunk), a);
    } else if constexpr (T == GgmlType::IQ2_XS) {
        return dot_iq2_xs_s_subblock(decode_iq2_xs_subblock(block, 0, 2 * chunk), a);
    } else if constexpr (T == GgmlType::IQ2_S) {
        return dot_iq2_xs_s_subblock(decode_iq2_s_subblock(block, 0, 2 * chunk), a);
    } else if constexpr (T == GgmlType::IQ3_XXS) {
        return dot_iq3_xxs_subblock(decode_iq3_xxs_subblock(block, 0, 2 * chunk), a);
    } else {
        static_assert(T != T, "dot_chunk: unsupported ggml type");
        return 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------
// 32-value dequantization (used by the batched GEMV and the WMMA prefill tiles)

__device__ __forceinline__ void expand_signed_bytes(const int g[8], float* y) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const std::int8_t* b = reinterpret_cast<const std::int8_t*>(&g[k]);
        y[4 * k + 0]         = static_cast<float>(b[0]);
        y[4 * k + 1]         = static_cast<float>(b[1]);
        y[4 * k + 2]         = static_cast<float>(b[2]);
        y[4 * k + 3]         = static_cast<float>(b[3]);
    }
}

template <GgmlType T>
__device__ __forceinline__ void dequant_chunk(const void* block, int chunk, float* y) {
    if constexpr (T == GgmlType::Q8_0) {
        const auto* b = static_cast<const block_q8_0*>(block);
        const float d = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = d * static_cast<float>(b->qs[j]);
    } else if constexpr (T == GgmlType::Q4_0) {
        const auto* b = static_cast<const block_q4_0*>(block);
        const float d = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * static_cast<float>(static_cast<int>(b->qs[j] & 0xF) - 8);
            y[j + 16] = d * static_cast<float>(static_cast<int>(b->qs[j] >> 4) - 8);
        }
    } else if constexpr (T == GgmlType::IQ4_NL) {
        const auto* b = static_cast<const block_iq4_nl*>(block);
        const float d = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * static_cast<float>(iq_tables::kvalues_iq4nl[b->qs[j] & 0xF]);
            y[j + 16] = d * static_cast<float>(iq_tables::kvalues_iq4nl[b->qs[j] >> 4]);
        }
    } else if constexpr (T == GgmlType::Q2_K) {
        const auto* b         = static_cast<const block_q2_K*>(block);
        const int n           = chunk >> 2;
        const int kk          = chunk & 3;
        const int sh          = 2 * kk;
        const std::uint8_t* q = b->qs + 32 * n;
        const float dall      = __half2float(b->d);
        const float dmin      = __half2float(b->dmin);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int s  = 8 * n + 2 * kk + (j / 16);
            const int qv = (q[j] >> sh) & 3;
            y[j]         = dall * static_cast<float>(b->scales[s] & 0xF) * static_cast<float>(qv) -
                   dmin * static_cast<float>(b->scales[s] >> 4);
        }
    } else if constexpr (T == GgmlType::Q4_K) {
        const auto* b         = static_cast<const block_q4_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        get_scale_min_k4(chunk, b->scales, sc, m);
        const float d1 = __half2float(b->d) * static_cast<float>(sc);
        const float m1 = __half2float(b->dmin) * static_cast<float>(m);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int qv = high ? static_cast<int>(q[j] >> 4) : static_cast<int>(q[j] & 0xF);
            y[j]         = d1 * static_cast<float>(qv) - m1;
        }
    } else if constexpr (T == GgmlType::Q5_K) {
        const auto* b         = static_cast<const block_q5_K*>(block);
        const int g           = chunk >> 1;
        const bool high       = (chunk & 1) != 0;
        const std::uint8_t* q = b->qs + 32 * g;
        std::uint8_t sc = 0, m = 0;
        get_scale_min_k4(chunk, b->scales, sc, m);
        const float d1 = __half2float(b->d) * static_cast<float>(sc);
        const float m1 = __half2float(b->dmin) * static_cast<float>(m);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int lo = high ? static_cast<int>(q[j] >> 4) : static_cast<int>(q[j] & 0xF);
            const int hb = (b->qh[j] >> chunk) & 1;
            y[j]         = d1 * static_cast<float>(lo + 16 * hb) - m1;
        }
    } else if constexpr (T == GgmlType::IQ2_XXS) {
        const auto dec = decode_iq2_xxs_subblock(block, 0, 2 * chunk);
        const float d  = dec.d_w * static_cast<float>(dec.ls) / 8.0f;
        float v[32];
        expand_signed_bytes(dec.g, v);
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = d * v[j];
    } else if constexpr (T == GgmlType::IQ2_XS || T == GgmlType::IQ2_S) {
        const auto dec = (T == GgmlType::IQ2_XS) ? decode_iq2_xs_subblock(block, 0, 2 * chunk)
                                                 : decode_iq2_s_subblock(block, 0, 2 * chunk);
        float v[32];
        expand_signed_bytes(dec.g, v);
        const float d0 = dec.d_w * static_cast<float>(2 * dec.ls0 + 1) / 8.0f;
        const float d1 = dec.d_w * static_cast<float>(2 * dec.ls1 + 1) / 8.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) y[j] = d0 * v[j];
#pragma unroll
        for (int j = 16; j < 32; ++j) y[j] = d1 * v[j];
    } else if constexpr (T == GgmlType::IQ3_XXS) {
        const auto dec = decode_iq3_xxs_subblock(block, 0, 2 * chunk);
        float v[32];
        expand_signed_bytes(dec.g, v);
        const float d = dec.d_w * static_cast<float>(2 * dec.ls + 1) / 4.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = d * v[j];
    } else {
        static_assert(T != T, "dequant_chunk: unsupported ggml type");
    }
}

// ---------------------------------------------------------------------------------------------
// Full-row dot: k values of `row` against `acts` (k/32 Q8_1 blocks). Fixed order, no atomics.

template <GgmlType T>
__device__ __forceinline__ float dot_row(const void* row, const block_q8_1* acts, int k) {
    constexpr Traits<T> tr;
    const int chunks = k / 32;
    float sum        = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int block = c / tr.kChunksPerBlock;
        const int chunk = c % tr.kChunksPerBlock;
        sum += dot_chunk<T>(static_cast<const std::uint8_t*>(row) +
                                static_cast<std::int64_t>(block) * tr.kBytesPerBlock,
                            chunk, acts + c);
    }
    return sum;
}

// ---------------------------------------------------------------------------------------------
// Unquantized rows (F32 / F16 / BF16 vectors)

template <GgmlType T>
__device__ __forceinline__ float dot_row_float(const void* row, const float* x, int k) {
    float sum = 0.0f;
    if constexpr (T == GgmlType::F32) {
        const float* w = static_cast<const float*>(row);
        for (int i = 0; i < k; ++i) sum += w[i] * x[i];
    } else if constexpr (T == GgmlType::F16) {
        const __half* w = static_cast<const __half*>(row);
        for (int i = 0; i < k; ++i) sum += __half2float(w[i]) * x[i];
    } else if constexpr (T == GgmlType::BF16) {
        const hip_bfloat16* w = static_cast<const hip_bfloat16*>(row);
        for (int i = 0; i < k; ++i) sum += bf16_to_float_d(w[i]) * x[i];
    }
    return sum;
}

// Dequantize `k` values of a row into BF16 (embedding gather).
template <GgmlType T>
__device__ __forceinline__ void dequant_row_bf16(const void* row, hip_bfloat16* dst, int k) {
    if constexpr (T == GgmlType::F32) {
        const float* w = static_cast<const float*>(row);
        for (int i = 0; i < k; ++i) dst[i] = bf16_from_float(w[i]);
    } else if constexpr (T == GgmlType::F16) {
        const __half* w = static_cast<const __half*>(row);
        for (int i = 0; i < k; ++i) dst[i] = bf16_from_float(__half2float(w[i]));
    } else if constexpr (T == GgmlType::BF16) {
        const hip_bfloat16* w = static_cast<const hip_bfloat16*>(row);
        for (int i = 0; i < k; ++i) dst[i] = w[i];
    } else {
        constexpr Traits<T> tr;
        float y[32];
        for (int c = 0; c < k / 32; ++c) {
            const int block = c / tr.kChunksPerBlock;
            const int chunk = c % tr.kChunksPerBlock;
            dequant_chunk<T>(static_cast<const std::uint8_t*>(row) +
                                 static_cast<std::int64_t>(block) * tr.kBytesPerBlock,
                             chunk, y);
#pragma unroll
            for (int j = 0; j < 32; ++j) dst[c * 32 + j] = bf16_from_float(y[j]);
        }
    }
}

}  // namespace qwr::kernels::ggml
