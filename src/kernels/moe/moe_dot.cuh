#pragma once
// Device-side ggml block decode + int8 dot products for the MoE expert kernels.
//
// One "group" is 32 consecutive reduction elements, which is exactly one q8_1 activation
// block. `load_group` decodes a group of one weight row into 8 packed int8 words plus the
// group scales, so the same decode feeds every token that routes to this expert (the slot-mask
// dedup) and every token of a prefill tile. `group_dot` then costs 8 integer dot products.
//
// gfx11 has no V_DOT4_I32_I8 (RDNA dropped it); the 4x int8 dot is V_DOT4_I32_IU8, reached
// through __builtin_amdgcn_sudot4 with both sources negated, so it evaluates int8 x int8.

#include "kernels/moe/moe_quant.h"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>

namespace qwr::kernels::moe_quant {

// ------------------------------------------------------------------------------- int8 dot
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

// Per-byte sign-magnitude -> two's complement. Each byte sits in its own 16-bit lane with
// bit 8 set, so the subtraction never borrows into the neighbouring byte.
__device__ __forceinline__ int neg_bytes(std::uint32_t mag, std::uint32_t smask) {
    const std::uint32_t lo = mag & 0x00ff00ffu, hi = (mag >> 8) & 0x00ff00ffu;
    const std::uint32_t sl = smask & 0x00ff00ffu, sh = (smask >> 8) & 0x00ff00ffu;
    const std::uint32_t rl = (((lo ^ sl) | 0x01000100u) - sl) & 0x00ff00ffu;
    const std::uint32_t rh = (((hi ^ sh) | 0x01000100u) - sh) & 0x00ff00ffu;
    return static_cast<int>(rl | (rh << 8));
}

// --------------------------------------------------------------------------------- a group
struct WGroup {
    int w[8];       // 32 decoded values as packed int8 (words 0..3: values 0..15)
    float d[2];     // value scale of words 0..3 / words 4..7 (already includes the block d)
    float bias[2];  // additive min term (K quants only), scaled by the q8 half sum
};

__device__ __forceinline__ void store_grid_pair(WGroup& o, int word, std::uint64_t grid,
                                                std::uint64_t smask) {
    o.w[word]     = neg_bytes(static_cast<std::uint32_t>(grid),
                              static_cast<std::uint32_t>(smask));
    o.w[word + 1] = neg_bytes(static_cast<std::uint32_t>(grid >> 32),
                              static_cast<std::uint32_t>(smask >> 32));
}

__device__ __forceinline__ void load_group_iq2_xxs(const std::uint8_t* b, int g, WGroup& o) {
    const std::uint32_t a0 = rd32(b + 2 + 8 * g);
    const std::uint32_t a1 = rd32(b + 2 + 8 * g + 4);
    const float db = f16_bits_to_f32(rd16(b)) *
                     (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    o.d[0] = o.d[1] = db;
    o.bias[0] = o.bias[1] = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t idx = (a0 >> (8 * l)) & 0xffu;
        store_grid_pair(o, 2 * l, kIq2xxs_grid[idx], kSignMask(a1 >> (7 * l)));
    }
}

__device__ __forceinline__ void load_group_iq2_xs(const std::uint8_t* b, int g, WGroup& o) {
    const float d = f16_bits_to_f32(rd16(b));
    const std::uint8_t sc = b[66 + g];
    o.d[0]    = d * (0.5f + static_cast<float>(sc & 0xf)) * 0.25f;
    o.d[1]    = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    o.bias[0] = o.bias[1] = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint16_t e = rd16(b + 2 + 2 * (4 * g + l));
        store_grid_pair(o, 2 * l, kIq2xs_grid[e & 511], kSignMask(e >> 9));
    }
}

__device__ __forceinline__ void load_group_iq2_s(const std::uint8_t* b, int g, WGroup& o) {
    const float d = f16_bits_to_f32(rd16(b));
    const std::uint8_t sc = b[74 + g];
    o.d[0]    = d * (0.5f + static_cast<float>(sc & 0xf)) * 0.25f;
    o.d[1]    = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    o.bias[0] = o.bias[1] = 0.0f;
    const std::uint8_t qh = b[66 + g];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint32_t idx =
            static_cast<std::uint32_t>(b[2 + 4 * g + l]) |
            ((static_cast<std::uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
        store_grid_pair(o, 2 * l, kIq2s_grid[idx], kSignMask8(b[2 + 32 + 4 * g + l]));
    }
}

__device__ __forceinline__ void load_group_iq3_xxs(const std::uint8_t* b, int g, WGroup& o) {
    const std::uint32_t aux32 = rd32(b + 2 + 64 + 4 * g);
    const float db = f16_bits_to_f32(rd16(b)) *
                     (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    o.d[0] = o.d[1] = db;
    o.bias[0] = o.bias[1] = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const std::uint64_t sm = kSignMask(aux32 >> (7 * l));
        o.w[2 * l]     = neg_bytes(kIq3xxs_grid[b[2 + 8 * g + 2 * l + 0]],
                                   static_cast<std::uint32_t>(sm));
        o.w[2 * l + 1] = neg_bytes(kIq3xxs_grid[b[2 + 8 * g + 2 * l + 1]],
                                   static_cast<std::uint32_t>(sm >> 32));
    }
}

__device__ __forceinline__ void load_group_q2k(const std::uint8_t* b, int g, WGroup& o) {
    const float d    = f16_bits_to_f32(rd16(b + 80));
    const float dmin = f16_bits_to_f32(rd16(b + 82));
    const std::uint8_t* q = b + 16 + (g / 4) * 32;
    const int shift = 2 * (g % 4);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const std::uint8_t sc = b[2 * g + h];
        o.d[h]    = d * static_cast<float>(sc & 0xF);
        o.bias[h] = -(dmin * static_cast<float>(sc >> 4));
        const std::uint8_t* qq = q + h * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o.w[4 * h + i] = static_cast<int>((rd32(qq + 4 * i) >> shift) & 0x03030303u);
        }
    }
}

__device__ __forceinline__ void load_group_q4k(const std::uint8_t* b, int g, WGroup& o) {
    const float d    = f16_bits_to_f32(rd16(b));
    const float dmin = f16_bits_to_f32(rd16(b + 2));
    std::uint8_t sc, mn;
    q4k_scale_min(g, b + 4, sc, mn);
    o.d[0] = o.d[1] = d * static_cast<float>(sc);
    o.bias[0] = o.bias[1] = -(dmin * static_cast<float>(mn));
    const std::uint8_t* q = b + 16 + (g / 2) * 32;
    const int shift = (g & 1) * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        o.w[i] = static_cast<int>((rd32(q + 4 * i) >> shift) & 0x0F0F0F0Fu);
    }
}

// Runtime dispatch on the ggml type (uniform branch across the wave; one per group decode).
__device__ __forceinline__ void load_group(std::uint32_t type, const std::uint8_t* b, int g,
                                           WGroup& o) {
    switch (static_cast<QType>(type)) {
    case QType::IQ2_XXS: load_group_iq2_xxs(b, g, o); break;
    case QType::IQ2_XS:  load_group_iq2_xs(b, g, o); break;
    case QType::IQ2_S:   load_group_iq2_s(b, g, o); break;
    case QType::IQ3_XXS: load_group_iq3_xxs(b, g, o); break;
    case QType::Q2_K:    load_group_q2k(b, g, o); break;
    case QType::Q4_K:    load_group_q4k(b, g, o); break;
    default:
        for (int i = 0; i < 8; ++i) o.w[i] = 0;
        o.d[0] = o.d[1] = 0.0f;
        o.bias[0] = o.bias[1] = 0.0f;
        break;
    }
}

// Sum of 32 weight values times 32 int8 activations, scaled per type.
__device__ __forceinline__ float group_dot(const WGroup& w, const MoeQ8_1& q) {
    const int* qw = reinterpret_cast<const int*>(q.qs);
    int a0 = dp4a(w.w[0], qw[0], 0);
    a0 = dp4a(w.w[1], qw[1], a0);
    a0 = dp4a(w.w[2], qw[2], a0);
    a0 = dp4a(w.w[3], qw[3], a0);
    int a1 = dp4a(w.w[4], qw[4], 0);
    a1 = dp4a(w.w[5], qw[5], a1);
    a1 = dp4a(w.w[6], qw[6], a1);
    a1 = dp4a(w.w[7], qw[7], a1);
    const float dq = f16_bits_to_f32(q.d);
    return dq * (w.d[0] * static_cast<float>(a0) + w.d[1] * static_cast<float>(a1)) +
           dq * (w.bias[0] * static_cast<float>(q.s0) + w.bias[1] * static_cast<float>(q.s1));
}

// ------------------------------------------------------------------------ typed group decode
// Compile-time (QType) variant of the decode above, used by the decode/verify kernels. Same math
// and the same byte-level int8 operands as `load_group`/`group_dot` (which stay for the prefill
// matmuls), with three differences that matter inside a fully unrolled inner loop:
//   * no runtime type switch: the whole decode is one `if constexpr` chain;
//   * the zero min term of the IQ formats is never built, loaded or multiplied;
//   * the 256-value super-block header (d, dmin) is converted once per block, not per group.
//
// All IQ lattice magnitudes live in 1..62 (no zero byte anywhere in kIq2xxs/kIq2xs/kIq2s/
// kIq3xxs), so folding the sign bits with a per-byte xor + increment is carry-free and produces
// exactly the two's complement bytes of `neg_bytes` (m -> 256 - m == -m as int8).

__device__ __forceinline__ int neg_bytes_fast(std::uint32_t mag, std::uint32_t smask) {
    return static_cast<int>((mag ^ smask) + (smask & 0x01010101u));
}

// K-quants carry an additive min term (`-dmin * m`) that must be scaled by the q8 half sums.
constexpr bool has_min_term(QType t) noexcept { return t == QType::Q2_K || t == QType::Q4_K; }

// 8 sign bits -> per-byte 0xff mask, for IQ2_S (which stores all eight sign bits, no parity).
// The arithmetic expansion in `kSignMask8` costs ~24 ALU ops per 32-value group; a 2 KB table
// read replaces it (the same trick the IQ2_XXS / IQ2_XS / IQ3_XXS sign table already uses).
struct SignMask8Table {
    std::uint64_t v[256];
    constexpr SignMask8Table() : v{} {
        for (int s = 0; s < 256; ++s) {
            std::uint64_t m = 0;
            for (int j = 0; j < 8; ++j) {
                if (s & (1 << j)) m |= static_cast<std::uint64_t>(0xff) << (8 * j);
            }
            v[s] = m;
        }
    }
};
inline constexpr SignMask8Table kSignMask8Table{};
MOE_HD inline constexpr std::uint64_t kSignMask8Fast(std::uint32_t signs8) {
    return kSignMask8Table.v[signs8 & 0xffu];
}

// Per-super-block header: the scale conversions are the expensive part of a group decode and
// are invariant across the eight 32-value groups of a 256-value block.
template <QType T>
struct BlockHead {
    const std::uint8_t* b;
    float d;
    float dmin;
};

template <QType T>
__device__ __forceinline__ BlockHead<T> block_head(const std::uint8_t* b) {
    BlockHead<T> h{b, 0.0f, 0.0f};
    if constexpr (T == QType::Q2_K) {
        h.d = f16_bits_to_f32(rd16(b + 80));
        h.dmin = f16_bits_to_f32(rd16(b + 82));
    } else if constexpr (T == QType::Q4_K) {
        h.d = f16_bits_to_f32(rd16(b));
        h.dmin = f16_bits_to_f32(rd16(b + 2));
    } else {
        h.d = f16_bits_to_f32(rd16(b));
    }
    return h;
}

__device__ __forceinline__ void store_grid_pair_fast(WGroup& o, int word, std::uint64_t grid,
                                                     std::uint64_t smask) {
    o.w[word]     = neg_bytes_fast(static_cast<std::uint32_t>(grid),
                                   static_cast<std::uint32_t>(smask));
    o.w[word + 1] = neg_bytes_fast(static_cast<std::uint32_t>(grid >> 32),
                                   static_cast<std::uint32_t>(smask >> 32));
}

template <QType T>
__device__ __forceinline__ void load_group_t(const BlockHead<T>& h, int g, WGroup& o) {
    const std::uint8_t* b = h.b;
    if constexpr (T == QType::IQ2_XXS) {
        const std::uint32_t a0 = rd32(b + 2 + 8 * g);
        const std::uint32_t a1 = rd32(b + 2 + 8 * g + 4);
        o.d[0] = o.d[1] = h.d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t idx = (a0 >> (8 * l)) & 0xffu;
            store_grid_pair_fast(o, 2 * l, kIq2xxs_grid[idx], kSignMask(a1 >> (7 * l)));
        }
    } else if constexpr (T == QType::IQ2_XS) {
        const std::uint8_t sc = b[66 + g];
        o.d[0] = h.d * (0.5f + static_cast<float>(sc & 0xf)) * 0.25f;
        o.d[1] = h.d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint16_t e = rd16(b + 2 + 2 * (4 * g + l));
            store_grid_pair_fast(o, 2 * l, kIq2xs_grid[e & 511], kSignMask(e >> 9));
        }
    } else if constexpr (T == QType::IQ2_S) {
        const std::uint8_t sc = b[74 + g];
        o.d[0] = h.d * (0.5f + static_cast<float>(sc & 0xf)) * 0.25f;
        o.d[1] = h.d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const std::uint32_t qh = b[66 + g];
        const std::uint32_t qsv = rd32(b + 2 + 4 * g);            // 4 low grid indices
        const std::uint32_t sgv = rd32(b + 2 + 32 + 4 * g);       // 4 sign bytes
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t idx = ((qsv >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u);
            const std::uint32_t signs = (sgv >> (8 * l)) & 0xffu;
            store_grid_pair_fast(o, 2 * l, kIq2s_grid[idx], kSignMask8Fast(signs));
        }
    } else if constexpr (T == QType::IQ3_XXS) {
        const std::uint32_t aux32 = rd32(b + 2 + 64 + 4 * g);
        const float db = h.d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        o.d[0] = o.d[1] = db;
        const std::uint64_t gi = static_cast<std::uint64_t>(rd32(b + 2 + 8 * g)) |
                                 (static_cast<std::uint64_t>(rd32(b + 2 + 8 * g + 4)) << 32);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint64_t sm = kSignMask(aux32 >> (7 * l));
            o.w[2 * l] = neg_bytes_fast(kIq3xxs_grid[(gi >> (8 * (2 * l))) & 0xffu],
                                        static_cast<std::uint32_t>(sm));
            o.w[2 * l + 1] = neg_bytes_fast(kIq3xxs_grid[(gi >> (8 * (2 * l + 1))) & 0xffu],
                                            static_cast<std::uint32_t>(sm >> 32));
        }
    } else if constexpr (T == QType::Q2_K) {
        const std::uint32_t sc2 = rd32(b + 2 * g);                // (sc0, m0, sc1, m1)
        const std::uint8_t* q = b + 16 + (g / 4) * 32;
        const int shift = 2 * (g % 4);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const std::uint32_t sbyte = (sc2 >> (8 * hh)) & 0xffu;
            const std::uint32_t sc = sbyte & 0x0fu;
            const std::uint32_t mn = sbyte >> 4;
            o.d[hh] = h.d * static_cast<float>(sc);
            o.bias[hh] = -(h.dmin * static_cast<float>(mn));
            const std::uint8_t* qq = q + hh * 16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o.w[4 * hh + i] = static_cast<int>((rd32(qq + 4 * i) >> shift) & 0x03030303u);
            }
        }
    } else if constexpr (T == QType::Q4_K) {
        std::uint8_t sc, mn;
        q4k_scale_min(g, b + 4, sc, mn);
        o.d[0] = o.d[1] = h.d * static_cast<float>(sc);
        o.bias[0] = o.bias[1] = -(h.dmin * static_cast<float>(mn));
        const std::uint8_t* q = b + 16 + (g / 2) * 32;
        const int shift = (g & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o.w[i] = static_cast<int>((rd32(q + 4 * i) >> shift) & 0x0F0F0F0Fu);
        }
    }
}

template <QType T>
__device__ __forceinline__ void load_group_t(const std::uint8_t* b, int g, WGroup& o) {
    const BlockHead<T> h = block_head<T>(b);
    load_group_t<T>(h, g, o);
}

// 32 int8 activations of one q8_1 block held in registers (4 x 64-bit loads instead of the 9
// scalars `group_dot` would fetch per token, and no LDS copy of the activation block).
struct Q8Reg {
    int w[8];
    float d;   // activation scale
    float s0;  // half-block int sums (only Q2_K/Q4_K)
    float s1;
};

template <bool WithMin>
__device__ __forceinline__ void load_q8_reg(const MoeQ8_1* __restrict__ p, Q8Reg& o) {
    const uint2* q = reinterpret_cast<const uint2*>(p->qs);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 v = q[i];
        o.w[2 * i]     = static_cast<int>(v.x);
        o.w[2 * i + 1] = static_cast<int>(v.y);
    }
    o.d = f16_bits_to_f32(static_cast<std::uint16_t>(rd32(p) & 0xffffu));
    if constexpr (WithMin) {
        const std::uint32_t ss = rd32(reinterpret_cast<const std::uint8_t*>(p) + 4);
        o.s0 = static_cast<float>(static_cast<std::int16_t>(ss & 0xffffu));
        o.s1 = static_cast<float>(static_cast<std::int16_t>(ss >> 16));
    } else {
        o.s0 = 0.0f;
        o.s1 = 0.0f;
    }
}

// Same expression, operand order and rounding as `group_dot`, minus the (exactly zero) min term
// of the IQ formats.
template <QType T>
__device__ __forceinline__ float dot_q8_reg(const WGroup& w, const Q8Reg& q) {
    int a0 = dp4a(w.w[0], q.w[0], 0);
    a0 = dp4a(w.w[1], q.w[1], a0);
    a0 = dp4a(w.w[2], q.w[2], a0);
    a0 = dp4a(w.w[3], q.w[3], a0);
    int a1 = dp4a(w.w[4], q.w[4], 0);
    a1 = dp4a(w.w[5], q.w[5], a1);
    a1 = dp4a(w.w[6], q.w[6], a1);
    a1 = dp4a(w.w[7], q.w[7], a1);
    const float r = q.d * (w.d[0] * static_cast<float>(a0) + w.d[1] * static_cast<float>(a1));
    if constexpr (has_min_term(T)) {
        return r + q.d * (w.bias[0] * q.s0 + w.bias[1] * q.s1);
    } else {
        return r;
    }
}

// Convenience wrappers for the LDS/`MoeQ8_1&` shape (used where a whole block is in registers).
template <QType T>
__device__ __forceinline__ float group_dot_t(const WGroup& w, const MoeQ8_1& q) {
    Q8Reg r;
    load_q8_reg<has_min_term(T)>(&q, r);
    return dot_q8_reg<T>(w, r);
}

// ---------------------------------------------------------------------------------- helpers
__device__ __forceinline__ float bf16_to_f32(std::uint16_t h) {
    return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float f) {
    const std::uint32_t u = __float_as_uint(f);
    const std::uint32_t r = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<std::uint16_t>((u + r) >> 16);
}

// Quantize 32 bf16 activations into one q8_1 block (ggml quantize_q8_1).
__device__ __forceinline__ void quantize_bf16_32(const std::uint16_t* __restrict__ x,
                                                 MoeQ8_1& out) {
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = bf16_to_f32(x[i]);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    int s0 = 0, s1 = 0;
    int packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int p = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = static_cast<int>(rintf(v[4 * i + j] * id));
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            p |= (q & 0xff) << (8 * j);
            (4 * i + j < 16 ? s0 : s1) += q;
        }
        packed[i] = p;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) reinterpret_cast<int*>(out.qs)[i] = packed[i];
    out.d  = f32_to_f16_bits(d);
    out.s  = f32_to_f16_bits(d * static_cast<float>(s0 + s1));
    out.s0 = static_cast<std::int16_t>(s0);
    out.s1 = static_cast<std::int16_t>(s1);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// (score, id) total order: higher score wins, ties go to the lower id.
__device__ __forceinline__ std::uint64_t order_key(float score, int id) {
    const std::uint32_t u = __float_as_uint(score);
    const std::uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<std::uint64_t>(k) << 32) | static_cast<std::uint32_t>(255 - id);
}

__device__ __forceinline__ int key_id(std::uint64_t key) {
    return 255 - static_cast<int>(key & 0xffffu);
}

__device__ __forceinline__ float key_score(std::uint64_t key) {
    const std::uint32_t k = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

}  // namespace qwr::kernels::moe_quant

#endif  // __HIPCC__
