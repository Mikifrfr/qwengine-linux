#pragma once
// ggml block-quant support for the MoE kernels (Q4 blueprint §3.5.3 "self-contained").
//
// This file is header-only and has no HIP dependency so the same code runs on the host
// (CPU reference in tests/test_moe.cpp) and in device code. Block layouts, grid tables and
// value reconstruction are byte-identical to ggml (ggml-common.h, ggml-quants.c).
//
// Included formats (every expert tensor type the Qwen4 GGUF carries):
//   IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ2_S (22), Q2_K (10), Q4_K (12)
//
// Layout recap (QK_K = 256 values per block, ggml `ne0` innermost):
//   block_iq2_xxs  2 + 64          = 66 B   1 grid index / 8 values, 7-bit signs / 8 values
//   block_iq2_xs   2 + 64 + 8      = 74 B   2 scales / 32 values
//   block_iq2_s    2 + 64 + 8 + 8  = 82 B   2 scales / 32 values, separate sign bytes
//   block_iq3_xxs  2 + 96          = 98 B   1 grid index / 4 values, 7-bit signs / 8 values
//   block_q4_K     2 + 2 + 12 +128 = 144 B  6-bit scale+min / 32 values
//   block_q2_K     16 + 64 + 2 + 2 = 84 B   4-bit scale+min / 16 values

#include "kernels/moe/moe_tables.h"

#include <math.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define MOE_HD __host__ __device__
#else
#define MOE_HD
#endif

namespace qwr::kernels {

// ------------------------------------------------------------------------------------ q8_1
// 32 activations as int8 plus the scale, extended with the two half-block int sums the
// Q2_K min term needs (ggml's block_q8_1 only carries the full sum).
struct alignas(8) MoeQ8_1 {
    std::uint16_t d;   // fp16: amax / 127
    std::uint16_t s;   // fp16: d * sum(qs)
    std::int16_t s0;   // sum(qs[ 0..15])
    std::int16_t s1;   // sum(qs[16..31])
    std::int8_t qs[32];
};
static_assert(sizeof(MoeQ8_1) == 40, "MoeQ8_1 must stay 40 bytes");
static_assert(offsetof(MoeQ8_1, qs) == 8, "MoeQ8_1.qs must be 4-byte aligned");

namespace moe_quant {

// ------------------------------------------------------------------------------- fp16 bits
// Portable IEEE half round-trip (round-to-nearest-even) so the host reference and the device
// kernels see exactly the same block scales.
MOE_HD inline std::uint16_t f32_to_f16_bits(float f) {
    std::uint32_t x;
    __builtin_memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    std::uint32_t mag = x & 0x7fffffffu;
    if (mag >= 0x7f800000u) {  // inf / nan
        return static_cast<std::uint16_t>(sign | 0x7c00u | ((mag > 0x7f800000u) ? 0x200u : 0u));
    }
    if (mag >= 0x47800000u) {  // overflow -> inf
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (mag < 0x38800000u) {  // subnormal half or zero
        if (mag < 0x33000000u) return static_cast<std::uint16_t>(sign);
        const int shift = 126 - static_cast<int>(mag >> 23);
        std::uint32_t m = (mag & 0x7fffffu) | 0x800000u;
        std::uint32_t r = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (r & 1u))) ++r;
        return static_cast<std::uint16_t>(sign | r);
    }
    std::uint32_t r = mag - 0x38000000u;  // rebias
    const std::uint32_t rem = r & 0x1fffu;
    r >>= 13;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<std::uint16_t>(sign | r);
}

MOE_HD inline float f16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x3ffu;
    std::uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {  // subnormal
            int e = -1;
            std::uint32_t m = mant;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            out = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    __builtin_memcpy(&f, &out, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------------- formats
enum class QType : std::uint32_t {
    Q2_K     = 10,
    Q4_K     = 12,
    IQ2_XXS  = 16,
    IQ2_XS   = 17,
    IQ3_XXS  = 18,
    IQ2_S    = 22,
};

inline constexpr int kQk = 256;    // values per block
inline constexpr int kQGroup = 32; // values per q8_1 group

constexpr bool supported(QType t) noexcept {
    switch (t) {
    case QType::Q2_K:
    case QType::Q4_K:
    case QType::IQ2_XXS:
    case QType::IQ2_XS:
    case QType::IQ3_XXS:
    case QType::IQ2_S:
        return true;
    }
    return false;
}

// ggml GgmlType numeric values are the enum values; returns false for anything else.
constexpr bool supported_ggml_type(std::uint32_t t) noexcept {
    return supported(static_cast<QType>(t));
}

constexpr int block_bytes(QType t) noexcept {
    switch (t) {
    case QType::Q2_K:    return 84;
    case QType::Q4_K:    return 144;
    case QType::IQ2_XXS: return 66;
    case QType::IQ2_XS:  return 74;
    case QType::IQ3_XXS: return 98;
    case QType::IQ2_S:   return 82;
    }
    return 0;
}

// Bytes of one output row of `k` values (k % 256 == 0).
constexpr std::uint32_t row_bytes(QType t, std::int32_t k) noexcept {
    return static_cast<std::uint32_t>((k / kQk) * block_bytes(t));
}

// ------------------------------------------------------------------------------- bit helpers
// Per-byte 0xff masks for the 7-bit sign indices of the IQ formats (bit j -> byte j negative;
// bit 7 = odd parity of low 7 bits, matching ggml ksigns_iq2xs).
struct SignMaskTable {
    std::uint64_t v[128];
    constexpr SignMaskTable() : v{} {
        for (int s = 0; s < 128; ++s) {
            int p = 0;
            for (int j = 0; j < 7; ++j) p ^= (s >> j) & 1;
            const int s8 = s | (p << 7);
            std::uint64_t m = 0;
            for (int j = 0; j < 8; ++j) {
                if (s8 & (1 << j)) m |= static_cast<std::uint64_t>(0xff) << (8 * j);
            }
            v[s] = m;
        }
    }
};
inline constexpr SignMaskTable kSignMaskTable{};
MOE_HD inline constexpr std::uint64_t kSignMask(std::uint32_t signs7) {
    return kSignMaskTable.v[signs7 & 127u];
}
// Raw 8-bit sign mask (IQ2_S stores all 8 sign bits directly, no parity bit).
MOE_HD inline constexpr std::uint64_t kSignMask8(std::uint32_t signs8) {
    std::uint64_t m = 0;
    for (int j = 0; j < 8; ++j) {
        if (signs8 & (1u << j)) m |= static_cast<std::uint64_t>(0xff) << (8 * j);
    }
    return m;
}

// 6-bit scale/min pair of Q4_K (ggml get_scale_min_k4).
MOE_HD inline void q4k_scale_min(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

MOE_HD inline std::uint16_t rd16(const void* p) {
    std::uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
MOE_HD inline std::uint32_t rd32(const void* p) {
    std::uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}
MOE_HD inline std::uint64_t rd64(const void* p) {
    std::uint64_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Reconstruct all 256 values of one block as float (ggml dequantize_row_* semantics).
// `blk` points at the first byte of the block.
MOE_HD inline void dequant_block(QType type, const void* blk, float* y) {
    const std::uint8_t* b = static_cast<const std::uint8_t*>(blk);
    switch (type) {
    case QType::IQ2_XXS: {
        const float d = f16_bits_to_f32(rd16(b));
        const std::uint16_t* qs = reinterpret_cast<const std::uint16_t*>(b + 2);
        for (int ib = 0; ib < 8; ++ib) {
            std::uint32_t aux32[2];
            __builtin_memcpy(aux32, qs + 4 * ib, sizeof(aux32));
            const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
            const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t grid = kIq2xxs_grid[aux8[l]];
                const std::uint8_t signs = static_cast<std::uint8_t>((aux32[1] >> (7 * l)) & 127);
                const std::uint64_t smask = kSignMask(signs);
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((grid >> (8 * j)) & 0xffu);
                    y[ib * 32 + l * 8 + j] = (smask >> (8 * j)) & 1u ? -db * mag : db * mag;
                }
            }
        }
        break;
    }
    case QType::IQ2_XS: {
        const float d = f16_bits_to_f32(rd16(b));
        const std::uint16_t* q2 = reinterpret_cast<const std::uint16_t*>(b + 2);
        const std::uint8_t* scales = b + 66;
        for (int ib = 0; ib < 8; ++ib) {
            const float db[2] = {d * (0.5f + static_cast<float>(scales[ib] & 0xf)) * 0.25f,
                                 d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const std::uint16_t e = q2[4 * ib + l];
                const std::uint64_t grid = kIq2xs_grid[e & 511];
                const std::uint64_t smask = kSignMask(e >> 9);
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((grid >> (8 * j)) & 0xffu);
                    const float v = (smask >> (8 * j)) & 1u ? -db[l / 2] * mag : db[l / 2] * mag;
                    y[ib * 32 + l * 8 + j] = v;
                }
            }
        }
        break;
    }
    case QType::IQ2_S: {
        const float d = f16_bits_to_f32(rd16(b));
        const std::uint8_t* qs = b + 2;
        const std::uint8_t* qh = b + 66;
        const std::uint8_t* signs = qs + 32;
        const std::uint8_t* scales = b + 74;
        for (int ib = 0; ib < 8; ++ib) {
            const float db[2] = {d * (0.5f + static_cast<float>(scales[ib] & 0xf)) * 0.25f,
                                 d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const int idx = qs[4 * ib + l] |
                                ((static_cast<int>(qh[ib]) << (8 - 2 * l)) & 0x300);
                const std::uint64_t grid = kIq2s_grid[idx];
                const std::uint64_t smask = kSignMask8(signs[4 * ib + l]);
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((grid >> (8 * j)) & 0xffu);
                    const float v = (smask >> (8 * j)) & 1u ? -db[l / 2] * mag : db[l / 2] * mag;
                    y[ib * 32 + l * 8 + j] = v;
                }
            }
        }
        break;
    }
    case QType::IQ3_XXS: {
        const float d = f16_bits_to_f32(rd16(b));
        const std::uint8_t* qs = b + 2;
        const std::uint8_t* ss = qs + 64;
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t aux32 = rd32(ss + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t signs = static_cast<std::uint8_t>((aux32 >> (7 * l)) & 127);
                const std::uint64_t smask = kSignMask(signs);
                const std::uint32_t g1 = kIq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                const std::uint32_t g2 = kIq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
                    y[ib * 32 + l * 8 + j]     = (smask >> (8 * j)) & 1u ? -db * m1 : db * m1;
                    y[ib * 32 + l * 8 + j + 4] = (smask >> (8 * (j + 4))) & 1u ? -db * m2 : db * m2;
                }
            }
        }
        break;
    }
    case QType::Q4_K: {
        const float d    = f16_bits_to_f32(rd16(b));
        const float dmin = f16_bits_to_f32(rd16(b + 2));
        const std::uint8_t* scales = b + 4;
        const std::uint8_t* qs = b + 16;
        for (int g = 0; g < 8; ++g) {
            std::uint8_t sc, m;
            q4k_scale_min(g, scales, sc, m);
            const float dl = d * static_cast<float>(sc);
            const float ml = dmin * static_cast<float>(m);
            const std::uint8_t* q = qs + (g / 2) * 32;
            const int shift = (g & 1) * 4;
            for (int l = 0; l < 32; ++l) {
                y[g * 32 + l] = dl * static_cast<float>((q[l] >> shift) & 0xF) - ml;
            }
        }
        break;
    }
    case QType::Q2_K: {
        const std::uint8_t* scales = b;
        const std::uint8_t* qs = b + 16;
        const float d    = f16_bits_to_f32(rd16(b + 80));
        const float dmin = f16_bits_to_f32(rd16(b + 82));
        for (int g = 0; g < 8; ++g) {
            const std::uint8_t* q = qs + (g / 4) * 32;
            const int shift = 2 * (g % 4);
            for (int h = 0; h < 2; ++h) {
                const std::uint8_t sc = scales[2 * g + h];
                const float dl = d * static_cast<float>(sc & 0xF);
                const float ml = dmin * static_cast<float>(sc >> 4);
                const std::uint8_t* qq = q + h * 16;
                for (int l = 0; l < 16; ++l) {
                    y[g * 32 + h * 16 + l] =
                        dl * static_cast<float>((qq[l] >> shift) & 3) - ml;
                }
            }
        }
        break;
    }
    }
}

// Dequantize `n` consecutive blocks.
MOE_HD inline void dequant_blocks(QType type, const void* blk, int n, float* y) {
    const int nb = block_bytes(type);
    const std::uint8_t* p = static_cast<const std::uint8_t*>(blk);
    for (int i = 0; i < n; ++i) dequant_block(type, p + i * nb, y + i * kQk);
}

// ggml-style Q8_1 activation quantization (32 values). Used by the device kernels and by the
// CPU reference so both sides quantize identically.
MOE_HD inline void quantize_q8_1(const float* v, MoeQ8_1& out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fabsf(v[i]) > amax ? fabsf(v[i]) : amax;
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
        const int q = static_cast<int>(::rintf(v[i] * id));
        out.qs[i] = static_cast<std::int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
        (i < 16 ? s0 : s1) += out.qs[i];
    }
    out.d  = f32_to_f16_bits(d);
    out.s  = f32_to_f16_bits(d * static_cast<float>(s0 + s1));
    out.s0 = static_cast<std::int16_t>(s0);
    out.s1 = static_cast<std::int16_t>(s1);
}

}  // namespace moe_quant
}  // namespace qwr::kernels
