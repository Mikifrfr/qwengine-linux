// QR2 acceptance test: every GGUF type's GEMV (T=1), batched GEMV (T=8) and WMMA prefill
// (T=32) against an independent CPU reference that decodes the same block bytes.
//
// The reference uses ggml's documented layouts (the dequantize.cuh formulas) with scalar grid
// lookups and double accumulation; the kernels use packed dp4a and float accumulation. T=1 and
// T=8 both run on Q8_1-quantized activations, so they are held to the same 1e-2 relative rms
// (the F16/F32/BF16 paths stay at 1e-4); T=8 must additionally be bitwise identical to eight
// single-row launches. A second call must be bitwise identical.
#include "core/device.h"
#include "kernels/common/ggml_types.h"
#include "kernels/common/gpu_types.h"
#include "kernels/common/iq_tables.cuh"
#include "kernels/linear/linear.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using qwr::kernels::GgmlType;
using qwr::kernels::LinearEpilogueParams;
using qwr::kernels::QWeight;
using qwr::kernels::ggml::block_q2_K;
using qwr::kernels::ggml::block_q4_0;
using qwr::kernels::ggml::block_q4_K;
using qwr::kernels::ggml::block_q5_K;
using qwr::kernels::ggml::block_q8_0;
using qwr::kernels::ggml::block_iq2_s;
using qwr::kernels::ggml::block_iq2_xs;
using qwr::kernels::ggml::block_iq2_xxs;
using qwr::kernels::ggml::block_iq3_xxs;
using qwr::kernels::ggml::block_iq4_nl;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

float bf16_round(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float r = 0.0f;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

float half_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t sign = (bits & 0x8000u) ? 0x80000000u : 0u;
    const std::uint32_t exp  = (bits >> 10) & 0x1Fu;
    const std::uint32_t mant = bits & 0x3FFu;
    std::uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

std::uint16_t f32_to_half_bits(float x) {
    const __half h = __float2half(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// ---------------------------------------------------------------------------------------------
// Block encoders: produce well-formed blocks from FP32 values (IQ payloads stay random, with a
// fixed block scale, so the test checks decode agreement rather than quantizer quality).

void encode_q8_0(const float* x, block_q8_0& b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    b.d           = __float2half(d);
    for (int j = 0; j < 32; ++j) {
        const int q = d == 0.0f ? 0 : static_cast<int>(std::lround(x[j] / d));
        b.qs[j]     = static_cast<std::int8_t>(std::clamp(q, -127, 127));
    }
}

void encode_q4_0(const float* x, block_q4_0& b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 8.0f;  // ggml q4_0 keeps magnitudes in [-8, 7]
    b.d           = __float2half(d);
    for (int j = 0; j < 16; ++j) {
        const int q0 = std::clamp(static_cast<int>(std::lround(x[j] / d)) + 8, 0, 15);
        const int q1 = std::clamp(static_cast<int>(std::lround(x[j + 16] / d)) + 8, 0, 15);
        b.qs[j]      = static_cast<std::uint8_t>(q0 | (q1 << 4));
    }
}

void encode_iq4_nl(const float* x, block_iq4_nl& b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    b.d           = __float2half(d);
    for (int j = 0; j < 32; ++j) {
        int best = 0;
        float err = 1e30f;
        for (int k = 0; k < 16; ++k) {
            const float e = std::fabs(x[j] - d * qwr::kernels::iq_tables::kvalues_iq4nl[k]);
            if (e < err) {
                err  = e;
                best = k;
            }
        }
        if (j < 16) {
            b.qs[j] = static_cast<std::uint8_t>(best);
        } else {
            b.qs[j - 16] = static_cast<std::uint8_t>(b.qs[j - 16] | (best << 4));
        }
    }
}

void set_scale_min_1(std::uint8_t* scales) {
    // sc = 1, m = 0 for all eight sub-blocks.
    for (int j = 0; j < 4; ++j) {
        scales[j]     = 1;
        scales[j + 4] = 0;
    }
    for (int j = 8; j < 12; ++j) scales[j] = 0x01;
}

void encode_q4_K(const float* x, block_q4_K& b) {
    float amax = 1e-8f;
    for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 7.0f;
    b.d           = __float2half(d);
    b.dmin        = __float2half(0.0f);
    set_scale_min_1(b.scales);
    for (int j = 0; j < 256; ++j) {
        const int q = std::clamp(static_cast<int>(std::lround(x[j] / d)), -8, 7) & 0xF;
        const int byte = 32 * (j / 64) + (j % 32);
        if ((j % 64) < 32) {
            b.qs[byte] = static_cast<std::uint8_t>((b.qs[byte] & 0xF0) | q);
        } else {
            b.qs[byte] = static_cast<std::uint8_t>((b.qs[byte] & 0x0F) | (q << 4));
        }
    }
}

void encode_q5_K(const float* x, block_q5_K& b) {
    float amax = 1e-8f;
    for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 31.0f;
    b.d           = __float2half(d);
    b.dmin        = __float2half(0.0f);
    set_scale_min_1(b.scales);
    for (int j = 0; j < 32; ++j) b.qh[j] = 0;
    for (int j = 0; j < 256; ++j) {
        int q = std::clamp(static_cast<int>(std::lround(x[j] / d)), -16, 15);
        q |= 0x10;  // keep it positive: 0..31
        const int sub  = j / 32;
        const int byte = 32 * (sub / 2) + (j % 32);
        if ((sub % 2) == 0) {
            b.qs[byte] = static_cast<std::uint8_t>((b.qs[byte] & 0xF0) | (q & 0xF));
        } else {
            b.qs[byte] = static_cast<std::uint8_t>((b.qs[byte] & 0x0F) | ((q & 0xF) << 4));
        }
        if (q & 0x10) b.qh[j % 32] = static_cast<std::uint8_t>(b.qh[j % 32] | (1u << sub));
    }
}

void encode_q2_K(const float* x, block_q2_K& b) {
    float amax = 1e-8f;
    for (int j = 0; j < 256; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 3.0f;
    b.d           = __float2half(d);
    b.dmin        = __float2half(0.0f);
    for (int s = 0; s < 16; ++s) b.scales[s] = 0x01;  // sc = 1, m = 0
    std::memset(b.qs, 0, sizeof(b.qs));
    for (int j = 0; j < 256; ++j) {
        const int q = std::clamp(static_cast<int>(std::lround(x[j] / d)), -2, 1) & 0x3;
        const int k = (j % 128) / 32;
        const int byte = 32 * (j / 128) + (j % 32);
        b.qs[byte] = static_cast<std::uint8_t>(b.qs[byte] | (q << (2 * k)));
    }
}

void fill_random_payload(std::uint8_t* dst, std::size_t bytes, std::uint32_t seed) {
    std::mt19937 rng(seed);
    for (std::size_t i = 0; i < bytes; ++i) {
        dst[i] = static_cast<std::uint8_t>(rng() & 0xFF);
    }
}

int block_values_of(GgmlType t) {
    switch (t) {
    case GgmlType::Q4_0: return 32;
    case GgmlType::Q8_0: return 32;
    case GgmlType::IQ4_NL: return 32;
    case GgmlType::Q2_K: return 256;
    case GgmlType::Q4_K: return 256;
    case GgmlType::Q5_K: return 256;
    case GgmlType::IQ2_XXS: return 256;
    case GgmlType::IQ2_XS: return 256;
    case GgmlType::IQ2_S: return 256;
    case GgmlType::IQ3_XXS: return 256;
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16: return 1;
    }
    return 0;
}

std::size_t block_bytes_of(GgmlType t) {
    return qwr::kernels::ggml::row_bytes(t, block_values_of(t));
}

// Encodes one row of 256 (or 32) FP32 values into `dst`.
void encode_row(GgmlType t, const float* x, std::uint8_t* dst, std::uint32_t seed) {
    switch (t) {
    case GgmlType::Q8_0: encode_q8_0(x, *reinterpret_cast<block_q8_0*>(dst)); break;
    case GgmlType::Q4_0: encode_q4_0(x, *reinterpret_cast<block_q4_0*>(dst)); break;
    case GgmlType::IQ4_NL: encode_iq4_nl(x, *reinterpret_cast<block_iq4_nl*>(dst)); break;
    case GgmlType::Q4_K: encode_q4_K(x, *reinterpret_cast<block_q4_K*>(dst)); break;
    case GgmlType::Q5_K: encode_q5_K(x, *reinterpret_cast<block_q5_K*>(dst)); break;
    case GgmlType::Q2_K: encode_q2_K(x, *reinterpret_cast<block_q2_K*>(dst)); break;
    case GgmlType::IQ2_XXS:
        fill_random_payload(dst, sizeof(block_iq2_xxs), seed);
        reinterpret_cast<block_iq2_xxs*>(dst)->d = __float2half(0.01f);
        break;
    case GgmlType::IQ2_XS:
        fill_random_payload(dst, sizeof(block_iq2_xs), seed);
        reinterpret_cast<block_iq2_xs*>(dst)->d = __float2half(0.01f);
        break;
    case GgmlType::IQ2_S:
        fill_random_payload(dst, sizeof(block_iq2_s), seed);
        reinterpret_cast<block_iq2_s*>(dst)->d = __float2half(0.01f);
        break;
    case GgmlType::IQ3_XXS:
        fill_random_payload(dst, sizeof(block_iq3_xxs), seed);
        reinterpret_cast<block_iq3_xxs*>(dst)->d = __float2half(0.01f);
        break;
    case GgmlType::F32: std::memcpy(dst, x, 4 * 32); break;
    case GgmlType::F16: {
        auto* h = reinterpret_cast<__half*>(dst);
        for (int j = 0; j < 32; ++j) h[j] = __float2half(x[j]);
        break;
    }
    case GgmlType::BF16: {
        auto* h = reinterpret_cast<std::uint16_t*>(dst);
        for (int j = 0; j < 32; ++j) h[j] = f32_to_half_bits(bf16_round(x[j]));
        break;
    }
    default: break;
    }
}

void encode_row_full(GgmlType t, const float* row, std::uint8_t* dst, int k, std::uint32_t seed) {
    const int native     = block_values_of(t);
    const std::size_t bb = block_bytes_of(t);
    if (native == 1) {
        for (int off = 0; off < k; off += 32) {
            encode_row(t, row + off, dst + static_cast<std::size_t>(off) * bb, seed + off);
        }
        return;
    }
    for (int off = 0; off < k; off += native) {
        encode_row(t, row + off,
                   dst + static_cast<std::size_t>(off / native) * bb, seed + off);
    }
}

// ---------------------------------------------------------------------------------------------
// CPU reference decode of one 256/32-value block, mirroring dequantize.cuh.

void decode_block(GgmlType t, const std::uint8_t* src, double* y) {
    using namespace qwr::kernels::iq_tables;
    switch (t) {
    case GgmlType::Q8_0: {
        const auto* b = reinterpret_cast<const block_q8_0*>(src);
        const double d = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int j = 0; j < 32; ++j) y[j] = d * b->qs[j];
        break;
    }
    case GgmlType::Q4_0: {
        const auto* b = reinterpret_cast<const block_q4_0*>(src);
        const double d = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (static_cast<int>(b->qs[j] & 0xF) - 8);
            y[j + 16] = d * (static_cast<int>(b->qs[j] >> 4) - 8);
        }
        break;
    }
    case GgmlType::IQ4_NL: {
        const auto* b = reinterpret_cast<const block_iq4_nl*>(src);
        const double d = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * kvalues_iq4nl[b->qs[j] & 0xF];
            y[j + 16] = d * kvalues_iq4nl[b->qs[j] >> 4];
        }
        break;
    }
    case GgmlType::Q2_K: {
        const auto* b  = reinterpret_cast<const block_q2_K*>(src);
        const double dall = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        const double dmin = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->dmin)[0]);
        for (int j = 0; j < 256; ++j) {
            const int n    = j / 128;
            const int k    = (j % 128) / 32;
            const int l    = j % 32;
            const int s    = 8 * n + 2 * k + ((j % 32) / 16);
            const int qv   = (b->qs[32 * n + l] >> (2 * k)) & 3;
            y[j] = dall * (b->scales[s] & 0xF) * qv - dmin * (b->scales[s] >> 4);
        }
        break;
    }
    case GgmlType::Q4_K: {
        const auto* b   = reinterpret_cast<const block_q4_K*>(src);
        const double d  = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        const double dm = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->dmin)[0]);
        for (int sub = 0; sub < 8; ++sub) {
            int sc = 0, m = 0;
            const std::uint8_t* q = b->scales;
            if (sub < 4) {
                sc = q[sub] & 63;
                m  = q[sub + 4] & 63;
            } else {
                sc = (q[sub + 4] & 0xF) | ((q[sub - 4] >> 6) << 4);
                m  = (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
            }
            for (int l = 0; l < 32; ++l) {
                const std::uint8_t byte = b->qs[32 * (sub / 2) + l];
                const int qv = (sub % 2) == 0 ? (byte & 0xF) : (byte >> 4);
                y[sub * 32 + l] = d * sc * qv - dm * m;
            }
        }
        break;
    }
    case GgmlType::Q5_K: {
        const auto* b   = reinterpret_cast<const block_q5_K*>(src);
        const double d  = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        const double dm = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->dmin)[0]);
        for (int sub = 0; sub < 8; ++sub) {
            int sc = 0, m = 0;
            const std::uint8_t* q = b->scales;
            if (sub < 4) {
                sc = q[sub] & 63;
                m  = q[sub + 4] & 63;
            } else {
                sc = (q[sub + 4] & 0xF) | ((q[sub - 4] >> 6) << 4);
                m  = (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
            }
            for (int l = 0; l < 32; ++l) {
                const std::uint8_t byte = b->qs[32 * (sub / 2) + l];
                const int lo = (sub % 2) == 0 ? (byte & 0xF) : (byte >> 4);
                const int hb = (b->qh[l] >> sub) & 1;
                y[sub * 32 + l] = d * sc * (lo + 16 * hb) - dm * m;
            }
        }
        break;
    }
    case GgmlType::IQ2_XXS: {
        const auto* b = reinterpret_cast<const block_iq2_xxs*>(src);
        const double wd = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint16_t* q2 = b->qs + 4 * ib;
            const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(q2);
            const std::uint32_t aux32 = q2[2] | (static_cast<std::uint32_t>(q2[3]) << 16);
            const double d = wd * (0.5 + static_cast<double>(aux32 >> 28)) * 0.25;
            for (int il = 0; il < 4; ++il) {
                const std::uint64_t grid = iq2xxs_grid[aux8[il]];
                const int s7 = static_cast<int>((aux32 >> (7 * il)) & 127);
                const int signs = s7 | ((__builtin_popcount(s7) & 1) << 7);
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((grid >> (8 * j)) & 0xFF);
                    const double s = ((signs >> j) & 1) ? -1.0 : 1.0;
                    y[ib * 32 + il * 8 + j] = d * gv * s;
                }
            }
        }
        break;
    }
    case GgmlType::IQ2_XS: {
        const auto* b = reinterpret_cast<const block_iq2_xs*>(src);
        const double wd = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint16_t* q2 = b->qs + 4 * ib;
            for (int il = 0; il < 4; ++il) {
                const std::uint64_t grid = iq2xs_grid[q2[il] & 511];
                const double d = wd * (0.5 + static_cast<double>((b->scales[ib] >> (4 * (il / 2))) & 0xF)) * 0.25;
                const int s7 = (q2[il] >> 9) & 127;
                const int signs = s7 | ((__builtin_popcount(s7) & 1) << 7);
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((grid >> (8 * j)) & 0xFF);
                    const double s = ((signs >> j) & 1) ? -1.0 : 1.0;
                    y[ib * 32 + il * 8 + j] = d * gv * s;
                }
            }
        }
        break;
    }
    case GgmlType::IQ2_S: {
        const auto* b = reinterpret_cast<const block_iq2_s*>(src);
        const double wd = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int ib = 0; ib < 8; ++ib) {
            for (int il = 0; il < 4; ++il) {
                const int gidx = b->qs[4 * ib + il] | ((b->qh[ib] << (8 - 2 * il)) & 0x300);
                const double d = wd * (0.5 + static_cast<double>((b->scales[ib] >> (4 * (il / 2))) & 0xF)) * 0.25;
                const int signs = b->qs[32 + 4 * ib + il];
                const std::uint64_t grid = iq2s_grid[gidx];
                for (int j = 0; j < 8; ++j) {
                    const int gv = static_cast<int>((grid >> (8 * j)) & 0xFF);
                    const double s = ((signs >> j) & 1) ? -1.0 : 1.0;
                    y[ib * 32 + il * 8 + j] = d * gv * s;
                }
            }
        }
        break;
    }
    case GgmlType::IQ3_XXS: {
        const auto* b = reinterpret_cast<const block_iq3_xxs*>(src);
        const double wd = half_bits_to_f32(reinterpret_cast<const std::uint16_t*>(&b->d)[0]);
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint8_t* q3 = b->qs + 8 * ib;
            const std::uint16_t* gas =
                reinterpret_cast<const std::uint16_t*>(b->qs + 64) + 2 * ib;
            const std::uint32_t aux32 = gas[0] | (static_cast<std::uint32_t>(gas[1]) << 16);
            const double d = wd * (0.5 + static_cast<double>(aux32 >> 28)) * 0.5;
            for (int il = 0; il < 4; ++il) {
                const int s7 = static_cast<int>((aux32 >> (7 * il)) & 127);
                const int signs = s7 | ((__builtin_popcount(s7) & 1) << 7);
                const std::uint32_t g1 = iq3xxs_grid[q3[2 * il + 0]];
                const std::uint32_t g2 = iq3xxs_grid[q3[2 * il + 1]];
                for (int j = 0; j < 4; ++j) {
                    const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFF);
                    const int v2 = static_cast<int>((g2 >> (8 * j)) & 0xFF);
                    const double s1 = ((signs >> (j + 0)) & 1) ? -1.0 : 1.0;
                    const double s2 = ((signs >> (j + 4)) & 1) ? -1.0 : 1.0;
                    y[ib * 32 + il * 8 + j + 0] = d * v1 * s1;
                    y[ib * 32 + il * 8 + j + 4] = d * v2 * s2;
                }
            }
        }
        break;
    }
    case GgmlType::F32:
        for (int j = 0; j < 32; ++j) {
            float f = 0.0f;
            std::memcpy(&f, src + 4 * j, 4);
            y[j] = f;
        }
        break;
    case GgmlType::F16:
        for (int j = 0; j < 32; ++j) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + 2 * j, 2);
            y[j] = half_bits_to_f32(bits);
        }
        break;
    case GgmlType::BF16:
        for (int j = 0; j < 32; ++j) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + 2 * j, 2);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            y[j] = f;
        }
        break;
    default: break;
    }
}

double cpu_dot(GgmlType t, const std::uint8_t* row, std::size_t row_bytes, const float* x,
               int k) {
    const int native = block_values_of(t);
    const int window = native < 32 ? 32 : native;
    const std::size_t block_bytes = row_bytes / static_cast<std::size_t>(k / window);
    double sum = 0.0;
    double y[256];
    for (int v = 0; v < k; v += window) {
        decode_block(t, row + static_cast<std::size_t>(v / window) * block_bytes, y);
        for (int j = 0; j < window; ++j) {
            sum += y[j] * static_cast<double>(bf16_round(x[v + j]));
        }
    }
    return sum;
}

struct Device {
    qwr::DeviceContext ctx;
    Device() : ctx(0) { ctx.bind_to_current_thread(); }
};

template <class T>
T* dev_alloc(std::size_t count) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) { throw std::runtime_error("hipMalloc failed"); }
    return static_cast<T*>(p);
}

void check_type(const Device& dev, GgmlType type, const char* name, int k, int n) {
    std::printf("  %-8s", name);
    std::fflush(stdout);

    const int block_values = block_values_of(type);
    const std::size_t block_bytes = block_bytes_of(type);
    const std::size_t row_bytes =
        static_cast<std::size_t>(k / block_values) * block_bytes;
    const std::size_t matrix_bytes = row_bytes * static_cast<std::size_t>(n);

    std::mt19937 rng(1234 + static_cast<std::uint32_t>(type));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> w(static_cast<std::size_t>(n) * k);
    for (auto& v : w) v = dist(rng);

    std::vector<std::uint8_t> blocks(matrix_bytes);
    for (int r = 0; r < n; ++r) {
        encode_row_full(type, w.data() + static_cast<std::size_t>(r) * k,
                        blocks.data() + static_cast<std::size_t>(r) * row_bytes, k,
                        static_cast<std::uint32_t>(r * 131 + 7));
    }

    constexpr int kMaxT = 32;
    std::vector<float> x(static_cast<std::size_t>(kMaxT) * k);
    for (auto& v : x) v = dist(rng);
    std::vector<qwr::kernels::Bf16> xb(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) xb[i] = qwr::kernels::float_to_bf16(x[i]);

    std::uint8_t* d_w = dev_alloc<std::uint8_t>(matrix_bytes);
    qwr::kernels::Bf16* d_x = dev_alloc<qwr::kernels::Bf16>(xb.size());
    float* d_out = dev_alloc<float>(static_cast<std::size_t>(kMaxT) * n);
    QWR_HIP_CHECK(hipMemcpy(d_w, blocks.data(), matrix_bytes, hipMemcpyHostToDevice));
    QWR_HIP_CHECK(hipMemcpy(d_x, xb.data(), xb.size() * sizeof(qwr::kernels::Bf16),
                            hipMemcpyHostToDevice));

    QWeight weight;
    weight.data      = d_w;
    weight.type      = type;
    weight.n         = n;
    weight.k         = k;
    weight.row_bytes = static_cast<std::uint32_t>(row_bytes);

    const std::size_t ws_bytes =
        qwr::kernels::linear_workspace_bytes(weight, kMaxT);
    void* ws = nullptr;
    if (ws_bytes != 0) {
        ws = dev_alloc<std::uint8_t>(ws_bytes);
    }

    const auto run = [&](int tokens, float* out) {
        qwr::kernels::linear_q(d_x, tokens, weight,
                               qwr::kernels::linear_store_f32(out), ws, ws_bytes, dev.ctx.stream);
        QWR_HIP_CHECK(hipStreamSynchronize(dev.ctx.stream));
    };
    const auto run_rows = [&](const qwr::kernels::Bf16* xrows, int tokens, float* out) {
        qwr::kernels::linear_q(xrows, tokens, weight, qwr::kernels::linear_store_f32(out), ws,
                               ws_bytes, dev.ctx.stream);
        QWR_HIP_CHECK(hipStreamSynchronize(dev.ctx.stream));
    };

    // T = 1
    run(1, d_out);
    std::vector<float> got(n);
    QWR_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));

    double sq = 0.0, ref_sq1 = 0.0;
    for (int r = 0; r < n; ++r) {
        const double ref = cpu_dot(type, blocks.data() + static_cast<std::size_t>(r) * row_bytes,
                                   row_bytes, x.data(), k);
        const double diff = static_cast<double>(got[r]) - ref;
        sq += diff * diff;
        ref_sq1 += ref * ref;
    }
    const double rms = std::sqrt(sq / n);
    const double rel1 = rms / std::max(1.0, std::sqrt(ref_sq1 / n));
    const double lim1 = (type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16)
                            ? 1e-4
                            : 1e-2;
    if (!(rel1 <= lim1)) {
        std::printf("\nFAIL %s T=1 rms %.3e rel %.3e\n", name, rms, rel1);
        ++g_failures;
    }

    // Determinism: second call must be bitwise identical.
    std::vector<float> again(n);
    run(1, d_out);
    QWR_HIP_CHECK(hipMemcpy(again.data(), d_out, again.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
    if (std::memcmp(got.data(), again.data(), got.size() * sizeof(float)) != 0) {
        std::printf("\nFAIL %s T=1 not bitwise stable\n", name);
        ++g_failures;
    }

    // T = 8 (batched GEMV). Since T=2..8 quantizes the activation rows to Q8_1 exactly like T=1,
    // the T=1 accuracy limit applies; the batched kernel must reproduce each single-row launch
    // bit for bit (one decode of a weight chunk dotted against every row).
    std::vector<float> batch(static_cast<std::size_t>(8) * n);
    run(8, d_out);
    QWR_HIP_CHECK(hipMemcpy(batch.data(), d_out, batch.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
    double sq8 = 0.0, ref_sq8 = 0.0;
    for (int t = 0; t < 8; ++t) {
        for (int r = 0; r < n; ++r) {
            const float* xt = x.data() + static_cast<std::size_t>(t) * k;
            const double ref = cpu_dot(type, blocks.data() + static_cast<std::size_t>(r) * row_bytes,
                                       row_bytes, xt, k);
            const double diff = static_cast<double>(batch[static_cast<std::size_t>(t) * n + r]) - ref;
            sq8 += diff * diff;
            ref_sq8 += ref * ref;
        }
    }
    const double rms8 = std::sqrt(sq8 / (8.0 * n));
    const double rel8 = rms8 / std::max(1.0, std::sqrt(ref_sq8 / (8.0 * n)));
    const double lim8 = (type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16)
                            ? 1e-4
                            : 1e-2;
    if (!(rel8 <= lim8)) {
        std::printf("\nFAIL %s T=8 rms %.3e rel %.3e\n", name, rms8, rel8);
        ++g_failures;
    }

    // Batch == 8 x single row: identical Q8_1 blocks and identical per-chunk arithmetic, so the
    // two paths must agree bitwise (this is the decode-once regression guard).
    {
        std::vector<float> one(n);
        bool bitwise = true;
        for (int t = 0; t < 8 && bitwise; ++t) {
            run_rows(d_x + static_cast<std::size_t>(t) * k, 1, d_out);
            QWR_HIP_CHECK(hipMemcpy(one.data(), d_out, one.size() * sizeof(float),
                                    hipMemcpyDeviceToHost));
            if (std::memcmp(one.data(), batch.data() + static_cast<std::size_t>(t) * n,
                            one.size() * sizeof(float)) != 0) {
                bitwise = false;
            }
        }
        if (!bitwise) {
            std::printf("\nFAIL %s T=8 differs from single-row launches\n", name);
            ++g_failures;
        }
    }

    // Multi-row epilogue geometry: SwiGlu stores n/2 pairs (weight rows r and r + n/2) and GrMix
    // stores n/4 groups (weight rows 4r..4r+3). Both run through the same two GEMV kernels, so
    // this pins the `UnitRows` templating of the epilogue mapping at T=1 and T=8.
    {
        namespace kk = qwr::kernels;
        const int dims4 = n / 4;
        std::mt19937 xrng(4321);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<float> xnf(static_cast<std::size_t>(8) * 4 * dims4);
        for (auto& v : xnf) v = bf16_round(ud(xrng));
        std::vector<kk::Bf16> xnb(xnf.size());
        for (std::size_t i = 0; i < xnf.size(); ++i) xnb[i] = kk::float_to_bf16(xnf[i]);

        auto* d_xn = dev_alloc<kk::Bf16>(xnb.size());
        auto* d_y  = dev_alloc<kk::Bf16>(static_cast<std::size_t>(8) * n);
        QWR_HIP_CHECK(hipMemcpy(d_xn, xnb.data(), xnb.size() * sizeof(kk::Bf16),
                                hipMemcpyHostToDevice));

        std::vector<float> yref(static_cast<std::size_t>(8) * n);
        for (int t = 0; t < 8; ++t) {
            for (int r = 0; r < n; ++r) {
                yref[static_cast<std::size_t>(t) * n + r] = static_cast<float>(
                    cpu_dot(type, blocks.data() + static_cast<std::size_t>(r) * row_bytes,
                            row_bytes, x.data() + static_cast<std::size_t>(t) * k, k));
            }
        }
        const auto silu_ref = [](double v) {
            return v / (1.0 + std::exp(-v));
        };
        const double lim_ep =
            (type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16) ? 1e-3
                                                                                       : 2e-2;

        for (int tokens : {1, 8}) {
            const auto fetch = [&](std::size_t count) {
                std::vector<kk::Bf16> host(count);
                QWR_HIP_CHECK(hipMemcpy(host.data(), d_y, count * sizeof(kk::Bf16),
                                        hipMemcpyDeviceToHost));
                return host;
            };
            const auto rel_rms = [](double sq, double ref_sq, std::size_t count) {
                return std::sqrt(sq / static_cast<double>(count)) /
                       std::max(1.0, std::sqrt(ref_sq / static_cast<double>(count)));
            };

            // SwiGlu: h[t][r] = bf16(silu(y[t][r]) * y[t][r + n/2])
            kk::linear_q(d_x, tokens, weight, kk::linear_swiglu(d_y), ws, ws_bytes, dev.ctx.stream);
            QWR_HIP_CHECK(hipStreamSynchronize(dev.ctx.stream));
            {
                const auto got = fetch(static_cast<std::size_t>(tokens) * (n / 2));
                double sq = 0.0, ref_sq = 0.0;
                for (int t = 0; t < tokens; ++t) {
                    for (int r = 0; r < n / 2; ++r) {
                        const double gate =
                            yref[static_cast<std::size_t>(t) * n + r];
                        const double up =
                            yref[static_cast<std::size_t>(t) * n + r + n / 2];
                        const double ref  = bf16_round(static_cast<float>(silu_ref(gate) * up));
                        const double diff = static_cast<double>(kk::bf16_to_float(
                                                got[static_cast<std::size_t>(t) * (n / 2) + r])) -
                                            ref;
                        sq += diff * diff;
                        ref_sq += ref * ref;
                    }
                }
                const double rel = rel_rms(sq, ref_sq,
                                           static_cast<std::size_t>(tokens) * (n / 2));
                if (!(rel <= lim_ep)) {
                    std::printf("\nFAIL %s swiglu T=%d rel %.3e\n", name, tokens, rel);
                    ++g_failures;
                }
            }

            // GrMix: mix[t][d] = bf16(0.25 * sum_s sigmoid(y[t][4d + s]) * Xn[t][s * d4 + d])
            kk::linear_q(d_x, tokens, weight, kk::linear_gr_mix(d_y, d_xn), ws, ws_bytes,
                         dev.ctx.stream);
            QWR_HIP_CHECK(hipStreamSynchronize(dev.ctx.stream));
            {
                const auto got = fetch(static_cast<std::size_t>(tokens) * dims4);
                double sq = 0.0, ref_sq = 0.0;
                for (int t = 0; t < tokens; ++t) {
                    for (int d = 0; d < dims4; ++d) {
                        double sum = 0.0;
                        for (int s = 0; s < 4; ++s) {
                            const double v =
                                1.0 / (1.0 + std::exp(-yref[static_cast<std::size_t>(t) * n +
                                                            4 * d + s]));
                            sum += v * static_cast<double>(
                                           xnf[static_cast<std::size_t>(t) * 4 * dims4 +
                                               static_cast<std::size_t>(s) * dims4 + d]);
                        }
                        const double ref  = bf16_round(static_cast<float>(0.25 * sum));
                        const double diff = static_cast<double>(kk::bf16_to_float(
                                                got[static_cast<std::size_t>(t) * dims4 + d])) -
                                            ref;
                        sq += diff * diff;
                        ref_sq += ref * ref;
                    }
                }
                const double rel =
                    rel_rms(sq, ref_sq, static_cast<std::size_t>(tokens) * dims4);
                if (!(rel <= lim_ep)) {
                    std::printf("\nFAIL %s grmix T=%d rel %.3e\n", name, tokens, rel);
                    ++g_failures;
                }
            }
        }

        QWR_HIP_CHECK(hipFree(d_y));
        QWR_HIP_CHECK(hipFree(d_xn));
    }

    // T = 32 (WMMA prefill)
    std::vector<float> pre(static_cast<std::size_t>(32) * n);
    run(32, d_out);
    QWR_HIP_CHECK(hipMemcpy(pre.data(), d_out, pre.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
    double sqp = 0.0, ref_sqp = 0.0;
    for (int t = 0; t < 32; ++t) {
        for (int r = 0; r < n; ++r) {
            const float* xt = x.data() + static_cast<std::size_t>(t) * k;
            const double ref = cpu_dot(type, blocks.data() + static_cast<std::size_t>(r) * row_bytes,
                                       row_bytes, xt, k);
            const double diff = static_cast<double>(pre[static_cast<std::size_t>(t) * n + r]) - ref;
            sqp += diff * diff;
            ref_sqp += ref * ref;
        }
    }
    const double rmsp = std::sqrt(sqp / (32.0 * n));
    const double relp = rmsp / std::max(1.0, std::sqrt(ref_sqp / (32.0 * n)));
    const double limp = (type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16)
                            ? 1e-4
                            : 5e-3;
    if (!(relp <= limp)) {
        std::printf("\nFAIL %s T=32 rms %.3e rel %.3e\n", name, rmsp, relp);
        ++g_failures;
    }

    std::printf(" rms %.2e / %.2e (rel %.2e) / %.2e\n", rms, rms8, rel8, rmsp);
    std::fflush(stdout);

    if (ws != nullptr) QWR_HIP_CHECK(hipFree(ws));
    QWR_HIP_CHECK(hipFree(d_out));
    QWR_HIP_CHECK(hipFree(d_x));
    QWR_HIP_CHECK(hipFree(d_w));
}

}  // namespace

int main() {
    try {
        Device dev;
        std::printf("test_linear: %s\n", dev.ctx.gcn_arch_name());
        if (dev.ctx.wavefront_size() != 32) {
            std::printf("FAIL: expected wave32, got %d\n", dev.ctx.wavefront_size());
            return 1;
        }

        const int k = 256;
        const int n = 64;
        check_type(dev, GgmlType::Q4_K, "Q4_K", k, n);
        check_type(dev, GgmlType::Q5_K, "Q5_K", k, n);
        check_type(dev, GgmlType::Q2_K, "Q2_K", k, n);
        check_type(dev, GgmlType::Q8_0, "Q8_0", k, n);
        check_type(dev, GgmlType::Q4_0, "Q4_0", k, n);
        check_type(dev, GgmlType::IQ4_NL, "IQ4_NL", k, n);
        check_type(dev, GgmlType::IQ2_XXS, "IQ2_XXS", k, n);
        check_type(dev, GgmlType::IQ2_XS, "IQ2_XS", k, n);
        check_type(dev, GgmlType::IQ2_S, "IQ2_S", k, n);
        check_type(dev, GgmlType::IQ3_XXS, "IQ3_XXS", k, n);
        check_type(dev, GgmlType::BF16, "BF16", k, n);
        check_type(dev, GgmlType::F16, "F16", k, n);
        check_type(dev, GgmlType::F32, "F32", k, n);
        // Multi-super-block rows (k = 4 x 256): exercises the block cursor of both GEMV kernels
        // and the IQ sub-block indexing across blocks, which k = 256 (one super-block) cannot.
        check_type(dev, GgmlType::Q5_K, "Q5_Kx4", 1024, 32);
        check_type(dev, GgmlType::IQ2_S, "IQ2_Sx4", 1024, 32);
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::printf("test_linear: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_linear: PASS\n");
    return 0;
}
