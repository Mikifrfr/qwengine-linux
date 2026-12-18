#pragma once

// Device helpers shared by the QSA kernel area: BF16 conversion, Wave32 collectives, the HF float32
// RoPE table, the optional normalized Hadamard rotation and the Q4_0 hot/cold page addressing.
//
// Everything lives in qwr::kernels::qsa_detail so this header can never collide with the shared
// qwr::kernels helpers owned by other kernel areas.
#include "kernels/qsa/qsa.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwr::kernels::qsa_detail {

// gfx11 is Wave32; the HIP shuffles require a 64-bit mask even on a 32-wide wave.
inline constexpr int kWarpSize                    = 32;
inline constexpr unsigned long long kFullWarpMask = 0xffffffffffffffffull;

// QWR_W18_MIXER=1 (default OFF): host-side switch for the w18 mixed QSA schedule. Read per launch
// so one process can A/B it; the gated kernels keep the same per-row FP operations.
inline bool w18_mixer_enabled() {
    const char* value = std::getenv("QWR_W18_MIXER");
    return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

// ---------------------------------------------------------------------------------------------
// BF16 conversion. ROCm's <hip/hip_bfloat16.h> is a storage type only (it has no vector or
// conversion intrinsics), so round-to-nearest-even is spelled out here. Values in this model are
// finite, so the Inf/NaN fixup of the header implementation is not needed.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_float(hip_bfloat16 value) {
    return __uint_as_float(static_cast<unsigned>(value.data) << 16);
}

__device__ __forceinline__ hip_bfloat16 float_to_bf16(float value) {
    const unsigned bits    = __float_as_uint(value);
    const unsigned rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    hip_bfloat16 out;
    out.data = static_cast<unsigned short>(rounded >> 16);
    return out;
}

__device__ __forceinline__ float half_bits_to_float(unsigned short bits) {
    __half h;
    __builtin_memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// ---------------------------------------------------------------------------------------------
// Wave32 collectives.
// ---------------------------------------------------------------------------------------------
template <class T>
__device__ __forceinline__ T warp_sum(T value, unsigned long long mask = kFullWarpMask) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(mask, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value, unsigned long long mask = kFullWarpMask) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(mask, value, offset));
    }
    return value;
}

// ---------------------------------------------------------------------------------------------
// RoPE: rotary dim 64, theta 1e7, pairs (i, i + 32), HF's exact float32 inverse frequencies.
// ---------------------------------------------------------------------------------------------
inline constexpr int kRopePairs = kQsaRotaryDim / 2;  // 32

static __device__ __constant__ unsigned kRopeInvFreqBits[32] = {
    0x3f800000u, 0x3f1ab32bu, 0x3ebaf81bu, 0x3e61f835u, 0x3e088d77u, 0x3da50956u, 0x3d47763fu,
    0x3cf11177u, 0x3c91ad39u, 0x3c301052u, 0x3bd4ca15u, 0x3b80967du, 0x3b1b690du, 0x3abbd3edu,
    0x3a6301e2u, 0x3a092e02u, 0x39a5cb60u, 0x394860c1u, 0x38f22ce2u, 0x3892587eu, 0x3830df52u,
    0x37d5c441u, 0x37812dabu, 0x371c1fc4u, 0x36bcb0c1u, 0x36640cc6u, 0x3609cf4au, 0x35a68e4cu,
    0x35494c57u, 0x34f3499du, 0x3493048eu, 0x3431af44u,
};

// float(position) * inv_freq rounded once to float, then the libm sin/cos.
__device__ __forceinline__ void rope_sincos(std::int32_t position, int frequency, float* sine,
                                            float* cosine) {
    const float angle =
        __fmul_rn(static_cast<float>(position), __uint_as_float(kRopeInvFreqBits[frequency]));
    sincosf(angle, sine, cosine);
}

// The rotation is pinned to one contraction so every kernel that rotates a pair agrees bit for bit:
// products with the first-half value are fused, products with the second-half value rounded.
__device__ __forceinline__ float2 rope_rotate_pair(float first, float second, float cosine,
                                                   float sine) {
    return make_float2(__fmaf_rn(first, cosine, -__fmul_rn(second, sine)),
                       __fmaf_rn(first, sine, __fmul_rn(second, cosine)));
}

// RMSNorm (eps 1e-6, FP32 effective multiplier) of one 256-wide row held as dims (lane + 32 r),
// rounded to BF16, then NeoX RoPE of dims [0, 64): the pairs (i, i + 32) are (r = 0, r = 1) of the
// same lane, so the rotation needs no shuffle.
__device__ __forceinline__ void norm_rope_row_bf16_rot(const hip_bfloat16* __restrict__ src,
                                                       const float* __restrict__ weight,
                                                       hip_bfloat16 (&out)[8], int lane,
                                                       float sine, float cosine) {
    float values[8];
    float mult[8];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int dim = lane + kWarpSize * r;
        values[r]     = bf16_to_float(src[dim]);
        mult[r]       = weight[dim];
        sum           = __fmaf_rn(values[r], values[r], sum);
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(kQsaHeadDim) + kQsaNormEps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        values[r] = bf16_to_float(float_to_bf16(__fmul_rn(__fmul_rn(values[r], inv), mult[r])));
    }
    const float2 rotated = rope_rotate_pair(values[0], values[1], cosine, sine);
#pragma unroll
    for (int r = 0; r < 8; ++r) out[r] = float_to_bf16(values[r]);
    out[0] = float_to_bf16(rotated.x);
    out[1] = float_to_bf16(rotated.y);
}

__device__ __forceinline__ void norm_rope_row_bf16(const hip_bfloat16* __restrict__ src,
                                                   const float* __restrict__ weight,
                                                   std::int32_t position,
                                                   hip_bfloat16 (&out)[8], int lane) {
    float sine, cosine;
    rope_sincos(position, lane, &sine, &cosine);
    norm_rope_row_bf16_rot(src, weight, out, lane, sine, cosine);
}

// ---------------------------------------------------------------------------------------------
// Optional fixed normalized Sylvester H256 (the K8V4/K8V8 rotation). Lane l carries dimensions
// l + 32*r in values[r]; the transform is its own inverse (H H / 256 == I).
// ---------------------------------------------------------------------------------------------
template <int Columns>
__device__ __forceinline__ void hadamard_d32_columns_inplace(float (&values)[Columns], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            const float value = values[column];
            const float peer  = __shfl_xor_sync(kFullWarpMask, value, stride);
            values[column] = (lane & stride) == 0 ? __fadd_rn(value, peer) : __fsub_rn(peer, value);
        }
    }
}

__device__ __forceinline__ void normalized_hadamard_d256_inplace(float (&values)[8], int lane) {
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

// ---------------------------------------------------------------------------------------------
// Paged KV addressing: identity page table plus the hot/cold tier split.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ const unsigned char* kv_plane_page(const QsaKvCache& cache,
                                                              std::int32_t page, bool value_plane) {
    const std::ptrdiff_t stride = cache.page_bytes;
    if (page < cache.cold_pages) {
        const unsigned char* base =
            static_cast<const unsigned char*>(value_plane ? cache.v_cold : cache.k_cold);
        return base + static_cast<std::ptrdiff_t>(page) * stride;
    }
    const unsigned char* base =
        static_cast<const unsigned char*>(value_plane ? cache.v_hot : cache.k_hot);
    return base + static_cast<std::ptrdiff_t>(page - cache.cold_pages) * stride;
}

// One (token, kv head) row of one plane: page layout [page][kv_head][64 tokens][row_bytes].
__device__ __forceinline__ const unsigned char* kv_row(const QsaKvCache& cache, std::int32_t kv_head,
                                                       std::int32_t position, bool value_plane) {
    const std::int32_t page = position >> kQsaKvPageShift;
    const std::int32_t off  = position & kQsaKvPageMask;
    const unsigned char* page_base = kv_plane_page(cache, page, value_plane);
    return page_base + static_cast<std::ptrdiff_t>(kv_head * kQsaKvPageTokens + off) * cache.row_bytes;
}

__device__ __forceinline__ int32_t kv_page_of(std::int32_t position) {
    return position >> kQsaKvPageShift;
}

// Q4_0 block access from a staged row.
__device__ __forceinline__ float q4_0_scale(const unsigned char* row, int block) {
    unsigned short bits;
    __builtin_memcpy(&bits, row + block * kQ4_0BlockBytes, sizeof(bits));
    return half_bits_to_float(bits);
}

// Dequantizes one Q4_0 block (32 values) of `row` into `out`.
__device__ __forceinline__ void q4_0_dequant_block(const unsigned char* row, int block,
                                                   float* out) {
    const float d = q4_0_scale(row, block);
    const unsigned char* qs = row + block * kQ4_0BlockBytes + 2;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int packed = static_cast<int>(qs[j]);
        out[j]           = static_cast<float>((packed & 0x0f) - 8) * d;
        out[j + 16]      = static_cast<float>(((packed >> 4) & 0x0f) - 8) * d;
    }
}

// RMSNorm (eps 1e-6, FP32 multiplier) of one 128-wide row held as dims (lane + 32 s), BF16 rounding,
// then NeoX RoPE of dims [0, 64) (pairs (i, i + 32) == (s = 0, s = 1) of the same lane), BF16
// rounding. The rotation is therefore lane-local: no shuffle is needed to find a partner.
__device__ __forceinline__ void idx_norm_rope_row(float (&x)[4], const float* weight,
                                                  std::int32_t position, int lane,
                                                  hip_bfloat16 (&out)[4]) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) sum = __fmaf_rn(x[s], x[s], sum);
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(kIdxDim) + kQsaNormEps);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        out[s] = float_to_bf16(x[s] * inv * weight[lane + 32 * s]);
        x[s]   = bf16_to_float(out[s]);
    }
    float sine, cosine;
    rope_sincos(position, lane, &sine, &cosine);
    const float2 rotated = rope_rotate_pair(x[0], x[1], cosine, sine);
    out[0]               = float_to_bf16(rotated.x);
    out[1]               = float_to_bf16(rotated.y);
}

// Row `row` of the prepare work list: rows [0, 4T) are query rows (token-major, head-minor), rows
// [4T, 4T + blocks) are the batch's completed blocks starting at block p0 / 4.
template<bool Staged = false>
__device__ __forceinline__ void prepare_row(int row, const hip_bfloat16* __restrict__ idx,
                                            std::int32_t p0, std::int32_t tokens,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            const hip_bfloat16* __restrict__ ring,
                                            hip_bfloat16* __restrict__ block_keys,
                                            hip_bfloat16* __restrict__ q_idx, int lane) {
    const int query_rows = tokens * kIdxHeads;
    if (row < query_rows) {
        const int token = row / kIdxHeads;
        const int head  = row - token * kIdxHeads;
        const hip_bfloat16* src =
            idx + static_cast<std::int64_t>(token) * kIdxLd + head * kIdxDim;
        float x[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) x[s] = bf16_to_float(src[lane + 32 * s]);
        hip_bfloat16 out[4];
        idx_norm_rope_row(x, q_norm, p0 + token, lane, out);
        hip_bfloat16* dst = q_idx + static_cast<std::int64_t>(row) * kIdxDim;
#pragma unroll
        for (int s = 0; s < 4; ++s) dst[lane + 32 * s] = out[s];
        return;
    }
    const int block     = p0 / kIdxBlock + (row - query_rows);
    const int block_end = (p0 + tokens) / kIdxBlock;
    if (block >= block_end) return;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kIdxBlock; ++j) {
        const int position = block * kIdxBlock + j;
        const hip_bfloat16* raw =
            position >= p0
                ? idx + static_cast<std::int64_t>(position - p0) * kIdxLd + kIdxHeads * kIdxDim
                : ring + (position % kIdxRing) * kIdxDim;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            sum[s] = __fadd_rn(sum[s], bf16_to_float(raw[lane + 32 * s]));
        }
    }
    // mean in FP32, rounded to BF16 (HF: key_groups.float().mean(1).to(bf16)).
    float x[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) x[s] = bf16_to_float(float_to_bf16(sum[s] * 0.25f));
    hip_bfloat16 out[4];
    idx_norm_rope_row(x, k_norm, block * kIdxBlock, lane, out);
    hip_bfloat16* dst = block_keys + (Staged ? 0 : static_cast<std::int64_t>(block) * kIdxDim);
#pragma unroll
    for (int s = 0; s < 4; ++s) dst[lane + 32 * s] = out[s];
}

// Ring update: slot p % 16 <- raw key of p for the batch's last min(T, 16) positions.
// 16 threads copy one 256-byte row.
__device__ __forceinline__ void ring_update(const hip_bfloat16* __restrict__ idx, std::int32_t p0,
                                            std::int32_t tokens, hip_bfloat16* __restrict__ ring,
                                            int thread, int threads) {
    const int first = max(0, tokens - kIdxRing);
    const int units = (tokens - first) * 16;
    for (int u = thread; u < units; u += threads) {
        const int token = first + u / 16;
        const int chunk = u % 16;
        int4 value;
        __builtin_memcpy(&value,
                         idx + static_cast<std::int64_t>(token) * kIdxLd + kIdxHeads * kIdxDim +
                             chunk * 8,
                         sizeof(value));
        __builtin_memcpy(ring + ((p0 + token) % kIdxRing) * kIdxDim + chunk * 8, &value,
                         sizeof(value));
    }
}

}  // namespace qwr::kernels::qsa_detail
