// Paged KV append for the QSA layers: Q4_0 packing (GGML block_q4_0 layout, optional fixed
// normalized Hadamard) or a plain BF16 copy for validation. Port of
// ext/qwengine/src/kernels/qsa/kv_append.cu to HIP/gfx1101.
//
// One wave owns one (token, KV head) row of both planes. Lane l holds dims l + 32 r, which is
// exactly the nibble assignment of the GGML Q4_0 block: block b covers dims [32 b, 32 b + 32) and
// the nibble for dim 32 b + j comes from lane j (low) and lane j + 16 (high), so the 16 packed
// bytes of a block are written by 16 lanes with one shuffle.
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

constexpr int kWarps        = 8;
constexpr int kElemsPerLane = kQsaHeadDim / kWarpSize;  // 8

// Destination row of one (token, KV head) row of one plane. `tree` redirects slot 3 of the T = 4
// tree to the staged row of the layer, so it never overwrites the row its sibling slot 1 wrote at
// the same position.
__device__ __forceinline__ unsigned char* row_destination(const QsaKvCache& cache,
                                                          std::int32_t kv_head, std::int32_t position,
                                                          bool value_plane, bool tree,
                                                          std::int32_t staged_idx = 0) {
    if (tree) {
        unsigned char* base =
            static_cast<unsigned char*>(value_plane ? cache.v_tree : cache.k_tree);
        return base +
               static_cast<std::ptrdiff_t>(staged_idx * kQsaKvHeads + kv_head) * cache.row_bytes;
    }
    return const_cast<unsigned char*>(kv_row(cache, kv_head, position, value_plane));
}

// Quantizes one 256-wide row held as dims (lane + 32 r) into the 144-byte (8 block) Q4_0 row.
template <bool Hadamard>
__device__ __forceinline__ void quantize_q4_0_row(const float (&source)[kElemsPerLane], int lane,
                                                  unsigned char* row) {
    float values[kElemsPerLane];
#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = source[r];
    if constexpr (Hadamard) normalized_hadamard_d256_inplace(values, lane);

#pragma unroll
    for (int block = 0; block < kQ4_0HeadBlocks; ++block) {
        // GGML uses the signed value with the largest magnitude: d = max / -8. The butterfly is a
        // total order on (|x|, x) so every lane agrees on d (and on the codes) even when the block
        // contains an exact +x / -x pair, which a plain magnitude compare would resolve per lane.
        float amax = fabsf(values[block]);
        float vmax = values[block];
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            const float peer_amax = __shfl_xor_sync(kFullWarpMask, amax, offset);
            const float peer_vmax = __shfl_xor_sync(kFullWarpMask, vmax, offset);
            if (peer_amax > amax || (peer_amax == amax && peer_vmax > vmax)) {
                amax = peer_amax;
                vmax = peer_vmax;
            }
        }
        const float d  = vmax / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == block) {
            __half scale = __float2half_rn(d);
            unsigned short bits;
            __builtin_memcpy(&bits, &scale, sizeof(bits));
            __builtin_memcpy(row + block * kQ4_0BlockBytes, &bits, sizeof(bits));
        }
        int code = static_cast<int>(__fmaf_rn(values[block], id, 8.5f));
        code     = min(code, 15);
        const int high = __shfl_sync(kFullWarpMask, code, lane ^ 16);
        if (lane < 16) {
            row[block * kQ4_0BlockBytes + 2 + lane] = static_cast<unsigned char>(code | (high << 4));
        }
    }
}

template <bool Hadamard>
__device__ __forceinline__ void append_q4_0(const hip_bfloat16* __restrict__ k,
                                            const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
                                            const std::int32_t* __restrict__ positions,
                                            const QsaKvCache& cache, std::int32_t tokens,
                                            unsigned char* scratch, int warp, int lane, bool tree) {
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * kQsaKvHeads) return;
    const int kv_head     = unit % kQsaKvHeads;
    const int token       = unit / kQsaKvHeads;
    const int branch_base = (tokens == 6) ? 4 : 3;
    const bool staged     = tree && token >= branch_base;
    const int staged_idx  = staged ? (token - branch_base) : 0;
    const int position    = positions[token];

    const hip_bfloat16* k_row =
        k + (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * kQsaHeadDim;
    const hip_bfloat16* v_row = v + static_cast<std::int64_t>(token) * v_ld + kv_head * kQsaHeadDim;

    float values[kElemsPerLane];
#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = bf16_to_float(k_row[lane + kWarpSize * r]);
    unsigned char* row = scratch + warp * kQ4_0HeadBytes;
    quantize_q4_0_row<Hadamard>(values, lane, row);
    __syncwarp();
    unsigned char* dst = row_destination(cache, kv_head, position, false, staged, staged_idx);
    if (lane < kQ4_0HeadBytes / 16) {
        int4 packed;
        __builtin_memcpy(&packed, row + lane * 16, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
    }
    __syncwarp();

#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) values[r] = bf16_to_float(v_row[lane + kWarpSize * r]);
    quantize_q4_0_row<Hadamard>(values, lane, row);
    __syncwarp();
    dst = row_destination(cache, kv_head, position, true, staged, staged_idx);
    if (lane < kQ4_0HeadBytes / 16) {
        int4 packed;
        __builtin_memcpy(&packed, row + lane * 16, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
    }
}

__device__ __forceinline__ void append_bf16(const hip_bfloat16* __restrict__ k,
                                            const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
                                            const std::int32_t* __restrict__ positions,
                                            const QsaKvCache& cache, std::int32_t tokens, int warp,
                                            int lane, bool tree) {
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * kQsaKvHeads) return;
    const int kv_head     = unit % kQsaKvHeads;
    const int token       = unit / kQsaKvHeads;
    const int branch_base = (tokens == 6) ? 4 : 3;
    const bool staged     = tree && token >= branch_base;
    const int staged_idx  = staged ? (token - branch_base) : 0;
    const int position    = positions[token];
    const hip_bfloat16* k_row =
        k + (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) * kQsaHeadDim;
    const hip_bfloat16* v_row = v + static_cast<std::int64_t>(token) * v_ld + kv_head * kQsaHeadDim;
    int4 packed;
    __builtin_memcpy(&packed, k_row + lane * 8, sizeof(packed));
    __builtin_memcpy(row_destination(cache, kv_head, position, false, staged, staged_idx) + lane * 16,
                     &packed, sizeof(packed));
    __builtin_memcpy(&packed, v_row + lane * 8, sizeof(packed));
    __builtin_memcpy(row_destination(cache, kv_head, position, true, staged, staged_idx) + lane * 16,
                     &packed, sizeof(packed));
}

template <bool Hadamard>
__device__ __forceinline__ void append_value_row(const hip_bfloat16 (&values)[8],
                                                 unsigned char* __restrict__ dst,
                                                 unsigned char* scratch, int lane,
                                                 bool quantized) {
    if (!quantized) {  // BF16 plane: plain copy of the (normed) row
        int4 packed;
        __builtin_memcpy(&packed, values + lane * 8, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
        return;
    }
    float wide[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) wide[r] = bf16_to_float(values[r]);
    quantize_q4_0_row<Hadamard>(wide, lane, scratch);
    __syncwarp();
    if (lane < kQ4_0HeadBytes / 16) {
        int4 packed;
        __builtin_memcpy(&packed, scratch + lane * 16, sizeof(packed));
        __builtin_memcpy(dst + lane * 16, &packed, sizeof(packed));
    }
}

// Fused Q/K RMSNorm + RoPE + paged KV append straight from the three projection outputs: one
// workgroup per token, one wave per head row (16 query rows, then 2 K rows, 2 V rows). The packed
// qkv buffer never exists, so the layer reads 8192 + 512 + 512 bf16 per token once and writes only
// the normed query, the paged K/V planes and (optionally) the normed key.
constexpr int kFusedRows = kQsaHeads + 2 * kQsaKvHeads;  // 20

template <bool Hadamard, bool RowCta>
__global__ __launch_bounds__(RowCta ? 32 : kWarps * 32) void qsa_norm_rope_append_split_kernel(
    const hip_bfloat16* __restrict__ q, std::int32_t q_ld, const hip_bfloat16* __restrict__ k,
    std::int32_t k_ld, const hip_bfloat16* __restrict__ v, std::int32_t v_ld,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    const std::int32_t* __restrict__ positions, QsaKvCache cache, hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_out, std::int32_t tokens, bool quantized, bool tree) {
    __shared__ __align__(16) unsigned char scratch[kWarps * kQ4_0HeadBytes];
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    // RoPE always uses the slot's real position; only the destination row of slot 3 is redirected
    // to the staged tree row (it shares slot 1's position and must not overwrite it).
    const std::int32_t position = positions[token];
    const int branch_base       = (tokens == 6) ? 4 : 3;
    const bool staged           = tree && token >= branch_base;
    const int staged_idx        = staged ? (token - branch_base) : 0;
    unsigned char* const row_scratch = scratch + (RowCta ? 0 : warp) * kQ4_0HeadBytes;
    const int row_begin = RowCta ? static_cast<int>(blockIdx.y) : warp;
    const int row_step  = RowCta ? kFusedRows : kWarps;

    for (int row = row_begin; row < kFusedRows; row += row_step) {
        hip_bfloat16 out[8];
        if (row < kQsaHeads) {  // query: norm + RoPE, gate column is copied later by attention
            const hip_bfloat16* src = q + static_cast<std::int64_t>(token) * q_ld +
                                      row * 2 * kQsaHeadDim;
            norm_rope_row_bf16(src, q_weight, position, out, lane);
            hip_bfloat16* dst =
                q_out + (static_cast<std::int64_t>(token) * kQsaHeads + row) * kQsaHeadDim;
#pragma unroll
            for (int r = 0; r < 8; ++r) dst[lane + kWarpSize * r] = out[r];
        } else if (row < kQsaHeads + kQsaKvHeads) {  // key: norm + RoPE, then the K plane
            const int kv_head       = row - kQsaHeads;
            const hip_bfloat16* src = k + static_cast<std::int64_t>(token) * k_ld +
                                      kv_head * kQsaHeadDim;
            norm_rope_row_bf16(src, k_weight, position, out, lane);
            if (k_out != nullptr) {
                hip_bfloat16* dst = k_out +
                                    (static_cast<std::int64_t>(token) * kQsaKvHeads + kv_head) *
                                        kQsaHeadDim;
#pragma unroll
                for (int r = 0; r < 8; ++r) dst[lane + kWarpSize * r] = out[r];
            }
            append_value_row<Hadamard>(
                out, row_destination(cache, kv_head, position, false, staged, staged_idx),
                row_scratch, lane, quantized);
        } else {  // value: no norm, straight into the V plane
            const int kv_head       = row - kQsaHeads - kQsaKvHeads;
            const hip_bfloat16* src = v + static_cast<std::int64_t>(token) * v_ld +
                                      kv_head * kQsaHeadDim;
#pragma unroll
            for (int r = 0; r < 8; ++r) out[r] = src[lane + kWarpSize * r];
            append_value_row<Hadamard>(
                out, row_destination(cache, kv_head, position, true, staged, staged_idx),
                row_scratch, lane, quantized);
        }
        __syncwarp();
    }
}

template <bool Hadamard>
__global__ __launch_bounds__(kWarps * 32) void qsa_kv_append_q4_0_kernel(
    const hip_bfloat16* __restrict__ k, const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
    const std::int32_t* __restrict__ positions, QsaKvCache cache, std::int32_t tokens, bool tree) {
    __shared__ __align__(16) unsigned char scratch[kWarps * kQ4_0HeadBytes];
    append_q4_0<Hadamard>(k, v, v_ld, positions, cache, tokens, scratch,
                          static_cast<int>(threadIdx.x) >> 5, static_cast<int>(threadIdx.x) & 31,
                          tree);
}

__global__ __launch_bounds__(kWarps * 32) void qsa_kv_append_bf16_kernel(
    const hip_bfloat16* __restrict__ k, const hip_bfloat16* __restrict__ v, std::int64_t v_ld,
    const std::int32_t* __restrict__ positions, QsaKvCache cache, std::int32_t tokens, bool tree) {
    append_bf16(k, v, v_ld, positions, cache, tokens, static_cast<int>(threadIdx.x) >> 5,
                static_cast<int>(threadIdx.x) & 31, tree);
}

// Promotion of the staged tree row: position pos0 + 1 (slot d0_a's place) receives slot d0_b's
// K and V rows of both KV heads. One thread per 16-byte part of the 2 rows of 2 heads.
__global__ void qsa_tree4_commit_kernel(QsaKvCache cache, const std::int32_t* __restrict__ pos0,
                                        const std::int32_t* __restrict__ branch_mode,
                                        hip_bfloat16* ring, hip_bfloat16* keys) {
    const int bm = *branch_mode;
    if (bm != 1 && bm != 2) return;
    const int staged_idx        = bm - 1;
    const int parts             = cache.row_bytes / 16;
    const std::int32_t position = pos0[0] + 1;
    const int unit = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
    if (ring && keys && bm == 1 && unit < kIdxDim/8) {
        int4 raw;
        __builtin_memcpy(&raw, ring + ((position+5)%kIdxRing)*kIdxDim + unit*8, 16);
        __builtin_memcpy(ring + (position%kIdxRing)*kIdxDim + unit*8, &raw, 16);
        if ((position+1)%kIdxBlock == 0) {
            __builtin_memcpy(&raw, ring + ((position+6)%kIdxRing)*kIdxDim + unit*8, 16);
            __builtin_memcpy(keys + (position/kIdxBlock)*kIdxDim + unit*8, &raw, 16);
        }
    }
    if (unit >= kQsaKvHeads * parts) return;
    const int kv_head = unit / parts;
    const int part    = unit - kv_head * parts;
    for (int plane = 0; plane < 2; ++plane) {
        const unsigned char* src =
            row_destination(cache, kv_head, cache.tree_position(), plane != 0, true, staged_idx) +
            part * 16;
        unsigned char* dst =
            const_cast<unsigned char*>(kv_row(cache, kv_head, position, plane != 0)) + part * 16;
        int4 packed;
        __builtin_memcpy(&packed, src, sizeof(packed));
        __builtin_memcpy(dst, &packed, sizeof(packed));
    }
}

}  // namespace

// Shared guard of the opt-in T = 4 / T = 6 tree staging: exact width, and staged rows bound to the
// cache (ModelState always binds them; the check keeps a miswired runner from writing out of bounds).
static bool require_tree4(const QsaKvCache& cache, std::int32_t tokens, bool tree4, const char* op) {
    if (!tree4) return false;
    if (tokens != 4 && tokens != 6) {
        throw std::invalid_argument(std::string(op) + ": tree4/tree6 needs tokens == 4 or 6");
    }
    if (cache.k_tree == nullptr || cache.v_tree == nullptr) {
        throw std::invalid_argument(std::string(op) + ": tree4 staging row is not bound");
    }
    return true;
}

void qsa_kv_append(const QsaKvCache& cache, const hip_bfloat16* k, const hip_bfloat16* v,
                   std::int64_t v_ld, const std::int32_t* positions, std::int32_t tokens,
                   hipStream_t stream, bool tree4) {
    if (tokens <= 0) return;
    const bool tree = require_tree4(cache, tokens, tree4, "qsa_kv_append");
    const int units = tokens * kQsaKvHeads;
    const int grid  = (units + kWarps - 1) / kWarps;
    switch (cache.format) {
    case KvFormat::Q4_0:
        if (cache.hadamard) {
            qsa_kv_append_q4_0_kernel<true><<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
                k, v, v_ld, positions, cache, tokens, tree);
        } else {
            qsa_kv_append_q4_0_kernel<false><<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
                k, v, v_ld, positions, cache, tokens, tree);
        }
        break;
    case KvFormat::BF16:
        qsa_kv_append_bf16_kernel<<<dim3(grid), dim3(kWarps * 32), 0, stream>>>(
            k, v, v_ld, positions, cache, tokens, tree);
        break;
    default:
        throw std::invalid_argument("qsa_kv_append: the ROCm QSA path supports Q4_0 and BF16 only");
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const hip_bfloat16* qkv,
                                const float* q_norm, const float* k_norm,
                                const std::int32_t* positions, std::int32_t tokens,
                                hip_bfloat16* q_out, hip_bfloat16* k_scratch, hipStream_t stream,
                                bool tree4) {
    if (tokens <= 0) return;
    // Two launches: the norm/RoPE kernel already reads qkv in place and the append consumes its
    // output, so a fused variant would only save one dispatch for the Q4_0 path (the source port
    // fused it for K8V8, where K never materialized).
    const bool tree = require_tree4(cache, tokens, tree4, "qsa_qk_norm_rope_kv_append");
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream);
    qsa_kv_append(cache, k_scratch, qkv + kQsaValueCol, kQsaQkvLd, positions, tokens, stream, tree);
}

void qsa_qk_norm_rope_kv_append_split(const QsaKvCache& cache, const hip_bfloat16* q,
                                      std::int32_t q_ld, const hip_bfloat16* k, std::int32_t k_ld,
                                      const hip_bfloat16* v, std::int32_t v_ld,
                                      const float* q_norm, const float* k_norm,
                                      const std::int32_t* positions, std::int32_t tokens,
                                      hip_bfloat16* q_out, hip_bfloat16* k_out,
                                      hipStream_t stream, bool tree4) {
    if (tokens <= 0) return;
    const bool quantized = cache.format == KvFormat::Q4_0;
    if (!quantized && cache.format != KvFormat::BF16) {
        throw std::invalid_argument(
            "qsa_qk_norm_rope_kv_append_split: the ROCm QSA path supports Q4_0 and BF16 only");
    }
    const bool tree = require_tree4(cache, tokens, tree4, "qsa_qk_norm_rope_kv_append_split");
    const bool row_cta = qsa_detail::w18_mixer_enabled() && tokens <= 8;
    const dim3 grid = row_cta
                          ? dim3(static_cast<unsigned>(tokens), static_cast<unsigned>(kFusedRows))
                          : dim3(static_cast<unsigned>(tokens));
    const dim3 block = row_cta ? dim3(32) : dim3(kWarps * 32);
    if (cache.hadamard && quantized) {
        if (row_cta) {
            qsa_norm_rope_append_split_kernel<true, true><<<grid, block, 0, stream>>>(
                q, q_ld, k, k_ld, v, v_ld, q_norm, k_norm, positions, cache, q_out, k_out, tokens,
                quantized, tree);
        } else {
            qsa_norm_rope_append_split_kernel<true, false><<<grid, block, 0, stream>>>(
                q, q_ld, k, k_ld, v, v_ld, q_norm, k_norm, positions, cache, q_out, k_out, tokens,
                quantized, tree);
        }
    } else {
        if (row_cta) {
            qsa_norm_rope_append_split_kernel<false, true><<<grid, block, 0, stream>>>(
                q, q_ld, k, k_ld, v, v_ld, q_norm, k_norm, positions, cache, q_out, k_out, tokens,
                quantized, tree);
        } else {
            qsa_norm_rope_append_split_kernel<false, false><<<grid, block, 0, stream>>>(
                q, q_ld, k, k_ld, v, v_ld, q_norm, k_norm, positions, cache, q_out, k_out, tokens,
                quantized, tree);
        }
    }
}

void qsa_commit_tree4(QsaKvCache& kv, const std::int32_t* pos0_dev,
                      const std::int32_t* branch_mode_dev, hipStream_t stream,
                      hip_bfloat16* ring, hip_bfloat16* block_keys) {
    if (kv.k_tree == nullptr || kv.v_tree == nullptr || kv.row_bytes < 16 || pos0_dev == nullptr ||
        branch_mode_dev == nullptr) {
        return;  // not a tree run: nothing staged, nothing to promote
    }
    constexpr int kThreads = 64;
    const int parts        = kv.row_bytes / 16;
    const int units        = 2 * kQsaKvHeads * parts;  // 2 planes x 2 KV heads x parts
    const int grid         = (units + kThreads - 1) / kThreads;
    qsa_tree4_commit_kernel<<<dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0, stream>>>(
        kv, pos0_dev, branch_mode_dev, ring, block_keys);
}

}  // namespace qwr::kernels
