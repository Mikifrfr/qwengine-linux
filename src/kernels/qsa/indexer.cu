// QSA indexer: query/block-key preparation with a raw-key ring, block scoring (FP32 SIMT dots) and
// exact top-512 block selection (radix select, ties -> lower block id, ascending output).
//
// Port of ext/qwengine/src/kernels/qsa/indexer.cu to HIP/gfx1101: the bf16 MMA tiles of the score
// kernel are replaced by FP32 per-block dots (identical arithmetic, no m16n8k16 fragment layout),
// and the shared-memory histogram update uses one atomic per active lane instead of __match_any_sync
// (RDNA3 has no match-any primitive).
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

// ---------------------------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------------------------
constexpr int kPrepareWarps       = 8;
constexpr int kSingleCtaMaxTokens = 16;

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

// SingleCta: one workgroup processes every row, then (after a barrier that orders the ring reads
// before the writes) updates the ring. Otherwise every workgroup processes kPrepareWarps rows and
// the ring is updated by indexer_ring_update_kernel afterwards.
template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_kernel(
    const hip_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    hip_bfloat16* __restrict__ ring, hip_bfloat16* __restrict__ block_keys,
    hip_bfloat16* __restrict__ q_idx) {
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p0 = positions[0];
    const int rows = tokens * kIdxHeads + (p0 + tokens) / kIdxBlock - p0 / kIdxBlock;
    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, idx, p0, tokens, q_norm, k_norm, ring, block_keys, q_idx, lane);
        }
        __syncthreads();
        ring_update(idx, p0, tokens, ring, static_cast<int>(threadIdx.x), kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, idx, p0, tokens, q_norm, k_norm, ring, block_keys, q_idx, lane);
        }
    }
}

// The ring is read at most three positions back. Slots +6 and +7 are
// scratch until commit. Row 3 follows the anchor, independently of A.
template <int kThreads>
__global__ __launch_bounds__(kThreads) void indexer_prepare_tree_kernel(
    const hip_bfloat16* idx, const int* positions, const float* q_norm, const float* k_norm,
    hip_bfloat16* ring, hip_bfloat16* keys, hip_bfloat16* q_idx) {
    const int p = positions[0], tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    ring_update(idx, p, 3, ring, tid, kThreads);
    if (tid < kIdxDim) ring[((p+6)%kIdxRing)*kIdxDim+tid] =
        idx[3*kIdxLd + kIdxHeads*kIdxDim + tid];
    __syncthreads();
    if constexpr (kThreads >= 1024) {
        // QWR_W18_MIXER=1: one wave per prepare row (13 chain rows + 5 staged rows all at once).
        if (warp <= 3*kIdxHeads)
            prepare_row(warp, idx, p, 3, q_norm, k_norm, ring, keys, q_idx, lane);
        else if (warp >= 13 && warp <= 13 + kIdxHeads)
            prepare_row<true>(warp - 13, idx + 3*kIdxLd, p+1, 1, q_norm, k_norm, ring,
                              ring + ((p+7)%kIdxRing)*kIdxDim, q_idx + 3*kIdxHeads*kIdxDim, lane);
    } else {
        for (int r = warp; r <= 3*kIdxHeads; r += 8)
            prepare_row(r, idx, p, 3, q_norm, k_norm, ring, keys, q_idx, lane);
        if (warp <= kIdxHeads)
            prepare_row<true>(warp, idx + 3*kIdxLd, p+1, 1, q_norm, k_norm, ring,
                              ring + ((p+7)%kIdxRing)*kIdxDim, q_idx + 3*kIdxHeads*kIdxDim, lane);
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_kernel(
    const hip_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, hip_bfloat16* __restrict__ ring) {
    ring_update(idx, positions[0], tokens, ring, static_cast<int>(threadIdx.x), 256);
}

// ---------------------------------------------------------------------------------------------
// Score: scores[t][b] = sum_h relu(q[t][h] . k[b]) / sqrt(128), FP32 from bf16 inputs.
// One workgroup per query token: 128 threads, thread t owns block t of a 128-block tile, so the
// whole tile is scored with one pass over shared memory and no cross-thread reduction.
// ---------------------------------------------------------------------------------------------
constexpr int kScoreThreads    = 128;
constexpr int kScoreTileBlocks = kScoreThreads;  // one block per thread
constexpr int kScoreQStride    = kIdxDim + 4;    // floats; broadcast reads only
constexpr int kScoreKStride    = kIdxDim + 8;    // bf16; 272-byte rows keep int4 aligned
constexpr int kQueryChunk      = 256;
constexpr float kScoreDivisor  = 11.313708498984761f;  // float(sqrt(128))

struct ScoreShared {
    hip_bfloat16 tile[kScoreTileBlocks * kScoreKStride];
    float q[kIdxHeads * kScoreQStride];
};
static_assert(sizeof(ScoreShared) < 64 * 1024, "indexer score LDS must fit");

__device__ __forceinline__ void score_load_tile(hip_bfloat16* tile,
                                                const hip_bfloat16* __restrict__ block_keys,
                                                int tile_begin, int valid_blocks, int thread) {
    // 256 bytes per block row, 16 bytes per access: 16 accesses per thread.
    constexpr int kChunks = kScoreTileBlocks * kIdxDim * 2 / 16;
#pragma unroll
    for (int i = 0; i < kChunks / kScoreThreads; ++i) {
        const int chunk = thread + i * kScoreThreads;
        const int row   = chunk / (kIdxDim / 8);
        const int col   = (chunk % (kIdxDim / 8)) * 8;
        const int block = tile_begin + row;
        int4 value      = make_int4(0, 0, 0, 0);
        if (block < valid_blocks) {
            __builtin_memcpy(&value, block_keys + static_cast<std::int64_t>(block) * kIdxDim + col,
                             sizeof(value));
        }
        __builtin_memcpy(tile + row * kScoreKStride + col, &value, sizeof(value));
    }
}

__global__ __launch_bounds__(kScoreThreads) void indexer_score_kernel(
    const hip_bfloat16* __restrict__ q_idx, const hip_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld,
    const hip_bfloat16* tree_ring) {
    __shared__ ScoreShared sh;
    const int thread = static_cast<int>(threadIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    if (token >= tokens) return;

    // Highest block count of this query; a dense query has nothing to score.
    const int nb = min(max_blocks, (positions[token] + 1) / kIdxBlock);
    if (nb <= kIdxTopBlocks) return;

    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last =
        min(tile_first + tiles_per_cta, (nb + kScoreTileBlocks - 1) / kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    // q for the four indexer heads: broadcast reads from LDS.
    for (int i = thread; i < kIdxHeads * kIdxDim; i += kScoreThreads) {
        const int head = i / kIdxDim;
        const int dim  = i - head * kIdxDim;
        sh.q[head * kScoreQStride + dim] =
            bf16_to_float(q_idx[static_cast<std::int64_t>(token) * kIdxHeads * kIdxDim + i]);
    }
    __syncthreads();

    float* out_row = scores + static_cast<std::int64_t>(token) * ld;
    for (int tile = tile_first; tile < tile_last; ++tile) {
        __syncthreads();
        score_load_tile(sh.tile, block_keys, tile * kScoreTileBlocks, nb, thread);
        __syncthreads();
        if (tree_ring && token == 3 && (positions[3] % kIdxBlock) == kIdxBlock-1 &&
            tile == (nb-1)/kScoreTileBlocks) {
            sh.tile[((nb-1)%kScoreTileBlocks)*kScoreKStride + thread] =
                tree_ring[((positions[0]+7)%kIdxRing)*kIdxDim + thread];
            __syncthreads();
        }

        const int block = tile * kScoreTileBlocks + thread;
        if (block >= nb) continue;
        const int4* row = reinterpret_cast<const int4*>(sh.tile + thread * kScoreKStride);
        float sum       = 0.0f;
#pragma unroll
        for (int head = 0; head < kIdxHeads; ++head) {
            const float* qh = sh.q + head * kScoreQStride;
            float acc       = 0.0f;
#pragma unroll
            for (int chunk = 0; chunk < kIdxDim / 8; ++chunk) {
                const int4 packed = row[chunk];
                const unsigned words[4] = {static_cast<unsigned>(packed.x),
                                           static_cast<unsigned>(packed.y),
                                           static_cast<unsigned>(packed.z),
                                           static_cast<unsigned>(packed.w)};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int dim = chunk * 8 + 2 * w;
                    const float lo =
                        __uint_as_float((words[w] & 0xffffu) << 16);
                    const float hi = __uint_as_float(words[w] & 0xffff0000u);
                    acc            = __fmaf_rn(qh[dim], lo, acc);
                    acc            = __fmaf_rn(qh[dim + 1], hi, acc);
                }
            }
            sum = __fadd_rn(sum, fmaxf(acc, 0.0f));
        }
        out_row[block] = __fdiv_rn(sum, kScoreDivisor);
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_W20_CTX=1: T = 6 tree verify grouped score. One workgroup per 128-block tile; thread t owns
// block t and carries 16 exact FP32 accumulators (4 chain rows x 4 heads), so the block-key row is
// loaded once for all four rows (rows 4 and 5 alias row 1's selection, see below). Each
// accumulator keeps the sequential dim 0..127 FMA order and the relu-head sum order of
// indexer_score_kernel, so the scores are bit-identical to scoring each row separately.
// ---------------------------------------------------------------------------------------------
struct ScoreSharedCtx {
    hip_bfloat16 tile[kScoreTileBlocks * kScoreKStride];
    float q[kIdxHeads][4][kScoreQStride];
};
static_assert(sizeof(ScoreSharedCtx) < 64 * 1024, "ctx grouped indexer score LDS must fit");

__global__ __launch_bounds__(kScoreThreads) void indexer_score_ctx4_kernel(
    const hip_bfloat16* __restrict__ q_idx, const hip_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, std::int32_t max_blocks,
    float* __restrict__ scores, std::int32_t ld, const hip_bfloat16* tree_ring) {
    __shared__ ScoreSharedCtx sh;
    const int thread = static_cast<int>(threadIdx.x);
    int nb[4];
    int nb_max = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        nb[t] = min(max_blocks, (positions[t] + 1) / kIdxBlock);
        nb_max = max(nb_max, nb[t]);
    }
    if (nb_max <= kIdxTopBlocks) return;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile * kScoreTileBlocks >= nb_max) return;

    for (int i = thread; i < 4 * kIdxHeads * kIdxDim; i += kScoreThreads) {
        const int head  = i / (4 * kIdxDim);
        const int rem   = i - head * 4 * kIdxDim;
        const int token = rem / kIdxDim;
        const int dim   = rem - token * kIdxDim;
        sh.q[head][token][dim] = bf16_to_float(
            q_idx[(static_cast<std::int64_t>(token) * kIdxHeads + head) * kIdxDim + dim]);
    }
    __syncthreads();
    score_load_tile(sh.tile, block_keys, tile * kScoreTileBlocks, nb_max, thread);
    __syncthreads();
    if (tree_ring != nullptr && (positions[3] % kIdxBlock) == kIdxBlock - 1 &&
        nb[3] > kIdxTopBlocks && tile == (nb[3] - 1) / kScoreTileBlocks) {
        sh.tile[((nb[3] - 1) % kScoreTileBlocks) * kScoreKStride + thread] =
            tree_ring[((positions[0] + 7) % kIdxRing) * kIdxDim + thread];
        __syncthreads();
    }

    const int block = tile * kScoreTileBlocks + thread;
    if (block >= nb_max) return;
    const int4* row = reinterpret_cast<const int4*>(sh.tile + thread * kScoreKStride);
    float acc[4][kIdxHeads];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[t][h] = 0.0f;
    }
#pragma unroll 1
    for (int chunk = 0; chunk < kIdxDim / 8; ++chunk) {
        const int4 packed = row[chunk];
        const unsigned words[4] = {static_cast<unsigned>(packed.x),
                                   static_cast<unsigned>(packed.y),
                                   static_cast<unsigned>(packed.z),
                                   static_cast<unsigned>(packed.w)};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int dim  = chunk * 8 + 2 * w;
            const float lo = __uint_as_float((words[w] & 0xffffu) << 16);
            const float hi = __uint_as_float(words[w] & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    acc[t][h] = __fmaf_rn(sh.q[h][t][dim], lo, acc[t][h]);
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    acc[t][h] = __fmaf_rn(sh.q[h][t][dim + 1], hi, acc[t][h]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (nb[t] <= kIdxTopBlocks || block >= nb[t]) continue;
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            sum = __fadd_rn(sum, fmaxf(acc[t][h], 0.0f));
        }
        scores[static_cast<std::int64_t>(t) * ld + block] = __fdiv_rn(sum, kScoreDivisor);
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_ASTRA_INDEX=4: reuse a key across four prefill queries. Scratch is
// borrowed from the first 64 rows of the existing 256-row score workspace.
// The persistent key layout, decode path and radix selector stay unchanged.
__global__ void transpose_index_keys(const hip_bfloat16* keys, unsigned* out,
                                     int blocks, int ld) {
    __shared__ unsigned tile[32][65];
    int tid = threadIdx.x;
    int base = blockIdx.x * 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = j * 256 + tid;
        int b = base + (i >> 6);
        unsigned word = 0;
        if (b < blocks)
            __builtin_memcpy(&word, keys + b * kIdxDim + (i & 63) * 2, sizeof(word));
        tile[i >> 6][i & 63] = word;
    }
    __syncthreads();
    int b = base + (tid & 31);
    if (b >= blocks) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int pair = j * 8 + (tid >> 5);
        out[pair * ld + b] = tile[tid & 31][pair];
    }
}

template<int Rows>
__global__ __launch_bounds__(128) void score_prefill_tile(
    const hip_bfloat16* __restrict__ q, const unsigned* __restrict__ keys,
    const int* __restrict__ pos, int count, int blocks, float* scores, int ld) {
    static_assert(kIdxDim == 128 && kIdxHeads == 4);
    __shared__ float4 queries[Rows][kIdxDim];
    int t = blockIdx.y * Rows;
    int lane = threadIdx.x;
    int b = blockIdx.x * 128 + lane;
    int nb[Rows];
    int limit = 0;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        nb[r] = t+r < count ? min(blocks, (pos[t+r] + 1) / kIdxBlock) : 0;
        limit = max(limit, nb[r]);
    }
    if (limit <= kIdxTopBlocks || blockIdx.x * 128 >= limit) return;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const auto* p = q + min(t+r, count-1) * 512 + lane;
        queries[r][lane] = make_float4(bf16_to_float(p[0]), bf16_to_float(p[128]),
                                       bf16_to_float(p[256]), bf16_to_float(p[384]));
    }
    __syncthreads();
    if (b >= limit) return;
    float4 a[Rows] = {};
    // Maintain the exact 128 dependent FP32 FMAs per head. The four heads
    // and consecutive queries are independent instruction streams.
#pragma unroll 4
    for (int j = 0; j < 64; ++j) {
        unsigned word = keys[j * ld + b];
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            float k = __uint_as_float(d ? (word & 0xffff0000u) : (word << 16));
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float4 v = queries[r][j * 2 + d];
                a[r].x = __fmaf_rn(v.x, k, a[r].x);
                a[r].y = __fmaf_rn(v.y, k, a[r].y);
                a[r].z = __fmaf_rn(v.z, k, a[r].z);
                a[r].w = __fmaf_rn(v.w, k, a[r].w);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (b < nb[r] && nb[r] > kIdxTopBlocks) {
            float sum = __fadd_rn(0.f, fmaxf(a[r].x, 0.f));
            sum = __fadd_rn(sum, fmaxf(a[r].y, 0.f));
            sum = __fadd_rn(sum, fmaxf(a[r].z, 0.f));
            sum = __fadd_rn(sum, fmaxf(a[r].w, 0.f));
            scores[(t+r) * ld + b] = __fdiv_rn(sum, kScoreDivisor);
        }
    }
}

// Select: one workgroup per query; exact top-512 of the (score, -block id) keys, emitted ascending.
// A single workgroup walking ~25K scores several times is instruction bound, so the common path
// touches every score once: 512 evenly spaced samples give a conservative threshold t (the r-th
// largest sample, r sized so ~2x512 scores are expected at or above it), one pass compacts the
// scores >= t into shared memory, and the exact radix select, tie-break and ordering run on those
// candidates. Whenever at least 512 scores are >= t the top 512 are all candidates, so the result
// is exact; if fewer than 512 land there, a warp's 256-slot segment overflows, or nb > 65536, the
// workgroup falls back to a radix select over all scores with an order-preserving emission.
// ---------------------------------------------------------------------------------------------
constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kCandidates    = 4096;
constexpr int kSelectBatch   = 8;

constexpr int kWarpCandidates = kCandidates / kSelectWarps;
constexpr int kBitmapWords    = 2048;  // ascending emission via a block bitmap: nb <= 65536

struct SelectShared {
    int histogram[256];
    int digit[3];
    unsigned sample[kSelectThreads];
    unsigned cand_key[kCandidates];
    int cand_id[kCandidates];
    unsigned bitmap[kBitmapWords];
    int warp_count[kSelectWarps + 1];
    int warp_gt[kSelectWarps];
    int warp_eq[kSelectWarps];
};
static_assert(sizeof(SelectShared) < 64 * 1024, "indexer select LDS must fit");

// Total-order key for a finite FP32 score and a non-negative int32 id: larger keys mean higher
// scores, exact numeric ties mean lower ids. Key zero is below every finite score/id pair.
__device__ __forceinline__ unsigned ordered_score_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const unsigned bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

// Result of an MSB-first radix select for the `want`-th largest of n keys: keys whose masked value
// exceeds `prefix` are above it; `want` of the `bucket` keys whose masked value equals `prefix`
// complete the top set.
struct RadixResult {
    unsigned prefix;
    unsigned mask;
    int want;
    int bucket;
};

// `visit(fn)` must call fn(key, valid) for every key assigned to the calling thread, the same number
// of times on every lane of a wave.
template <class Visit>
__device__ RadixResult radix_select(int want, Visit visit, SelectShared& sh) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    RadixResult r{0u, 0u, want, 0};
    for (int i = thread; i < 256; i += kSelectThreads) sh.histogram[i] = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        visit([&](unsigned key, bool valid) {
            const bool match = valid && (key & r.mask) == r.prefix;
            if (match) {
                const int digit = static_cast<int>((key >> shift) & 255u);
                atomicAdd(&sh.histogram[digit], 1);
            }
        });
        __syncthreads();
        // Warp 0 finds the digit holding the want-th largest key (lane l owns digits 255-8l ..
        // 248-8l, so its exclusive prefix counts the keys in larger digits) and clears the
        // histogram for the next pass.
        if (thread < 32) {
            int h[8];
            int local = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                h[b] = sh.histogram[255 - (lane * 8 + b)];
                local += h[b];
            }
            int inclusive = local;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += v;
            }
            int greater = inclusive - local;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (greater < r.want && greater + h[b] >= r.want) {
                    sh.digit[0] = 255 - (lane * 8 + b);
                    sh.digit[1] = greater;
                    sh.digit[2] = h[b];
                }
                greater += h[b];
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) sh.histogram[255 - (lane * 8 + b)] = 0;
        }
        __syncthreads();
        const int digit = sh.digit[0];
        r.want -= sh.digit[1];
        r.bucket = sh.digit[2];
        r.prefix |= static_cast<unsigned>(digit) << shift;
        r.mask |= 255u << shift;
        if (r.bucket == r.want) break;  // the whole bucket is taken
    }
    return r;
}

__global__ __launch_bounds__(kSelectThreads) void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t max_blocks, std::int32_t ld,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected,
    std::int32_t* __restrict__ counts) {
    static_assert(kSelectThreads * 4 == kBitmapWords, "four bitmap words per thread");
    __shared__ SelectShared sh;
    const int thread       = static_cast<int>(threadIdx.x);
    const int lane         = thread & 31;
    const int warp         = thread >> 5;
    const int token        = static_cast<int>(blockIdx.x);
    const int nb           = min(max_blocks, (positions[token] + 1) / kIdxBlock);
    std::int32_t* out      = selected + static_cast<std::int64_t>(token) * kIdxTopBlocks;
    if (nb <= kIdxTopBlocks) {
        for (int i = thread; i < nb; i += kSelectThreads) out[i] = i;
        if (thread == 0) counts[token] = nb;
        return;
    }
    if (thread == 0) counts[token] = kIdxTopBlocks;
    const float* row        = scores + static_cast<std::int64_t>(token) * ld;
    const unsigned lower    = (1u << lane) - 1u;

    // ---- Threshold from samples (every score is a candidate when they all fit).
    unsigned threshold = 0;
    if (nb > kCandidates) {
        sh.sample[thread] =
            ordered_score_bits(row[static_cast<int>((static_cast<std::int64_t>(thread) * nb) /
                                                    kSelectThreads)]);
        __syncthreads();
        const int rank =
            min(kSelectThreads,
                static_cast<int>((2LL * kIdxTopBlocks * kSelectThreads + nb - 1) / nb) + 8);
        threshold =
            radix_select(rank, [&](auto&& fn) { fn(sh.sample[thread], true); }, sh).prefix;
    }

    // ---- Compact the candidates (key >= threshold) into per-warp segments: no shared atomics.
    // Unused slots keep key 0, below every score key, so with >= 512 real candidates they can never
    // reach the selection; their id is INT_MAX so the exact-tie rank cannot count them.
    for (int i = thread; i < kCandidates; i += kSelectThreads) {
        sh.cand_key[i] = 0u;
        sh.cand_id[i]  = INT_MAX;
    }
    __syncthreads();
    int warp_found   = 0;
    const int vectors = (nb + 3) / 4;
    for (int base = warp * 32; base < vectors; base += kSelectThreads * kSelectBatch) {
        float4 v[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi = base + j * kSelectThreads + lane;
            v[j] = vi < vectors ? *reinterpret_cast<const float4*>(row + 4 * vi)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi     = base + j * kSelectThreads + lane;
            const float e[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i         = 4 * vi + k;
                const unsigned kv   = ordered_score_bits(e[k]);
                const bool take     = i < nb && kv >= threshold;
                const unsigned bits = __ballot(take);
                const int slot      = warp_found + __popc(bits & lower);
                if (take && slot < kWarpCandidates) {
                    sh.cand_key[warp * kWarpCandidates + slot] = kv;
                    sh.cand_id[warp * kWarpCandidates + slot]  = i;
                }
                warp_found += __popc(bits);
            }
        }
    }
    if (lane == 0) sh.warp_count[warp] = warp_found;
    __syncthreads();
    int candidates = 0;
    bool overflow  = false;
    for (int w = 0; w < kSelectWarps; ++w) {
        candidates += sh.warp_count[w];
        overflow |= sh.warp_count[w] > kWarpCandidates;
    }

    if (candidates >= kIdxTopBlocks && !overflow && nb <= kBitmapWords * 32) {
        // Each warp histograms its own segment's valid candidates.
        const int own       = sh.warp_count[warp];
        const RadixResult r = radix_select(
            kIdxTopBlocks,
            [&](auto&& fn) {
                for (int base = 0; base < own; base += 32) {
                    const int i = base + lane;
                    fn(i < own ? sh.cand_key[warp * kWarpCandidates + i] : 0u, i < own);
                }
            },
            sh);
        for (int i = thread; i < kBitmapWords; i += kSelectThreads) sh.bitmap[i] = 0u;
        __syncthreads();
        for (int j = lane; j < own; j += 32) {
            const int c       = warp * kWarpCandidates + j;
            const unsigned key = sh.cand_key[c] & r.mask;
            bool take          = key > r.prefix;
            if (key == r.prefix) {
                if (r.want == r.bucket) {
                    take = true;
                } else {  // exact score ties: the lowest block ids win
                    const int id = sh.cand_id[c];
                    int rank     = 0;
                    for (int o = 0; o < kCandidates; ++o) {
                        rank += (sh.cand_key[o] & r.mask) == r.prefix && sh.cand_id[o] < id;
                    }
                    take = rank < r.want;
                }
            }
            if (take) atomicOr(&sh.bitmap[sh.cand_id[c] >> 5], 1u << (sh.cand_id[c] & 31));
        }
        __syncthreads();
        // Ascending emission: thread t owns bitmap words [4t, 4t + 4); an exclusive scan of the
        // per-thread bit counts gives each thread its first output slot.
        constexpr int kWordsPerThread = kBitmapWords / kSelectThreads;
        unsigned words[kWordsPerThread];
        int bits = 0;
#pragma unroll
        for (int k = 0; k < kWordsPerThread; ++k) {
            words[k] = sh.bitmap[thread * kWordsPerThread + k];
            bits += __popc(words[k]);
        }
        int inclusive = bits;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
            if (lane >= offset) inclusive += v;
        }
        if (lane == 31) sh.warp_count[warp] = inclusive;
        __syncthreads();
        int slot = inclusive - bits;
        for (int w = 0; w < warp; ++w) slot += sh.warp_count[w];
#pragma unroll
        for (int k = 0; k < kWordsPerThread; ++k) {
            unsigned word = words[k];
            while (word != 0u) {
                const int b = __ffs(word) - 1;
                out[slot++] = (thread * kWordsPerThread + k) * 32 + b;
                word &= word - 1u;
            }
        }
        return;
    }

    // ---- Fallback: radix select over every score, then an order-preserving emission. Warp w owns
    // the contiguous range [w*segment, (w+1)*segment); per-warp totals give each warp its output
    // offset and equal-rank base, then warps emit with ballots only.
    const RadixResult r = radix_select(
        kIdxTopBlocks,
        [&](auto&& fn) {
            for (int base = 0; base < nb; base += kSelectThreads * kSelectBatch) {
                unsigned keys[kSelectBatch];
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) {
                    const int i = base + j * kSelectThreads + thread;
                    keys[j]     = i < nb ? ordered_score_bits(row[i]) : 0u;
                }
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) {
                    fn(keys[j], base + j * kSelectThreads + thread < nb);
                }
            }
        },
        sh);
    const int segment = (((nb + kSelectWarps - 1) / kSelectWarps) + 31) & ~31;
    const int begin   = warp * segment;
    const int end     = min(nb, begin + segment);
    int gt = 0, eq = 0;
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        unsigned keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (ordered_score_bits(row[i]) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            gt += __popc(__ballot(i < end && keys[j] > r.prefix));
            eq += __popc(__ballot(i < end && keys[j] == r.prefix));
        }
    }
    if (lane == 0) {
        sh.warp_gt[warp] = gt;
        sh.warp_eq[warp] = eq;
    }
    __syncthreads();
    int eq_rank = 0, slot = 0;
    for (int w = 0; w < warp; ++w) {
        slot += sh.warp_gt[w] + min(sh.warp_eq[w], max(0, r.want - eq_rank));
        eq_rank += sh.warp_eq[w];
    }
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        unsigned keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (ordered_score_bits(row[i]) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i            = base + 32 * j + lane;
            const bool is_eq       = i < end && keys[j] == r.prefix;
            const unsigned eq_bits = __ballot(is_eq);
            const bool take        = i < end && (keys[j] > r.prefix ||
                                          (is_eq && eq_rank + static_cast<int>(__popc(eq_bits & lower)) <
                                                        r.want));
            const unsigned take_bits = __ballot(take);
            if (take) out[slot + __popc(take_bits & lower)] = i;
            eq_rank += __popc(eq_bits);
            slot += __popc(take_bits);
        }
    }
}

constexpr int score_ld(int max_blocks) { return (max_blocks + 3) & ~3; }

// QWR_W20_QSA6: the two T = 6 tree siblings (rows 4, 5) share row 1's rotated indexer query and
// position, so their score/selection is bit-identical to row 1's. Copy the finished row 1 output
// into both sibling rows after scoring/selecting only the four chain rows.
__global__ __launch_bounds__(256) void indexer_tree6_alias_kernel(
    std::int32_t* __restrict__ selected, std::int32_t* __restrict__ counts, std::int32_t src,
    std::int32_t dst0, std::int32_t dst1) {
    const int thread = static_cast<int>(threadIdx.x);
    if (thread == 0) {
        counts[dst0] = counts[src];
        counts[dst1] = counts[src];
    }
    const std::int64_t src_base = static_cast<std::int64_t>(src) * kIdxTopBlocks;
    const std::int64_t d0_base  = static_cast<std::int64_t>(dst0) * kIdxTopBlocks;
    const std::int64_t d1_base  = static_cast<std::int64_t>(dst1) * kIdxTopBlocks;
    for (int i = thread; i < kIdxTopBlocks; i += 256) {
        const std::int32_t v = selected[src_base + i];
        selected[d0_base + i] = v;
        selected[d1_base + i] = v;
    }
}

}  // namespace

bool indexer_tree4_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_ASTRA_TREE_INDEX");
        return v && std::atoi(v) == 1;
    }();
    return enabled;
}

void indexer_prepare_tree4(const hip_bfloat16* idx, const int* positions,
                           const float* q_norm, const float* k_norm, hip_bfloat16* ring,
                           hip_bfloat16* keys, hip_bfloat16* q_idx, hipStream_t stream) {
    if (qsa_detail::w18_mixer_enabled()) {
        indexer_prepare_tree_kernel<1024><<<1, 1024, 0, stream>>>(idx, positions, q_norm, k_norm,
                                                                ring, keys, q_idx);
    } else {
        indexer_prepare_tree_kernel<256><<<1, 256, 0, stream>>>(idx, positions, q_norm, k_norm,
                                                               ring, keys, q_idx);
    }
}

void indexer_prepare(const hip_bfloat16* idx, const std::int32_t* positions, std::int32_t tokens,
                     const float* q_norm, const float* k_norm, hip_bfloat16* ring,
                     hip_bfloat16* block_keys, hip_bfloat16* q_idx, hipStream_t stream) {
    if (tokens <= 0) return;
    if (tokens <= kSingleCtaMaxTokens) {
        indexer_prepare_kernel<true><<<dim3(1), dim3(kPrepareWarps * 32), 0, stream>>>(
            idx, positions, tokens, q_norm, k_norm, ring, block_keys, q_idx);
    } else {
        const int max_rows = tokens * kIdxHeads + tokens / kIdxBlock + 1;
        const int grid     = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        indexer_prepare_kernel<false><<<dim3(grid), dim3(kPrepareWarps * 32), 0, stream>>>(
            idx, positions, tokens, q_norm, k_norm, ring, block_keys, q_idx);
        indexer_ring_update_kernel<<<dim3(1), dim3(256), 0, stream>>>(idx, positions, tokens, ring);
    }
}

std::size_t indexer_score_workspace_bytes(std::int32_t tokens, std::int32_t max_blocks) {
    const std::size_t rows =
        static_cast<std::size_t>(std::min(tokens, kQueryChunk));
    return rows * static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_topk(const hip_bfloat16* q_idx, const hip_bfloat16* block_keys,
                        const std::int32_t* positions, std::int32_t tokens, std::int32_t max_blocks,
                        void* workspace, std::size_t workspace_bytes, std::int32_t* selected,
                        std::int32_t* counts, hipStream_t stream, const hip_bfloat16* tree_ring,
                        bool tree6_siblings, bool tree6_ctx) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk: negative max_blocks");
    const bool need_scores = max_blocks > kIdxTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk: workspace too small");
    }
    const bool tree6_alias = (tree6_siblings || tree6_ctx) && tokens == 6;
    const std::int32_t work_tokens = tree6_alias ? 4 : tokens;
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    static const int rows = [] {
        const char* v = std::getenv("QWR_ASTRA_INDEX");
        return v ? std::atoi(v) : 0;
    }();
    const bool tiled = need_scores && work_tokens >= 128 && (rows == 4 || rows == 2);
    const int step = tiled ? std::min(kQueryChunk, work_tokens) - 64 : kQueryChunk;
    auto* transposed = static_cast<unsigned*>(workspace);
    if (tiled) {
        transpose_index_keys<<<(max_blocks+31)/32, 256, 0, stream>>>(block_keys, transposed, max_blocks, ld);
        scores += 64 * ld;
    }
    for (int begin = 0; begin < work_tokens; begin += step) {
        const int chunk = std::min(step, work_tokens - begin);
        if (tiled) {
            dim3 grid(total_tiles, (chunk + rows - 1) / rows);
            const auto* q = q_idx + static_cast<std::int64_t>(begin) * kIdxHeads * kIdxDim;
            if (rows == 4)
                score_prefill_tile<4><<<grid, 128, 0, stream>>>(q, transposed, positions + begin,
                                                               chunk, max_blocks, scores, ld);
            else
                score_prefill_tile<2><<<grid, 128, 0, stream>>>(q, transposed, positions + begin,
                                                               chunk, max_blocks, scores, ld);
        } else if (need_scores && tree6_ctx && chunk == 4) {
            const dim3 grid(static_cast<unsigned>(total_tiles));
            indexer_score_ctx4_kernel<<<grid, dim3(kScoreThreads), 0, stream>>>(
                q_idx + static_cast<std::int64_t>(begin) * kIdxHeads * kIdxDim, block_keys,
                positions + begin, max_blocks, scores, ld, tree_ring);
        } else if (need_scores) {
            const int tiles_per_cta = chunk <= 8 ? 2 : 8;
            const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                            static_cast<unsigned>(chunk));
            indexer_score_kernel<<<grid, dim3(kScoreThreads), 0, stream>>>(
                q_idx + static_cast<std::int64_t>(begin) * kIdxHeads * kIdxDim, block_keys,
                positions + begin, chunk, max_blocks, tiles_per_cta, scores, ld, tree_ring);
        }
        indexer_select_kernel<<<dim3(chunk), dim3(kSelectThreads), 0, stream>>>(
            static_cast<const float*>(scores), max_blocks, ld, positions + begin,
            selected + static_cast<std::int64_t>(begin) * kIdxTopBlocks, counts + begin);
    }
    if (tree6_alias) {
        indexer_tree6_alias_kernel<<<dim3(1), dim3(256), 0, stream>>>(selected, counts, 1, 4, 5);
    }
}

}  // namespace qwr::kernels
