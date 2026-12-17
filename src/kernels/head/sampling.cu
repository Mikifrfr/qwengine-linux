// Port of ext/qwengine/src/kernels/head/sampling.cu to HIP.
//
// Zero-CUB two-launch route: <= 64 tiles per column run threshold-filtered exact warp-bitonic
// top-20 over penalty-adjusted logits, then 1 CTA per column merges all tile lists, normalizes
// support, and draws the token (plus an optional DraftDistribution for MTP speculative sampling).
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

struct DraftArgs {
    const std::int32_t* id_map   = nullptr;
    const std::int32_t* overlay  = nullptr;
    std::int32_t overlay_len     = 0;
    std::int32_t position_offset = 0;
    const std::uint32_t* draw    = nullptr;
    DraftDistribution* dist      = nullptr;
    std::int32_t count_tokens    = 1;
};

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const float* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      std::int32_t num_tiles, SamplingWorkspace workspace,
                                      DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tile           = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base  = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len       = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin        = tile * tile_len;
    const int t_end          = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw = logits[base + v];
            const float x =
                penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v, cfg,
                                                    draft.overlay, draft.overlay_len)
                          : raw;
            const unsigned long long key = sampling_sort_key(x, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits[base + v];
            const float x =
                penalties ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v, cfg,
                                                    draft.overlay, draft.overlay_len)
                          : raw;
            key = sampling_sort_key(x, v);
        }
        top20 = sampling_warp_merge_top20_from32(top20, key, cap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t num_tiles,
    SamplingWorkspace workspace, DraftArgs draft) {
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = static_cast<int>(threadIdx.x);
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
        unsigned long long best = 0ull;
        for (int t = tid; t < num_tiles; t += kSamplerGroupBlock) {
            const unsigned long long key =
                workspace.partial_keys[sampling_partial_offset(workspace, col, t, 0)];
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int row    = sampling_key_index(best);
            const int picked = draft.id_map ? draft.id_map[row] : row;
            out[col]         = picked;
            if (draft.count_tokens && cfg.token_counts != nullptr) {
                atomicAdd(&cfg.token_counts[picked], 1);
            }
            if (draft.dist != nullptr) { draft.dist[col].n = 0; }
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        const unsigned long long cand =
            (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
                         : 0ull;
        top20 = sampling_warp_merge_top20(top20, cand, lane);
    }
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col] + draft.position_offset,
                                             purpose, draft.draw != nullptr ? *draft.draw : 0u);
        float acc         = 0.0f;
        int row           = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                row = cand_idx[j];
                break;
            }
        }
        const int picked = draft.id_map ? draft.id_map[row] : row;
        out[col]         = picked;
        if (draft.count_tokens && cfg.token_counts != nullptr) {
            atomicAdd(&cfg.token_counts[picked], 1);
        }
        if (draft.dist != nullptr) {
            DraftDistribution& q = draft.dist[col];
            q.n                  = support;
            for (int j = 0; j < support; ++j) {
                q.ids[j]   = draft.id_map ? draft.id_map[cand_idx[j]] : cand_idx[j];
                q.probs[j] = prob[j];
            }
        }
    }
}

// ---- plain-sampler-compatible tiled route ------------------------------------------------------
// The T=1 decode sampler in step_kernels.cu (sample_kernel) is one 1024-thread CTA that makes K=20
// serial full-vocab passes. This route builds the identical K=20 candidate list with one coalesced
// tiled pass (<= 64 CTAs) plus one finalize CTA, then replays sample_kernel's arithmetic verbatim:
// same numeric value/id order (sampling_sort_key canonicalizes -0.0 so zeros tie exactly like the
// sampled loop's `v == prev` test), same penalty adjustment, same __expf association, same
// min-p/top-p order, and the same counter RNG (seed, *position, purpose). For finite logits and
// temperature > 0 it emits exactly the same token, so enabling it does not shift the stream.

// Bit-identical to step_kernels.cu's uniform01 (and w5's spec_uniform01): one splitmix64 of
// seed ^ (uint32(position) << 32) ^ uint32(purpose), 24 bits. Kept local so this translation unit
// does not depend on model internals; test_sampler_fast pins the equivalence to sample_kernel.
__device__ __forceinline__ float plain_uniform01(std::uint64_t seed, std::int32_t pos,
                                                 std::int32_t purpose) {
    std::uint64_t s = seed ^ (std::uint64_t(std::uint32_t(pos)) << 32) ^
                      std::uint64_t(std::uint32_t(purpose));
    s += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = s;
    z              = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z              = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return float((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// sample_kernel's penalty adjustment, expression for expression: one subtraction of the combined
// penalty, only for counts above zero. sampling_adjusted_logit() splits the subtraction in two and
// can differ by an ulp when frequency_penalty != 0.
__device__ __forceinline__ float plain_adjusted_logit(float raw, int v,
                                                      const SamplingConfig& c) {
    float x                    = raw;
    const std::int32_t* counts = c.token_counts;
    if (counts != nullptr) {
        const int cc = counts[v];
        if (cc > 0) x -= c.presence_penalty + c.frequency_penalty * static_cast<float>(cc);
    }
    return x;
}

__launch_bounds__(kSamplerBlock) __global__ void sampling_plain_partial_kernel(
    const float* logits, const SamplingConfig* cfg_ptr, std::int32_t vocab,
    std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int tile                  = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg        = *cfg_ptr;
    const int tile_len              = (vocab + num_tiles - 1) / num_tiles;
    const int t_begin               = tile * tile_len;
    const int t_end                 = min(vocab, t_begin + tile_len);
    const int warp                  = static_cast<int>(threadIdx.x) >> 5;
    const int lane                  = static_cast<int>(threadIdx.x) & 31;
    unsigned long long top20        = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) { key = sampling_sort_key(plain_adjusted_logit(logits[v], v, cfg), v); }
        top20 = sampling_warp_merge_top20_from32(top20, key, kSamplerCandidateCap, lane);
    }

    __shared__ unsigned long long smem[kSamplerBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < kSamplerCandidateCap) {
            workspace.partial_keys[sampling_partial_offset(workspace, 0, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_plain_finalize_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* position,
    std::int32_t purpose, std::int32_t num_tiles, SamplingWorkspace workspace) {
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig c   = *cfg_ptr;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ std::int32_t cand_idx[kSamplerCandidateCap];

    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
        const unsigned long long cand =
            (lane < kSamplerCandidateCap)
                ? workspace.partial_keys[sampling_partial_offset(workspace, 0, t, lane)]
                : 0ull;
        top20 = sampling_warp_merge_top20(top20, cand, lane);
    }
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerGroupBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < kSamplerCandidateCap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
    }
    __syncthreads();
    if (tid != 0) { return; }

    // sample_kernel's sampler arithmetic, copied verbatim (K is fixed; top_k is deliberately
    // ignored exactly as in the plain sampler).
    constexpr int K = kSamplerCandidateCap;
    float vals[K];
    std::int32_t ids[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        vals[k] = cand_val[k];
        ids[k]  = cand_idx[k];
    }
    float mx = vals[0];
    for (int k = 1; k < K; ++k) mx = fmaxf(mx, vals[k]);
    const float inv_t = 1.0f / c.temperature;
    float probs[K];
    float z = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        probs[k] = __expf((vals[k] - mx) * inv_t);
        z += probs[k];
    }
    float maxp = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        probs[k] /= z;
        maxp = fmaxf(maxp, probs[k]);
    }
    int n = K;
    if (c.min_p > 0.0f) {
        while (n > 1 && probs[n - 1] < c.min_p * maxp) --n;
    }
    if (c.top_p < 1.0f) {
        float cum = 0.0f;
        int keep  = 1;
        for (int k = 0; k < n; ++k) {
            cum += probs[k];
            keep = k + 1;
            if (cum >= c.top_p) break;
        }
        n = keep;
    }
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += probs[k];
    const float u         = plain_uniform01(c.seed, *position, purpose);
    float cdf             = 0.0f;
    std::int32_t picked   = ids[n - 1];
    for (int k = 0; k < n; ++k) {
        cdf += probs[k] / sum;
        if (u < cdf) {
            picked = ids[k];
            break;
        }
    }
    out[0] = picked;
    if (c.token_counts != nullptr) { atomicAdd(&c.token_counts[picked], 1); }
}

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

void check_route(std::int32_t token_domain, std::int32_t columns, const char* what) {
    if (token_domain > dims::kVocab || !sampler_route_ok(token_domain, columns)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and columns in "
                                    "[1, 16]");
    }
}

void launch_sample(const float* logits, std::int32_t T, std::int32_t token_domain,
                   std::int32_t row_stride, const SamplingConfig* config,
                   const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                   const DraftArgs& draft, void* workspace, std::size_t workspace_bytes,
                   hipStream_t stream, const char* what) {
    check_route(token_domain, T, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(T));
    sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, config, token_domain, row_stride, num_tiles, scratch, draft);
    QWR_HIP_CHECK(hipGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(T));
    sampling_finalize_sample_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        out, config, positions, purpose, token_domain, num_tiles, scratch, draft);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, hipStream_t stream) {
    if (T == 0) { return; }
    launch_sample(logits, T, token_domain, dims::kVocab, config, positions, purpose, out,
                  DraftArgs{}, workspace, workspace_bytes, stream, "sample");
}

void sample_plain_topk(const float* logits, std::int32_t token_domain,
                       const SamplingConfig* config, const std::int32_t* position,
                       std::int32_t purpose, std::int32_t* out, void* workspace,
                       std::size_t workspace_bytes, hipStream_t stream) {
    check_route(token_domain, 1, "sample_plain_topk");
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, 1);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("sample_plain_topk: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    sampling_plain_partial_kernel<<<static_cast<unsigned int>(num_tiles), kSamplerBlock, 0,
                                    stream>>>(logits, config, token_domain, num_tiles, scratch);
    QWR_HIP_CHECK(hipGetLastError());
    sampling_plain_finalize_kernel<<<1, kSamplerGroupBlock, 0, stream>>>(
        out, config, position, purpose, num_tiles, scratch);
    QWR_HIP_CHECK(hipGetLastError());
}

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map,
                   const SamplingConfig* config, const std::int32_t* positions,
                   std::int32_t position_offset, const std::uint32_t* draw,
                   const std::int32_t* overlay, std::int32_t overlay_len, std::int32_t* out,
                   DraftDistribution* dist, void* workspace, std::size_t workspace_bytes,
                   hipStream_t stream) {
    if (rows == 0) { return; }
    if (row_stride < token_domain || overlay_len < 0 || (overlay_len > 0 && overlay == nullptr)) {
        throw std::invalid_argument("sample_drafts: bad row stride or overlay");
    }
    DraftArgs draft;
    draft.id_map          = id_map;
    draft.overlay         = overlay;
    draft.overlay_len     = overlay_len;
    draft.position_offset = position_offset;
    draft.draw            = draw;
    draft.dist            = dist;
    draft.count_tokens    = 0;
    launch_sample(logits, rows, token_domain, row_stride, config, positions, kSamplePurposeDraft,
                  out, draft, workspace, workspace_bytes, stream, "sample_drafts");
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, hipStream_t stream) {
    if (count <= 0) { return; }
    constexpr int kBlock = 256;
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(token_ids, count,
                                                                                token_counts);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
