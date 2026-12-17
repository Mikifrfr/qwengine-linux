// Port of ext/qwengine/src/kernels/head/sampling_device.cuh to HIP / Wave32.
//
// Shared implementation primitives for sampling and speculative acceptance over FP32 logits.
// The ordering key is exact for finite logits (including numeric-zero ties); candidate storage is
// bounded by the semantic top-20 cap and all global staging is supplied by the caller.
#pragma once

#include "kernels/common/score_id_order.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <climits>
#include <cstdint>

namespace qwr::kernels {

// Fast exact descending 32-lane bitonic warp sort and top-20 merge (zero CUB overhead).
__device__ __forceinline__ unsigned long long sampling_warp_sort32_desc(unsigned long long v,
                                                                        int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor(v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ unsigned long long
sampling_warp_merge_top20_from32(unsigned long long top20, unsigned long long in_key, int cap,
                                 int lane) {
    const unsigned long long thresh = __shfl(top20, cap - 1);
    const unsigned int mask =
        static_cast<unsigned int>(__ballot(static_cast<int>(in_key > thresh)));
    if (mask == 0u) return top20;
    if (mask & 0x00000FFFu) {
        const unsigned long long s = __shfl(in_key, (lane >= 20) ? (lane - 20) : 0);
        top20                      = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const unsigned long long s = __shfl(in_key, (lane >= 20) ? (lane - 8) : 0);
        top20                      = sampling_warp_sort32_desc((lane < 20) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const unsigned long long s = __shfl(in_key, (lane >= 20 && lane < 28) ? (lane + 4) : 0);
        top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ unsigned long long sampling_warp_merge_top20(unsigned long long top20,
                                                                        unsigned long long cand20,
                                                                        int lane) {
    const unsigned long long lo12 = __shfl(cand20, (lane >= 20) ? (lane - 20) : 0);
    top20                         = sampling_warp_sort32_desc((lane < 20) ? top20 : lo12, lane);
    const unsigned long long hi8  = __shfl(cand20, (lane >= 20 && lane < 28) ? (lane - 8) : 0);
    top20 = sampling_warp_sort32_desc((lane < 20) ? top20 : ((lane < 28) ? hi8 : 0ull), lane);
    return top20;
}

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down(key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down(key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

__host__ __device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [0,1) from (seed, position, purpose, sub). Pure function of its inputs so it is
// safe under HIP-graph replay (no mutable RNG state).
__host__ __device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                           int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
                0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);  // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

// Applies presence/frequency penalties to a raw logit. `overlay`/`overlay_len` carry a round-local
// count overlay: tokens already committed earlier in the current speculative round but not yet
// flushed to the global `token_counts`.
__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const std::int32_t* overlay = nullptr,
                                                         int overlay_len             = 0) {
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return x; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

// Turns the sorted candidates cand_val[0..n) into the normalized truncated support prob[0..*n).
__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const float inv_temp = 1.0f / cfg.temperature;
        const float m        = cand_val[0] * inv_temp;
        float sum            = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float e = __expf(cand_val[j] * inv_temp - m);
            prob[j]       = e;
            sum += e;
        }
        const float e0           = prob[0];
        const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
        const bool top_p_active  = (cfg.top_p < 1.0f);
        const float top_p_target = cfg.top_p * sum;
        float cum                = 0.0f;
        int support              = 0;
        for (int j = 0; j < n; ++j) {
            if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
            cum += prob[j];
            support = j + 1;
            if (top_p_active && cum >= top_p_target) { break; }
        }
        if (support < 1) { support = 1; }
        float ssum = 0.0f;
        for (int j = 0; j < support; ++j) { ssum += prob[j]; }
        const float inv = 1.0f / ssum;
        for (int j = 0; j < support; ++j) { prob[j] *= inv; }
        *n_support = support;
    }
    __syncthreads();
}

// thread-0 helper: inverse-CDF pick over a normalized `prob[0..n-1]` support, optionally
// excluding `exclude` (a rejected draft token) and renormalizing over the remainder.
__device__ __forceinline__ int sampling_pick_from_support(const int* cand_idx, const float* prob,
                                                          int n, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

// Proposal contract for the exact sampled verifier (thread-0 only, <= 32 entries). A matched q was
// built with the same SamplingConfig as p (temperature and the plain sampler's top-20 truncation)
// and is the exact distribution the draft was drawn from: ids distinct, probabilities strictly
// positive, descending, normalized, and n <= cap (cap <= kDraftSupport = 32). A violating proposal
// is a caller contract error; the verifier rejects the draft instead of using a different q, which
// would silently invalidate the residual identity P(X=x) = p(x).
__device__ __forceinline__ bool sampling_proposal_ok(const DraftDistribution& q, int cap,
                                                     float sum_tol = 2.0e-4f) {
    if (q.n < 1 || q.n > kDraftSupport || q.n > cap) { return false; }
    float sum = 0.0f;
    for (int j = 0; j < q.n; ++j) {
        const float p = q.probs[j];
        if (!(p > 0.0f) || !(p <= 1.0f)) { return false; }
        if (j > 0 && p > q.probs[j - 1]) { return false; }
        for (int t = 0; t < j; ++t) {
            if (q.ids[t] == q.ids[j]) { return false; }
        }
        sum += p;
    }
    return sum > 1.0f - sum_tol && sum < 1.0f + sum_tol;
}

// thread-0 helper: inverse-CDF pick from the residual max(0, p - q) of speculative sampling,
// renormalized. `n` is the target support (<= kSamplerCandidateCap = 20); q may be wider (up to
// kDraftSupport = 32). q ids outside the target support contribute zero residual; target ids with
// p <= q contribute zero residual, so the normalizer equals 1 - sum(min(p,q)) exactly.
__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_idx,
                                                      const float* q_prob, int q_n, float u) {
    if (q_n > kDraftSupport) { q_n = kDraftSupport; }
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = prob[j] > q ? prob[j] - q : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) { continue; }
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

}  // namespace qwr::kernels
