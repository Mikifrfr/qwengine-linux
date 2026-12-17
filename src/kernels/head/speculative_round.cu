// Port of ext/qwengine/src/kernels/head/speculative_round.cu to HIP.
//
// Single-request chain verification over FP32 logits [k+1][token_domain] (row-major; production
// token_domain == kVocab). Trees, sparse proposals, KV compaction and batch > 1 are not part of
// this engine. The sampling math is bit-for-bit the upstream contract: exact truncated target
// distributions, Leviathan et al. acceptance, residual correction, bonus draw.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchor,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_position,
                                                         const std::int32_t* current_extent,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int T = k + 1;
    int extent  = *current_extent;
    extent      = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(threadIdx.x); j < T; j += blockDim.x) {
        verify_ids[j] = j == 0 ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
        if (positions != nullptr) { positions[j] = *base_position + (j <= extent ? j : extent); }
    }
}

__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* length, std::int32_t* anchor,
                                std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                                std::int32_t* accepted, const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) { licensed_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { licensed_tokens[i] = drafts[i]; }
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count    = produced;
    *accepted          = accepted_count;
    *anchor            = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomicAdd(&config.token_counts[licensed_tokens[i]], 1);
        }
    }
}

// Exact-sampled adjustment, written exactly like the plain T=1 sampler (step_kernels.cu
// sample_kernel): a single fused subtraction so penalties cannot change p by association order.
__device__ __forceinline__ float spec_adjusted_logit_exact(float raw, int v,
                                                           const SamplingConfig& c,
                                                           const std::int32_t* overlay,
                                                           int overlay_len) {
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) { return raw; }
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) { ++cnt; }
    }
    float x = raw;
    if (cnt > 0) { x -= c.presence_penalty + c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

// Target-support normalization replicated from the plain T=1 sampler, bit for bit:
// normalize by z, min-p on normalized probabilities, top-p on the normalized cumulative, then
// renormalize the retained support. This makes the verifier's *support set* identical to the plain
// path's (a boundary token cannot be included/excluded differently by a rounding ulp), which is the
// "matched temp/top_k=20 support" contract. top_k is deliberately ignored: the plain sampler always
// ranks K=20.
__device__ inline void spec_normalize_support_matched(const SamplingConfig& cfg, const float* cand_val,
                                                      float* prob, int* n_support, int n) {
    if (threadIdx.x == 0) {
        const float inv_t = 1.0f / cfg.temperature;
        const float mx    = cand_val[0];
        float z           = 0.0f;
        for (int j = 0; j < n; ++j) {
            prob[j] = __expf((cand_val[j] - mx) * inv_t);
            z += prob[j];
        }
        float maxp = 0.0f;
        for (int j = 0; j < n; ++j) {
            prob[j] /= z;
            maxp = fmaxf(maxp, prob[j]);
        }
        int support = n;
        if (cfg.min_p > 0.0f) {
            while (support > 1 && prob[support - 1] < cfg.min_p * maxp) { --support; }
        }
        if (cfg.top_p < 1.0f) {
            float cum = 0.0f;
            int keep  = 1;
            for (int j = 0; j < support; ++j) {
                cum += prob[j];
                keep = j + 1;
                if (cum >= cfg.top_p) { break; }
            }
            support = keep;
        }
        float sum = 0.0f;
        for (int j = 0; j < support; ++j) { sum += prob[j]; }
        for (int j = 0; j < support; ++j) { prob[j] /= sum; }
        *n_support = support;
    }
    __syncthreads();
}

// Inverse-CDF over the retained support with the plain T=1 sampler's exact comparison: the
// probabilities were already divided by the retained sum in spec_normalize_support_matched, and the
// loop accumulates them exactly like sample_kernel (`acc += probs[j]/sum; if (u < acc)`). This makes
// a fully-accepted round's bonus token bit-identical to a plain decode at the same position.
__device__ __forceinline__ int spec_pick_bonus(const int* cand_idx, const float* prob, int n,
                                               float u) {
    float acc = 0.0f;
    int row   = cand_idx[n - 1];
    for (int j = 0; j < n; ++j) {
        acc += prob[j];
        if (u < acc) { return cand_idx[j]; }
    }
    return row;
}

// The exact stochastic verification walk. `exact` selects the matched plain-sampler RNG keys and the
// strict proposal contract:
//   * accept draft d with u < min(1, p(d)/q(d)), u = plain-uniform at the token's position;
//   * on rejection draw x ~ max(0, p - q) / Z over the retained target support (q = delta_d when the
//     draft is a fixed/point-mass proposal).
// The emitted marginal is exactly p: P(X=x) = min(p,q) + (1 - sum min(p,q)) * r(x) = p.
// p is the truncated top-20 target; q may be wider (up to kDraftSupport = 32) and may extend outside
// p's support. Proposals outside p are always rejected (p(d) = 0) and contribute no residual mass,
// so Z equals the rejection mass exactly.
__device__ __forceinline__ void speculative_accept_walk(
    const std::int32_t* drafts, std::int32_t extent, std::int32_t k, bool exact,
    const SamplingConfig& cfg, const SamplingWorkspace& workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind, std::int32_t L,
    unsigned long long rng_seed, bool use_seed, std::int32_t proposal_cap,
    bool validate_proposal, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted) {
    const bool coupled = draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
    const unsigned long long seed = use_seed ? rng_seed : cfg.seed;
    int a              = 0;
    int tstar          = 0;
    for (int i = 0; i <= extent; ++i) {
        const int n            = workspace.dist_support[i];
        const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
        const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
        if (i < extent) {
            const int d = drafts[i];
            float pd    = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (dist_idx[j] == d) {
                    pd = dist_prob[j];
                    break;
                }
            }
            // q(d) of the distribution the draft was drawn from; one-hot (q(d) = 1) for a fixed
            // draft, or when the legacy contract does not hold the draft. The exact path enforces
            // the matched-proposal contract (sorted, normalized, distinct, <= proposal cap) and
            // treats a violating or missing draft as a contract error: the draft is rejected so
            // the verifier can never emit a token from a q that was not the draw distribution.
            const DraftDistribution* q = nullptr;
            float qd                   = 1.0f;
            bool q_defined             = true;
            if (coupled) {
                const DraftDistribution& dd = draft_dist[i];
                if (dd.n == 0) {
                    // Explicit point mass: q = delta_d, q(d) = 1; the residual excludes d.
                    qd = 1.0f;
                } else {
                    const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                    if (exact && validate_proposal &&
                        !sampling_proposal_ok(dd, proposal_cap)) {
                        q_defined = false;
                    } else {
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                q  = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                        if (exact && q == nullptr) { q_defined = false; }
                    }
                }
            }
            const float u = exact
                                ? spec_uniform(seed, L + i, kSamplePurposeDecode)
                                : sampling_uniform(cfg.seed, L + i + 1,
                                                   kSamplePurposeSpeculativeAccept, 0u);
            if (q_defined && u * qd < pd) {
                a = i + 1;
                continue;
            }
            const float ur = exact
                                 ? spec_uniform(seed, L + i,
                                                kSamplePurposeSpeculativeCorrection)
                                 : sampling_uniform(cfg.seed, L + i + 1,
                                                    kSamplePurposeSpeculativeCorrection, 0u);
            tstar = q != nullptr
                        ? sampling_pick_residual(dist_idx, dist_prob, n, q->ids, q->probs,
                                                 q->n < kDraftSupport ? q->n : kDraftSupport, ur)
                        : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
            break;
        }
        // Bonus draw: same position/purpose as the plain sampler's draw for this token, so a full
        // acceptance samples p with exactly the plain path's key and CDF comparison.
        const float u =
            exact ? spec_uniform(seed, L + extent, kSamplePurposeDecode)
                  : sampling_uniform(cfg.seed, L + extent + 1,
                                     kSamplePurposeSpeculativeBonus, 0u);
        tstar = exact ? spec_pick_bonus(dist_idx, dist_prob, n, u)
                      : sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
    }
    speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                    licensed_count, accepted, cfg);
}

// Per (tile, column): threshold-filtered exact warp-bitonic top-`cap` (cap <= 20) over
// penalty-adjusted column logits.
__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const float* logits, const std::int32_t* drafts, const std::int32_t* current_extent,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, std::int32_t exact, std::int32_t target_support,
    SamplingWorkspace workspace, bool sibling) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    // A fixed-width tree supplies no dynamic extent. Its base position
    // can be zero and must never suppress either continuation column.
    int extent     = current_extent ? *current_extent : k;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    if (greedy && !penalties) { return; }
    if (tile == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cap =
        greedy ? 1
               : (exact ? min(target_support, token_domain) : sampling_candidate_cap(cfg, token_domain));
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    const int t_begin       = tile * tile_len;
    const int t_end         = min(token_domain, t_begin + tile_len);

    if (greedy) {
        __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
        unsigned long long best = 0ull;
        for (int v = t_begin + static_cast<int>(threadIdx.x); v < t_end; v += kSamplerBlock) {
            const float raw              = logits[base + v];
            const float adjusted         = sampling_adjusted_logit(raw, v, cfg, drafts, col);
            const unsigned long long key = sampling_sort_key(adjusted, v);
            if (key > best) best = key;
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, 0)] = best;
        }
        return;
    }

    unsigned long long top20 = 0ull;
    for (int chunk = t_begin + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < t_end) {
            const float raw = logits[base + v];
            const float adjusted =
                penalties ? (exact ? spec_adjusted_logit_exact(raw, v, cfg, drafts, sibling ? 1 : col)
                                   : sampling_adjusted_logit(raw, v, cfg, drafts, col))
                          : raw;
            key = sampling_sort_key(adjusted, v);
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

// One CTA per column merges all `num_tiles` (<= 64) tile top-20 lists via warp bitonic sort,
// normalizes the truncated target distribution, and the last column to finish runs sequential
// accept/commit.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t k,
    std::int32_t num_tiles, std::int32_t exact, std::int32_t target_support,
    std::uint64_t rng_seed, std::int32_t use_seed, std::int32_t proposal_cap,
    std::int32_t validate_proposal, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    int extent    = *current_extent;
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;

    if (greedy && !penalties) {
        if (tid == 0 && col == 0) {
            int a = 0;
            while (a < extent && target_tokens[a] == drafts[a]) { ++a; }
            speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                            licensed_tokens, licensed_count, accepted, cfg);
        }
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap =
        greedy ? 1
               : (exact ? min(target_support, token_domain) : sampling_candidate_cap(cfg, token_domain));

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
            cand_val[0] = sampling_key_float(best);
            cand_idx[0] = sampling_key_index(best);
        }
        __syncthreads();
    } else {
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += (kSamplerGroupBlock / 32)) {
            const unsigned long long cand =
                (lane < cap)
                    ? workspace.partial_keys[sampling_partial_offset(workspace, col, t, lane)]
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
                const unsigned long long cand =
                    (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
                merged = sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cap) {
                cand_val[lane] = sampling_key_float(merged);
                cand_idx[lane] = sampling_key_index(merged);
            }
        }
        __syncthreads();
    }

    if (greedy) {
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
            workspace.group_done[col]                        = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    if (exact) {
        spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
    } else {
        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    }

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            __threadfence();
            speculative_accept_walk(drafts, extent, k, exact != 0, cfg, workspace, draft_dist,
                                    draft_kind, *length, rng_seed, use_seed != 0, proposal_cap,
                                    validate_proposal != 0, length, anchor, licensed_tokens,
                                    licensed_count, accepted);
            *workspace.speculative_finalize_count = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_CM1_POLSKI_MALL: one-launch exact verifier.
//
// The deployed route is two launches per round: a 64-tile partial top-20 scan per logit column and
// a per-column finalize CTA that re-merges the tile lists, normalizes the truncated target, and
// lets the last column run the accept walk. That drains a ~5 wave grid and then re-launches a
// 1-CTA-per-column grid for a merge whose input is 5 KiB of partial keys.
//
// This kernel keeps every piece of the math (same warp-bitonic selection, same
// spec_normalize_support_matched, same walk) but closes the loop in place: each CTA writes its tile
// list, the last arriving CTA of that column performs the cross-tile merge and normalization, and
// the last column to finish runs the accept walk. Column state lives in module .bss (no allocation,
// graph-capture safe) and is reset by the CTA that consumes it, so a subsequent launch starts from
// zero. Logits are read as float4 (16 B per lane, 512 B per warp instruction) instead of scalar, so
// the 248K-wide scan issues a quarter of the memory instructions. Selection is order-insensitive and
// the tail is literally the shared helper code, so target tokens, licensed tokens and the emitted
// stream are identical to the two-launch route.
__device__ std::int32_t g_cm1_spec_arrive[kSamplerMaxColumns];
__device__ std::int32_t g_cm1_spec_done;

// Coherent read of a tile list that a *same-launch* finalizer consumes. The producing CTA fenced its
// store before bumping the arrival counter, so the value is in L2; reading it through a volatile view
// keeps the consumer from folding a stale line of its own cache into the target support.
__device__ __forceinline__ unsigned long long cm1_published_key(const unsigned long long* p) {
    return *reinterpret_cast<const volatile unsigned long long*>(p);
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_fused_kernel(
    const float* logits, const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extent, std::int32_t* length, std::int32_t* anchor,
    std::int32_t* licensed_tokens, std::int32_t* licensed_count, std::int32_t* accepted,
    const SamplingConfig* config, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t num_tiles, std::int32_t exact, std::int32_t target_support,
    std::uint64_t rng_seed, std::int32_t use_seed, std::int32_t proposal_cap,
    std::int32_t validate_proposal, SamplingWorkspace workspace,
    const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    int extent     = *current_extent;
    extent         = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = *config;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    if (greedy && !penalties) {
        // Same shortcut the deployed route takes: no logit scan at all, column 0 walks the head's
        // target tokens against the drafts. Kept verbatim so `target_tokens` stays authoritative.
        if (col == 0 && tid == 0) {
            int a = 0;
            while (a < extent && target_tokens[a] == drafts[a]) ++a;
            speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                            licensed_tokens, licensed_count, accepted, cfg);
        }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cap =
        greedy ? 1
               : (exact ? min(target_support, token_domain) : sampling_candidate_cap(cfg, token_domain));
    // Merge/store widths. A penalised greedy column only needs the max, so the tile list is written
    // one lane wide and merged with a plain block max; the sampled routes store the full cap.
    const int mw = greedy ? kSamplerCandidateCap : cap;
    const int sw = greedy ? 1 : cap;

    const float* row = logits + static_cast<std::int64_t>(col) * physical_rows;
    int tile_len     = (token_domain + num_tiles - 1) / num_tiles;
    tile_len         = (tile_len + 3) & ~3;  // every vector step starts 16 B aligned
    const int t_begin = tile * tile_len;
    const int t_end   = min(token_domain, t_begin + tile_len);
    const int span    = t_end > t_begin ? (t_end - t_begin) : 0;
    const int vfull   = t_begin + (((span & ~3) / 128) * 128);

    __shared__ unsigned long long sh[kSamplerBlock / 32][kSamplerCandidateCap];
    __shared__ unsigned long long red[kSamplerBlock / 32];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_final;

    // Scan this tile and reduce it to its own top-`mw` list.
    {
        unsigned long long top = 0ull;
        for (int v = t_begin + warp * 128; v + 128 <= vfull; v += kSamplerBlock * 4) {
            const int i      = v + lane * 4;
            const float4 raw = *reinterpret_cast<const float4*>(row + i);
            const float a0 = penalties ? (exact ? spec_adjusted_logit_exact(raw.x, i + 0, cfg, drafts, col)
                                                : sampling_adjusted_logit(raw.x, i + 0, cfg, drafts, col))
                                       : raw.x;
            const float a1 = penalties ? (exact ? spec_adjusted_logit_exact(raw.y, i + 1, cfg, drafts, col)
                                                : sampling_adjusted_logit(raw.y, i + 1, cfg, drafts, col))
                                       : raw.y;
            const float a2 = penalties ? (exact ? spec_adjusted_logit_exact(raw.z, i + 2, cfg, drafts, col)
                                                : sampling_adjusted_logit(raw.z, i + 2, cfg, drafts, col))
                                       : raw.z;
            const float a3 = penalties ? (exact ? spec_adjusted_logit_exact(raw.w, i + 3, cfg, drafts, col)
                                                : sampling_adjusted_logit(raw.w, i + 3, cfg, drafts, col))
                                       : raw.w;
            top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a0, i + 0), mw, lane);
            top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a1, i + 1), mw, lane);
            top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a2, i + 2), mw, lane);
            top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a3, i + 3), mw, lane);
        }
        for (int chunk = vfull + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
            const int i            = chunk + lane;
            unsigned long long key = 0ull;
            if (i < t_end) {
                const float raw = row[i];
                const float adj =
                    penalties ? (exact ? spec_adjusted_logit_exact(raw, i, cfg, drafts, col)
                                       : sampling_adjusted_logit(raw, i, cfg, drafts, col))
                              : raw;
                key = sampling_sort_key(adj, i);
            }
            top = sampling_warp_merge_top20_from32(top, key, mw, lane);
        }
        if (lane < kSamplerCandidateCap) sh[warp][lane] = top;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
            for (int w = 1; w < kSamplerBlock / 32; ++w) {
                const unsigned long long cand =
                    (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
                merged = sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < sw) {
                workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
            }
        }
    }

    // Every CTA of the launch arrives exactly once (empty tail tiles included), so the column
    // counter always reaches num_tiles and no column is ever left un-finalized.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_final = (atomicAdd(&g_cm1_spec_arrive[col], 1) == num_tiles - 1) ? 1 : 0;
    }
    __syncthreads();
    if (is_final == 0) { return; }
    __threadfence();  // acquire side of the tile-list handoff

    if (greedy) {
        unsigned long long best =
            (tid < num_tiles) ? cm1_published_key(workspace.partial_keys +
                                                  sampling_partial_offset(workspace, col, tid, 0))
                              : 0ull;
        best = sampling_block_max_key(best, red);
        if (tid == 0) {
            workspace.dist_idx[sampling_dist_offset(col, 0)] = sampling_key_index(best);
            workspace.dist_support[col]                      = 1;
            g_cm1_spec_arrive[col]                           = 0;
            __threadfence();
            const int done_cols = atomicAdd(&g_cm1_spec_done, 1) + 1;
            if (done_cols == extent + 1) {
                __threadfence();
                int a     = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                g_cm1_spec_done = 0;
            }
        }
        return;
    }

    unsigned long long top20 = 0ull;
    for (int t = warp; t < num_tiles; t += kSamplerBlock / 32) {
        const unsigned long long cand =
            (lane < cap)
                ? cm1_published_key(workspace.partial_keys +
                                    sampling_partial_offset(workspace, col, t, lane))
                : 0ull;
        top20 = sampling_warp_merge_top20(top20, cand, lane);
    }
    if (lane < kSamplerCandidateCap) sh[warp][lane] = top20;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        }
    }
    __syncthreads();
    if (exact) {
        spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
    } else {
        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    }
    if (tid != 0) { return; }
    workspace.dist_support[col] = n_support;
    for (int j = 0; j < n_support; ++j) {
        const int off            = sampling_dist_offset(col, j);
        workspace.dist_idx[off]  = cand_idx[j];
        workspace.dist_prob[off] = prob[j];
    }
    g_cm1_spec_arrive[col] = 0;
    __threadfence();
    const int done_cols = atomicAdd(&g_cm1_spec_done, 1) + 1;
    if (done_cols == extent + 1) {
        __threadfence();
        speculative_accept_walk(drafts, extent, k, exact != 0, cfg, workspace, draft_dist,
                                draft_kind, *length, rng_seed, use_seed != 0, proposal_cap,
                                validate_proposal != 0, length, anchor, licensed_tokens,
                                licensed_count, accepted);
        g_cm1_spec_done = 0;
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and k in [1, 15]");
    }
}

// QWR_SPEC_SAMPLED=1 arms the exact sampled verifier for every speculative_accept() call. It is read
// per call (not cached) so a graph capture sees a stable value and tests can flip it between calls.
bool spec_sampled_enabled() {
    const char* env = std::getenv("QWR_SPEC_SAMPLED");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

// QWR_W12_CM1_POLSKI_MALL=1 (or the squad-wide QWR_W12_CITADEL_MTP=1) arms the one-launch verifier.
// Cached once: the value must be stable inside a HIP-graph capture.
bool cm1_mall_enabled() {
    static const bool on = [] {
        const char* a   = std::getenv("QWR_W12_CM1_POLSKI_MALL");
        const char* b   = std::getenv("QWR_W12_CITADEL_MTP");
        const bool on_a = a != nullptr && std::atoi(a) != 0;
        const bool on_b = b != nullptr && std::atoi(b) != 0;
        return on_a || on_b;
    }();
    return on;
}

// QWR_W12_OV2_SAMPLER_FAST=1: opt the *exact sampled* round into the one-launch verifier as well.
// The measured win of the one-launch form (a launch removed from every round) is already available
// for the greedy route, where column 0 never scans and the accept walk is pure target comparison, so
// the sampled route stays on the deployed two-launch pipeline unless this flag asks for the fused
// form. Like the route flag, the value is cached once so graph capture sees a stable decision.
bool cm1_sampler_fast_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_W12_OV2_SAMPLER_FAST");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       hipStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    speculative_prepare_verify_inputs_kernel<<<1, 32, 0, stream>>>(
        anchor, drafts, base_position, current_extent, verify_ids, positions, k);
    QWR_HIP_CHECK(hipGetLastError());
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        hipStream_t stream, const DraftDistribution* draft_dist,
                        const std::int32_t* draft_kind, const SpeculativeSamplingOptions* options) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols              = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const bool exact = options != nullptr ? options->sampled != 0 : spec_sampled_enabled();
    std::int32_t target_support = kSpecTargetSupport;
    std::int32_t proposal_cap   = kSpecProposalSupport;
    std::int32_t validate_q     = 1;
    std::uint64_t rng_seed      = 0;
    std::int32_t use_seed       = 0;
    if (exact && options != nullptr) {
        if (options->target_support < 1 || options->target_support > kSpecTargetSupport) {
            throw std::invalid_argument(
                "speculative_accept: target_support must be in [1, kSpecTargetSupport]");
        }
        if (options->proposal_support < 1 ||
            options->proposal_support > kSpecProposalSupport) {
            throw std::invalid_argument(
                "speculative_accept: proposal_support must be in [1, kSpecProposalSupport]");
        }
        target_support = options->target_support;
        proposal_cap   = options->proposal_support;
        validate_q     = options->validate_proposal != 0 ? 1 : 0;
        use_seed       = options->use_seed != 0 ? 1 : 0;
        rng_seed       = options->seed;
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(cols));
    // QWR_W12_CM1_POLSKI_MALL: fold the tile scan, the per-column merge, the exact target
    // normalization and the accept walk into one launch (see the fused kernel). The float4 scan
    // needs a 16 B-aligned row base and a row width that is a multiple of four, so anything else
    // keeps the two-launch route.
    //
    // Route split (exactness first): the one-launch form hands the per-tile lists from the scanning
    // CTAs to a *same-launch* finalizing CTA, which is only free of ordering dependence when there is
    // nothing to hand off. That is exactly the greedy round, where no column scans at all and column 0
    // compares the head's target tokens against the drafts - so greedy keeps the single launch (and
    // the measured -0.43 ms/rd) unconditionally. An exact sampled round does hand off real tile
    // lists; it therefore stays on the deployed scan+finalize pair - a kernel boundary between
    // producer and consumer, hence bit-identical by construction - unless QWR_W12_OV2_SAMPLER_FAST=1
    // explicitly asks for the fused form.
    if (cm1_mall_enabled() && (exact == 0 || cm1_sampler_fast_enabled()) &&
        (token_domain % 4) == 0 && (reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0u) {
        speculative_sampling_fused_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
            logits, target_tokens, drafts, current_extent, length, anchor, licensed_tokens,
            licensed_count, accepted, config, token_domain, token_domain, k, num_tiles,
            exact ? 1 : 0, target_support, rng_seed, use_seed, proposal_cap, validate_q, scratch,
            draft_dist, draft_kind);
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    // `logits` is [k+1][token_domain] row-major for this API: the caller may pass a compact
    // token_domain-wide matrix (tests do), and production passes token_domain == dims::kVocab so
    // the physical row width is unchanged there. Striding by dims::kVocab unconditionally made
    // every column past the first read outside a compact buffer.
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        logits, drafts, current_extent, config, token_domain, token_domain, k, num_tiles,
        exact ? 1 : 0, target_support, scratch, false);
    QWR_HIP_CHECK(hipGetLastError());
    const dim3 final_grid(1u, static_cast<unsigned int>(cols));
    speculative_sampling_group_finalize_kernel<<<final_grid, kSamplerGroupBlock, 0, stream>>>(
        target_tokens, drafts, current_extent, length, anchor, licensed_tokens, licensed_count,
        accepted, config, token_domain, k, num_tiles, exact ? 1 : 0, target_support, rng_seed,
        use_seed, proposal_cap, validate_q, scratch, draft_dist, draft_kind);
    QWR_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------------------------
// QWR_MTP_TREE4: exact acceptance for the 4-wide two-branch tree.
//
// Residual pick over one support: r(x) = max(0, p(x) - q(x)); a zero residual returns `fallback`
// (the caller must not reach that branch when the residual is empty).
__device__ __forceinline__ int tree4_pick_residual(const int* idx, const float* p, const float* q,
                                                   int n, float u, int fallback) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float d = p[j] - q[j];
        if (d > 0.0f) mass += d;
    }
    if (!(mass > 0.0f)) return fallback;
    const float goal = u * mass;
    float acc        = 0.0f;
    int pick         = fallback;
    for (int j = 0; j < n; ++j) {
        const float d = p[j] - q[j];
        if (!(d > 0.0f)) continue;
        acc += d;
        pick = idx[j];
        if (goal < acc) return pick;
    }
    return pick;
}

// One CTA: merge the four columns' tile lists (the same warp bitonic merge the deployed per-column
// finalize runs), normalize the four matched target supports p0..p3, then walk the tree. Nothing is
// handed between CTAs, so the supports and the walk are ordering-free.
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_tree4_finalize_kernel(
    const std::int32_t* drafts, const std::int32_t* base_position, std::int32_t* length,
    std::int32_t* anchor, std::int32_t* licensed_tokens, std::int32_t* licensed_count,
    std::int32_t* accepted, std::int32_t* branch_mode, const SamplingConfig* config,
    std::int32_t cols, std::int32_t num_tiles, std::int32_t cap, std::uint64_t rng_seed,
    std::int32_t use_seed, SamplingWorkspace workspace, const DraftDistribution* qpair,
    bool pair_enabled, bool wildcard) {
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig cfg = *config;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    __shared__ float sh_prob[4][kSamplerCandidateCap];
    __shared__ int sh_idx[4][kSamplerCandidateCap];
    __shared__ int sh_n[4];

    for (int col = 0; col < cols; ++col) {
        __syncthreads();
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += kSamplerGroupBlock / 32) {
            const unsigned long long cand =
                (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t,
                                                                            lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, lane);
        }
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
        if (tid == 0) {
            spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
            const int n = n_support < kSamplerCandidateCap ? n_support : kSamplerCandidateCap;
            sh_n[col]   = n;
            for (int j = 0; j < n; ++j) {
                sh_idx[col][j]  = cand_idx[j];
                sh_prob[col][j] = prob[j];
            }
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const int L                   = *base_position;
    const unsigned long long seed = use_seed != 0 ? rng_seed : cfg.seed;
    const int da                  = drafts[0];  // slot 1: d0_a
    const int d1                  = drafts[1];  // slot 2: d1_a
    const int db                  = drafts[2];  // slot 3: d0_b

    auto p_at = [&](int col, int id) {
        const int n = sh_n[col];
        for (int j = 0; j < n; ++j) {
            if (sh_idx[col][j] == id) return sh_prob[col][j];
        }
        return 0.0f;
    };
    auto q_at = [&](const DraftDistribution& q, int qn, int id) {
        for (int j = 0; j < qn; ++j) {
            if (q.ids[j] == id) return q.probs[j];
        }
        return 0.0f;
    };
    auto q_ok = [&](const DraftDistribution& q, int qn) {
        if (q.n < 1 || qn < 1) return false;
        float s = 0.0f;
        for (int j = 0; j < qn; ++j) {
            if (!(q.probs[j] > 0.0f)) return false;
            s += q.probs[j];
        }
        return s > 1.0f - 2.0e-4f && s < 1.0f + 2.0e-4f;
    };

    const DraftDistribution& q0 = qpair[0];
    const int q0n               = q0.n < kDraftSupport ? q0.n : kDraftSupport;
    const float qa              = q_at(q0, q0n, da);
    const bool q0_valid         = q_ok(q0, q0n) && qa > 0.0f;

    int a      = 0;
    int branch = 0;
    int term   = 0;
    if (q0_valid) {
        const float pa = p_at(0, da);
        const float u0 = spec_uniform(seed, L, kSamplePurposeDecode);
        // Two deterministic guesses. Draw from the full target exactly once,
        // then route to a precomputed child only on an actual match.
        const bool pair = pair_enabled && q0.n == 1 && q0.probs[1] == -1.f &&
                          db == q0.ids[1];
        const int root = pair ? spec_pick_bonus(sh_idx[0], sh_prob[0], sh_n[0], u0) : -1;
        if (pair ? root == da : u0 * qa < pa) {
            // Branch A: d0_a accepted, continue the chain from p1/q1 exactly like the 3-wide walk.
            const DraftDistribution& q1 = qpair[1];
            const int q1n               = q1.n < kDraftSupport ? q1.n : kDraftSupport;
            const float q1d             = q_at(q1, q1n, d1);
            const float p1d             = p_at(1, d1);
            const bool ok1              = q_ok(q1, q1n) && q1d > 0.0f;
            if (ok1 && spec_uniform(seed, L + 1, kSamplePurposeDecode) * q1d < p1d) {
                a    = 2;
                term = spec_pick_bonus(sh_idx[2], sh_prob[2], sh_n[2],
                                       spec_uniform(seed, L + 2, kSamplePurposeDecode));
            } else {
                a               = 1;
                const int n1    = sh_n[1];
                float qx[kSamplerCandidateCap];
                const float ur1 =
                    spec_uniform(seed, L + 1, kSamplePurposeSpeculativeCorrection);
                if (!ok1) {
                    term = sampling_pick_from_support(sh_idx[1], sh_prob[1], n1, d1, ur1);
                } else {
                    for (int j = 0; j < n1; ++j) qx[j] = q_at(q1, q1n, sh_idx[1][j]);
                    term = tree4_pick_residual(sh_idx[1], sh_prob[1], qx, n1, ur1,
                                               sh_idx[1][n1 - 1]);
                }
            }
        } else if (pair) {
            term = root;
            if (root == db) {
                a = 1;
                branch = 1;
                term = spec_pick_bonus(sh_idx[3], sh_prob[3], sh_n[3],
                                       spec_uniform(seed, L + 1, kSamplePurposeDecode));
            }
        } else {
            // Branch B: conditional first-token target p0' = norm(max(0, p0 - q0)). The default
            // sibling proposal is q0'(x) = q0(x)/(1 - q0(d0_a)) over x != d0_a; QWR_W18_WILDCARD
            // consumes the exported q_s = qpair[2] (the exact flattened-tail distribution d0_b was
            // drawn from) and applies the same exact residual correction against p0'.
            const int n0    = sh_n[0];
            const float qb  = q_at(q0, q0n, db);
            const float inv = 1.0f - qa;
            float p0p[kSamplerCandidateCap];
            float q0p[kSamplerCandidateCap];
            float z = 0.0f;
            for (int j = 0; j < n0; ++j) {
                const float d = sh_prob[0][j] - q_at(q0, q0n, sh_idx[0][j]);
                p0p[j]        = d > 0.0f ? d : 0.0f;
                z += p0p[j];
            }
            if (z > 0.0f) {
                for (int j = 0; j < n0; ++j) p0p[j] /= z;
            }
            float pb = 0.0f;
            if (z > 0.0f) {
                for (int j = 0; j < n0; ++j) {
                    if (sh_idx[0][j] == db) pb = p0p[j];
                }
            }
            float qb_prop = 0.0f;
            if (wildcard) {
                const DraftDistribution& qs = qpair[2];
                const int qsn               = qs.n < kDraftSupport ? qs.n : kDraftSupport;
                if (q_ok(qs, qsn)) {
                    for (int j = 0; j < n0; ++j) q0p[j] = q_at(qs, qsn, sh_idx[0][j]);
                    qb_prop = q_at(qs, qsn, db);
                } else {
                    for (int j = 0; j < n0; ++j) q0p[j] = 0.0f;
                }
            } else {
                for (int j = 0; j < n0; ++j) {
                    q0p[j] = (inv > 0.0f && sh_idx[0][j] != da)
                                 ? q_at(q0, q0n, sh_idx[0][j]) / inv
                                 : 0.0f;
                }
                qb_prop = (inv > 0.0f && db != da) ? qb / inv : 0.0f;
            }
            const float u2 = spec_uniform(seed, L, kSamplePurposeSpeculativeAccept);
            if (z > 0.0f && qb_prop > 0.0f && u2 * qb_prop < pb) {
                a      = 1;
                branch = 1;
                term   = spec_pick_bonus(sh_idx[3], sh_prob[3], sh_n[3],
                                         spec_uniform(seed, L + 1, kSamplePurposeDecode));
            } else {
                a    = 0;
                term = tree4_pick_residual(sh_idx[0], p0p, q0p, n0,
                                           spec_uniform(seed, L,
                                                        kSamplePurposeSpeculativeCorrection),
                                           sh_idx[0][n0 - 1]);
            }
        }
    } else {
        // No usable proposal: the deployed fallback (reject, residual draw from p0 excluding d0_a).
        term = sampling_pick_from_support(sh_idx[0], sh_prob[0], sh_n[0], da,
                                          spec_uniform(seed, L,
                                                       kSamplePurposeSpeculativeCorrection));
    }

    for (int i = 0; i < 4; ++i) licensed_tokens[i] = 0;
    if (branch != 0) {
        licensed_tokens[0] = db;
        licensed_tokens[1] = term;
    } else {
        for (int i = 0; i < a; ++i) licensed_tokens[i] = drafts[i];
        licensed_tokens[a] = term;
    }
    const int produced = a + 1;
    *licensed_count    = produced;
    *accepted          = a;
    *anchor            = term;
    *length += produced;
    *branch_mode = branch;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
        }
    }
}

// QWR_SUP7_TREE4_FAST=1 (default OFF): single-launch float4 16 B coalesced partial top-20 scan
// across all 4 tree columns (grid(64, 4)), eliminating the second launch and 4x LSU traffic across
// 4.0 MB of verify logits. Column 3 is the branch-B bonus target after d0_b: its pending history
// overlay is exactly [d0_b] (drafts[2]), not [d0_a, d1_a, d0_b].
__launch_bounds__(kSamplerBlock) __global__ void speculative_tree4_partial_f4_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ drafts,
    const SamplingConfig* __restrict__ config, std::int32_t token_domain, std::int32_t num_tiles,
    std::int32_t target_support, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SamplingConfig cfg = *config;
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = min(target_support, token_domain);
    // Columns 0..2 are the sequential chain columns (overlay drafts[0..col-1]). The logical
    // prefix of p3 (branch B's bonus after d0_b) contains exactly the sibling d0_b = drafts[2].
    const int overlay_col    = (col == 3) ? 1 : col;
    if (col == 3) drafts += 2;

    const float* row  = logits + static_cast<std::int64_t>(col) * token_domain;
    int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    tile_len          = (tile_len + 3) & ~3;
    const int t_begin = tile * tile_len;
    const int t_end   = min(token_domain, t_begin + tile_len);
    const int span    = t_end > t_begin ? (t_end - t_begin) : 0;
    const int vfull   = t_begin + (((span & ~3) / 128) * 128);

    __shared__ unsigned long long sh[kSamplerBlock / 32][kSamplerCandidateCap];
    unsigned long long top = 0ull;
    for (int v = t_begin + warp * 128; v + 128 <= vfull; v += kSamplerBlock * 4) {
        const int i      = v + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row + i);
        const float a0   = penalties ? spec_adjusted_logit_exact(raw.x, i + 0, cfg, drafts, overlay_col) : raw.x;
        const float a1   = penalties ? spec_adjusted_logit_exact(raw.y, i + 1, cfg, drafts, overlay_col) : raw.y;
        const float a2   = penalties ? spec_adjusted_logit_exact(raw.z, i + 2, cfg, drafts, overlay_col) : raw.z;
        const float a3   = penalties ? spec_adjusted_logit_exact(raw.w, i + 3, cfg, drafts, overlay_col) : raw.w;
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a0, i + 0), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a1, i + 1), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a2, i + 2), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a3, i + 3), cap, lane);
    }
    for (int chunk = vfull + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int i            = chunk + lane;
        unsigned long long key = 0ull;
        if (i < t_end) {
            const float raw = row[i];
            const float adj = penalties ? spec_adjusted_logit_exact(raw, i, cfg, drafts, overlay_col) : raw;
            key             = sampling_sort_key(adj, i);
        }
        top = sampling_warp_merge_top20_from32(top, key, cap, lane);
    }
    if (lane < kSamplerCandidateCap) sh[warp][lane] = top;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

namespace {
void speculative_accept_tree4_impl(const float* logits, const std::int32_t* drafts,
                                   const std::int32_t* base_position, std::int32_t token_domain,
                                   const SamplingConfig* config, std::int32_t* length,
                                   std::int32_t* anchor, std::int32_t* licensed_tokens,
                                   std::int32_t* licensed_count, std::int32_t* accepted,
                                   std::int32_t* branch_mode, void* workspace,
                                   std::size_t workspace_bytes, hipStream_t stream,
                                   const DraftDistribution* qpair,
                                   const SpeculativeSamplingOptions* options, bool wildcard) {
    if (drafts == nullptr || qpair == nullptr || workspace == nullptr) {
        throw std::invalid_argument("speculative_accept_tree4: null argument");
    }
    constexpr std::int32_t kCols = 4;
    if (!sampler_route_ok(token_domain, kCols)) {
        throw std::invalid_argument("speculative_accept_tree4: token domain out of range");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, kCols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept_tree4: workspace too small");
    }
    std::int32_t target_support = kSpecTargetSupport;
    std::uint64_t rng_seed      = 0;
    std::int32_t use_seed       = 0;
    if (options != nullptr) {
        if (options->target_support < 1 || options->target_support > kSpecTargetSupport) {
            throw std::invalid_argument(
                "speculative_accept_tree4: target_support must be in [1, kSpecTargetSupport]");
        }
        target_support = options->target_support;
        use_seed       = options->use_seed != 0 ? 1 : 0;
        rng_seed       = options->seed;
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const std::int32_t cap            = target_support < token_domain ? target_support : token_domain;
    // Columns 0..2 are the sequential prefix of the tree (p0, p1, p2) and carry the round-local
    // penalty overlay drafts[0..col-1] exactly like the chain. Column 3 (p3, the branch-B bonus) is
    // the target *after* d0_b: its round-local pending history is exactly [d0_b] (drafts[2]), so
    // the slow path's second launch scans it with sibling=true (overlay length 1) using a drafts
    // pointer shifted to d0_b and a fixed-width extent so p0 < 3 never suppresses columns 1..2.
    static const bool tree4_fast = [] {
        const char* v = std::getenv("QWR_SUP7_TREE4_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const bool pair_enabled = [] {
        const char* v = std::getenv("QWR_ASTRA_PAIR");
        return v && std::atoi(v) == 1;
    }();
    if (tree4_fast && (token_domain % 4) == 0 &&
        (reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0u) {
        speculative_tree4_partial_f4_kernel<<<dim3(static_cast<unsigned int>(num_tiles), 4u),
                                              kSamplerBlock, 0, stream>>>(
            logits, drafts, config, token_domain, num_tiles, target_support, scratch);
        QWR_HIP_CHECK(hipGetLastError());
    } else {
        const dim3 grid3(static_cast<unsigned int>(num_tiles), 3u);
        speculative_sampling_partial_topk_kernel<<<grid3, kSamplerBlock, 0, stream>>>(
            logits, drafts, nullptr, config, token_domain, token_domain, 3, num_tiles, 1,
            target_support, scratch, false);
        QWR_HIP_CHECK(hipGetLastError());
        SamplingWorkspace scratch3 = scratch;
        scratch3.partial_keys +=
            std::size_t(3) * kSamplerCandidateCap * static_cast<std::size_t>(scratch.partial_stride);
        speculative_sampling_partial_topk_kernel<<<dim3(static_cast<unsigned int>(num_tiles), 1u),
                                                   kSamplerBlock, 0, stream>>>(
            logits + std::size_t(3) * std::size_t(token_domain), drafts + 2, nullptr, config,
            token_domain, token_domain, 3, num_tiles, 1, target_support, scratch3, true);
        QWR_HIP_CHECK(hipGetLastError());
    }
    speculative_tree4_finalize_kernel<<<1, kSamplerGroupBlock, 0, stream>>>(
        drafts, base_position, length, anchor, licensed_tokens, licensed_count, accepted,
        branch_mode, config, kCols, num_tiles, cap, rng_seed, use_seed, scratch, qpair, pair_enabled,
        wildcard);
    QWR_HIP_CHECK(hipGetLastError());
}
}  // namespace

void speculative_accept_tree4(const float* logits, const std::int32_t* drafts,
                              const std::int32_t* base_position, std::int32_t token_domain,
                              const SamplingConfig* config, std::int32_t* length,
                              std::int32_t* anchor, std::int32_t* licensed_tokens,
                              std::int32_t* licensed_count, std::int32_t* accepted,
                              std::int32_t* branch_mode, void* workspace,
                              std::size_t workspace_bytes, hipStream_t stream,
                              const DraftDistribution* qpair,
                              const SpeculativeSamplingOptions* options) {
    speculative_accept_tree4_impl(logits, drafts, base_position, token_domain, config, length,
                                  anchor, licensed_tokens, licensed_count, accepted, branch_mode,
                                  workspace, workspace_bytes, stream, qpair, options, false);
}

void speculative_accept_tree4_w18(const float* logits, const std::int32_t* drafts,
                                  const std::int32_t* base_position, std::int32_t token_domain,
                                  const SamplingConfig* config, std::int32_t* length,
                                  std::int32_t* anchor, std::int32_t* licensed_tokens,
                                  std::int32_t* licensed_count, std::int32_t* accepted,
                                  std::int32_t* branch_mode, void* workspace,
                                  std::size_t workspace_bytes, hipStream_t stream,
                                  const DraftDistribution* qpair,
                                  const SpeculativeSamplingOptions* options) {
    speculative_accept_tree4_impl(logits, drafts, base_position, token_domain, config, length,
                                  anchor, licensed_tokens, licensed_count, accepted, branch_mode,
                                  workspace, workspace_bytes, stream, qpair, options, true);
}

// ---------------------------------------------------------------------------------------------
// QWR_MTP_TREE6 (default OFF): exact acceptance for the 6-wide depth-3 + 3-root-sibling tree.
// Slots: [0=anchor(p0), 1=d0_a(p0+1), 2=d1_a(p0+2), 3=d2_a(p0+3), 4=d0_b(p0+1), 5=d0_c(p0+1)].
// drafts = [d0_a, d1_a, d2_a, d0_b, d0_c], qpair = [q0, q1, q2].
// Exact lossless T=1.0 marginal via 3-step cascading residual rejection sampling at root + 3-step chain.
namespace {

__launch_bounds__(kSamplerBlock) __global__ void speculative_tree6_partial_f4_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ drafts,
    const SamplingConfig* __restrict__ config, std::int32_t token_domain, std::int32_t num_tiles,
    std::int32_t target_support, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SamplingConfig cfg = *config;
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = min(target_support, token_domain);
    const std::int32_t* ov_ptr = (col == 4) ? (drafts + 3) : ((col == 5) ? (drafts + 4) : drafts);
    const int ov_len           = (col >= 4) ? 1 : col;

    const float* row  = logits + static_cast<std::int64_t>(col) * token_domain;
    int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    tile_len          = (tile_len + 3) & ~3;
    const int t_begin = tile * tile_len;
    const int t_end   = min(token_domain, t_begin + tile_len);
    const int span    = t_end > t_begin ? (t_end - t_begin) : 0;
    const int vfull   = t_begin + (((span & ~3) / 128) * 128);

    __shared__ unsigned long long sh[kSamplerBlock / 32][kSamplerCandidateCap];
    unsigned long long top = 0ull;
    for (int v = t_begin + warp * 128; v + 128 <= vfull; v += kSamplerBlock * 4) {
        const int i      = v + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row + i);
        const float a0   = penalties ? spec_adjusted_logit_exact(raw.x, i + 0, cfg, ov_ptr, ov_len) : raw.x;
        const float a1   = penalties ? spec_adjusted_logit_exact(raw.y, i + 1, cfg, ov_ptr, ov_len) : raw.y;
        const float a2   = penalties ? spec_adjusted_logit_exact(raw.z, i + 2, cfg, ov_ptr, ov_len) : raw.z;
        const float a3   = penalties ? spec_adjusted_logit_exact(raw.w, i + 3, cfg, ov_ptr, ov_len) : raw.w;
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a0, i + 0), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a1, i + 1), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a2, i + 2), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a3, i + 3), cap, lane);
    }
    for (int chunk = vfull + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int i            = chunk + lane;
        unsigned long long key = 0ull;
        if (i < t_end) {
            const float raw = row[i];
            const float adj = penalties ? spec_adjusted_logit_exact(raw, i, cfg, ov_ptr, ov_len) : raw;
            key             = sampling_sort_key(adj, i);
        }
        top = sampling_warp_merge_top20_from32(top, key, cap, lane);
    }
    if (lane < kSamplerCandidateCap) sh[warp][lane] = top;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_tree6_finalize_kernel(
    const std::int32_t* drafts, const std::int32_t* base_position, std::int32_t* length,
    std::int32_t* anchor, std::int32_t* licensed_tokens, std::int32_t* licensed_count,
    std::int32_t* accepted, std::int32_t* branch_mode, const SamplingConfig* config,
    std::int32_t num_tiles, std::int32_t cap, std::uint64_t rng_seed,
    std::int32_t use_seed, SamplingWorkspace workspace, const DraftDistribution* qpair,
    bool triple_enabled) {
    constexpr int kCols      = 6;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig cfg = *config;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    __shared__ float sh_prob[kCols][kSamplerCandidateCap];
    __shared__ int sh_idx[kCols][kSamplerCandidateCap];
    __shared__ int sh_n[kCols];

    for (int col = 0; col < kCols; ++col) {
        __syncthreads();
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += kSamplerGroupBlock / 32) {
            const unsigned long long cand =
                (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t,
                                                                            lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, lane);
        }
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
        if (tid == 0) {
            spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
            const int n = n_support < kSamplerCandidateCap ? n_support : kSamplerCandidateCap;
            sh_n[col]   = n;
            for (int j = 0; j < n; ++j) {
                sh_idx[col][j]  = cand_idx[j];
                sh_prob[col][j] = prob[j];
            }
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const int L                   = *base_position;
    const unsigned long long seed = use_seed != 0 ? rng_seed : cfg.seed;
    const int da                  = drafts[0];  // slot 1: d0_a
    const int d1                  = drafts[1];  // slot 2: d1_a
    const int d2                  = drafts[2];  // slot 3: d2_a
    const int db                  = drafts[3];  // slot 4: d0_b
    const int dc                  = drafts[4];  // slot 5: d0_c

    auto p_at = [&](int col, int id) {
        const int n = sh_n[col];
        for (int j = 0; j < n; ++j) {
            if (sh_idx[col][j] == id) return sh_prob[col][j];
        }
        return 0.0f;
    };
    auto q_at = [&](const DraftDistribution& q, int qn, int id) {
        for (int j = 0; j < qn; ++j) {
            if (q.ids[j] == id) return q.probs[j];
        }
        return 0.0f;
    };
    auto q_ok = [&](const DraftDistribution& q, int qn) {
        if (q.n < 1 || qn < 1) return false;
        float s = 0.0f;
        for (int j = 0; j < qn; ++j) {
            if (!(q.probs[j] > 0.0f)) return false;
            s += q.probs[j];
        }
        return s > 1.0f - 2.0e-4f && s < 1.0f + 2.0e-4f;
    };

    const DraftDistribution& q0 = qpair[0];
    const int q0n               = q0.n < kDraftSupport ? q0.n : kDraftSupport;
    const float qa              = q_at(q0, q0n, da);
    const bool q0_valid         = q_ok(q0, q0n) && qa > 0.0f;

    int a      = 0;
    int branch = 0;
    int term   = 0;
    if (q0_valid) {
        const float pa = p_at(0, da);
        const float u0 = spec_uniform(seed, L, kSamplePurposeDecode);
        const bool triple = triple_enabled && q0.n == 1 && q0.probs[1] == -1.f &&
                            q0.probs[2] == -1.f && db == q0.ids[1] && dc == q0.ids[2];
        const int root = triple ? spec_pick_bonus(sh_idx[0], sh_prob[0], sh_n[0], u0) : -1;
        if (triple ? root == da : u0 * qa < pa) {
            // Branch A: d0_a accepted -> chain d1_a -> d2_a -> bonus from p3 (up to 4 tokens).
            const DraftDistribution& q1 = qpair[1];
            const int q1n               = q1.n < kDraftSupport ? q1.n : kDraftSupport;
            const float q1d             = q_at(q1, q1n, d1);
            const float p1d             = p_at(1, d1);
            const bool ok1              = q_ok(q1, q1n) && q1d > 0.0f;
            if (ok1 && spec_uniform(seed, L + 1, kSamplePurposeDecode) * q1d < p1d) {
                const DraftDistribution& q2 = qpair[2];
                const int q2n               = q2.n < kDraftSupport ? q2.n : kDraftSupport;
                const float q2d             = q_at(q2, q2n, d2);
                const float p2d             = p_at(2, d2);
                const bool ok2              = q_ok(q2, q2n) && q2d > 0.0f;
                if (ok2 && spec_uniform(seed, L + 2, kSamplePurposeDecode) * q2d < p2d) {
                    a    = 3;
                    term = spec_pick_bonus(sh_idx[3], sh_prob[3], sh_n[3],
                                           spec_uniform(seed, L + 3, kSamplePurposeDecode));
                } else {
                    a            = 2;
                    const int n2 = sh_n[2];
                    float qx[kSamplerCandidateCap];
                    const float ur2 =
                        spec_uniform(seed, L + 2, kSamplePurposeSpeculativeCorrection);
                    if (!ok2) {
                        term = sampling_pick_from_support(sh_idx[2], sh_prob[2], n2, d2, ur2);
                    } else {
                        for (int j = 0; j < n2; ++j) qx[j] = q_at(q2, q2n, sh_idx[2][j]);
                        term = tree4_pick_residual(sh_idx[2], sh_prob[2], qx, n2, ur2,
                                                   sh_idx[2][n2 - 1]);
                    }
                }
            } else {
                a            = 1;
                const int n1 = sh_n[1];
                float qx[kSamplerCandidateCap];
                const float ur1 =
                    spec_uniform(seed, L + 1, kSamplePurposeSpeculativeCorrection);
                if (!ok1) {
                    term = sampling_pick_from_support(sh_idx[1], sh_prob[1], n1, d1, ur1);
                } else {
                    for (int j = 0; j < n1; ++j) qx[j] = q_at(q1, q1n, sh_idx[1][j]);
                    term = tree4_pick_residual(sh_idx[1], sh_prob[1], qx, n1, ur1,
                                               sh_idx[1][n1 - 1]);
                }
            }
        } else if (triple) {
            term = root;
            if (root == db) {
                a      = 1;
                branch = 1;
                term   = spec_pick_bonus(sh_idx[4], sh_prob[4], sh_n[4],
                                         spec_uniform(seed, L + 1, kSamplePurposeDecode));
            } else if (root == dc) {
                a      = 1;
                branch = 2;
                term   = spec_pick_bonus(sh_idx[5], sh_prob[5], sh_n[5],
                                         spec_uniform(seed, L + 1, kSamplePurposeDecode));
            }
        } else {
            // Sibling B test: p0' = norm(max(0, p0 - q0)) vs q0' = q0 \ {da}.
            const int n0     = sh_n[0];
            const float qb   = q_at(q0, q0n, db);
            const float inv1 = 1.0f - qa;
            float p0p[kSamplerCandidateCap];
            float q0p[kSamplerCandidateCap];
            float z1 = 0.0f;
            for (int j = 0; j < n0; ++j) {
                const float d = sh_prob[0][j] - q_at(q0, q0n, sh_idx[0][j]);
                p0p[j]        = d > 0.0f ? d : 0.0f;
                z1 += p0p[j];
            }
            if (z1 > 0.0f) {
                for (int j = 0; j < n0; ++j) p0p[j] /= z1;
            }
            for (int j = 0; j < n0; ++j) {
                q0p[j] = (inv1 > 0.0f && sh_idx[0][j] != da) ? q_at(q0, q0n, sh_idx[0][j]) / inv1
                                                             : 0.0f;
            }
            float pb = 0.0f;
            if (z1 > 0.0f) {
                for (int j = 0; j < n0; ++j) {
                    if (sh_idx[0][j] == db) pb = p0p[j];
                }
            }
            const float qb_excl = (inv1 > 0.0f && db != da) ? qb / inv1 : 0.0f;
            const float u2      = spec_uniform(seed, L, kSamplePurposeSpeculativeAccept);
            if (z1 > 0.0f && qb_excl > 0.0f && u2 * qb_excl < pb) {
                a      = 1;
                branch = 1;
                term   = spec_pick_bonus(sh_idx[4], sh_prob[4], sh_n[4],
                                         spec_uniform(seed, L + 1, kSamplePurposeDecode));
            } else {
                // Sibling C test: p0'' = norm(max(0, p0' - q0')) vs q0'' = q0 \ {da, db}.
                const float qc   = q_at(q0, q0n, dc);
                const float inv2 = (db != da) ? (1.0f - qa - qb) : 0.0f;
                float p0pp[kSamplerCandidateCap];
                float q0pp[kSamplerCandidateCap];
                float z2 = 0.0f;
                for (int j = 0; j < n0; ++j) {
                    const float d = p0p[j] - q0p[j];
                    p0pp[j]       = d > 0.0f ? d : 0.0f;
                    z2 += p0pp[j];
                }
                if (z2 > 0.0f) {
                    for (int j = 0; j < n0; ++j) p0pp[j] /= z2;
                }
                for (int j = 0; j < n0; ++j) {
                    q0pp[j] = (inv2 > 0.0f && sh_idx[0][j] != da && sh_idx[0][j] != db)
                                  ? q_at(q0, q0n, sh_idx[0][j]) / inv2
                                  : 0.0f;
                }
                float pc = 0.0f;
                if (z2 > 0.0f) {
                    for (int j = 0; j < n0; ++j) {
                        if (sh_idx[0][j] == dc) pc = p0pp[j];
                    }
                }
                const float qc_excl = (inv2 > 0.0f && dc != da && dc != db) ? qc / inv2 : 0.0f;
                const float u3 = spec_uniform(seed ^ 0x517cc1b727220a95ull, L,
                                              kSamplePurposeSpeculativeAccept);
                if (z2 > 0.0f && qc_excl > 0.0f && u3 * qc_excl < pc) {
                    a      = 1;
                    branch = 2;
                    term   = spec_pick_bonus(sh_idx[5], sh_prob[5], sh_n[5],
                                             spec_uniform(seed, L + 1, kSamplePurposeDecode));
                } else {
                    a    = 0;
                    term = tree4_pick_residual(sh_idx[0], p0pp, q0pp, n0,
                                               spec_uniform(seed, L,
                                                            kSamplePurposeSpeculativeCorrection),
                                               sh_idx[0][n0 - 1]);
                }
            }
        }
    } else {
        term = sampling_pick_from_support(sh_idx[0], sh_prob[0], sh_n[0], da,
                                          spec_uniform(seed, L,
                                                       kSamplePurposeSpeculativeCorrection));
    }

    for (int i = 0; i < 6; ++i) licensed_tokens[i] = 0;
    if (branch == 1) {
        licensed_tokens[0] = db;
        licensed_tokens[1] = term;
    } else if (branch == 2) {
        licensed_tokens[0] = dc;
        licensed_tokens[1] = term;
    } else {
        for (int i = 0; i < a; ++i) licensed_tokens[i] = drafts[i];
        licensed_tokens[a] = term;
    }
    const int produced = a + 1;
    *licensed_count    = produced;
    *accepted          = a;
    *anchor            = term;
    *length += produced;
    *branch_mode = branch;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
        }
    }
}

}  // namespace

void speculative_accept_tree6(const float* logits, const std::int32_t* drafts,
                              const std::int32_t* base_position, std::int32_t token_domain,
                              const SamplingConfig* config, std::int32_t* length,
                              std::int32_t* anchor, std::int32_t* licensed_tokens,
                              std::int32_t* licensed_count, std::int32_t* accepted,
                              std::int32_t* branch_mode, void* workspace,
                              std::size_t workspace_bytes, hipStream_t stream,
                              const DraftDistribution* qpair,
                              const SpeculativeSamplingOptions* options) {
    if (drafts == nullptr || qpair == nullptr || workspace == nullptr) {
        throw std::invalid_argument("speculative_accept_tree6: null argument");
    }
    constexpr std::int32_t kCols = 6;
    if (!sampler_route_ok(token_domain, kCols)) {
        throw std::invalid_argument("speculative_accept_tree6: token domain out of range");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, kCols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept_tree6: workspace too small");
    }
    std::int32_t target_support = kSpecTargetSupport;
    std::uint64_t rng_seed      = 0;
    std::int32_t use_seed       = 0;
    if (options != nullptr) {
        if (options->target_support < 1 || options->target_support > kSpecTargetSupport) {
            throw std::invalid_argument(
                "speculative_accept_tree6: target_support must be in [1, kSpecTargetSupport]");
        }
        target_support = options->target_support;
        use_seed       = options->use_seed != 0 ? 1 : 0;
        rng_seed       = options->seed;
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const std::int32_t cap            = target_support < token_domain ? target_support : token_domain;
    speculative_tree6_partial_f4_kernel<<<dim3(static_cast<unsigned int>(num_tiles), 6u),
                                          kSamplerBlock, 0, stream>>>(
        logits, drafts, config, token_domain, num_tiles, target_support, scratch);
    QWR_HIP_CHECK(hipGetLastError());
    static const bool triple6 = [] {
        const char* v = std::getenv("QWR_C14_TREE6_TRIPLE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    speculative_tree6_finalize_kernel<<<1, kSamplerGroupBlock, 0, stream>>>(
        drafts, base_position, length, anchor, licensed_tokens, licensed_count, accepted,
        branch_mode, config, num_tiles, cap, rng_seed, use_seed, scratch, qpair, triple6);
    QWR_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------------------------
// QWR_W20_CHAIN4 (default OFF): exact linear T=4 chain verifier, mirroring TREE6 branch A.
// Slots: [0=anchor(p0), 1=d0(p0+1), 2=d1(p0+2), 3=d2(p0+3)]; drafts = [d0, d1, d2];
// qpair = [q0, q1, q2]. No sibling columns or tests.
namespace {

__launch_bounds__(kSamplerBlock) __global__ void speculative_chain4_partial_f4_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ drafts,
    const SamplingConfig* __restrict__ config, std::int32_t token_domain, std::int32_t num_tiles,
    std::int32_t target_support, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SamplingConfig cfg = *config;
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = min(target_support, token_domain);
    const std::int32_t* ov_ptr = drafts;
    const int ov_len           = col;

    const float* row  = logits + static_cast<std::int64_t>(col) * token_domain;
    int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    tile_len          = (tile_len + 3) & ~3;
    const int t_begin = tile * tile_len;
    const int t_end   = min(token_domain, t_begin + tile_len);
    const int span    = t_end > t_begin ? (t_end - t_begin) : 0;
    const int vfull   = t_begin + (((span & ~3) / 128) * 128);

    __shared__ unsigned long long sh[kSamplerBlock / 32][kSamplerCandidateCap];
    unsigned long long top = 0ull;
    for (int v = t_begin + warp * 128; v + 128 <= vfull; v += kSamplerBlock * 4) {
        const int i      = v + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row + i);
        const float a0   = penalties ? spec_adjusted_logit_exact(raw.x, i + 0, cfg, ov_ptr, ov_len) : raw.x;
        const float a1   = penalties ? spec_adjusted_logit_exact(raw.y, i + 1, cfg, ov_ptr, ov_len) : raw.y;
        const float a2   = penalties ? spec_adjusted_logit_exact(raw.z, i + 2, cfg, ov_ptr, ov_len) : raw.z;
        const float a3   = penalties ? spec_adjusted_logit_exact(raw.w, i + 3, cfg, ov_ptr, ov_len) : raw.w;
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a0, i + 0), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a1, i + 1), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a2, i + 2), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a3, i + 3), cap, lane);
    }
    for (int chunk = vfull + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int i            = chunk + lane;
        unsigned long long key = 0ull;
        if (i < t_end) {
            const float raw = row[i];
            const float adj = penalties ? spec_adjusted_logit_exact(raw, i, cfg, ov_ptr, ov_len) : raw;
            key             = sampling_sort_key(adj, i);
        }
        top = sampling_warp_merge_top20_from32(top, key, cap, lane);
    }
    if (lane < kSamplerCandidateCap) sh[warp][lane] = top;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_chain4_finalize_kernel(
    const std::int32_t* drafts, const std::int32_t* base_position, std::int32_t* length,
    std::int32_t* anchor, std::int32_t* licensed_tokens, std::int32_t* licensed_count,
    std::int32_t* accepted, std::int32_t* branch_mode, const SamplingConfig* config,
    std::int32_t num_tiles, std::int32_t cap, std::uint64_t rng_seed,
    std::int32_t use_seed, SamplingWorkspace workspace, const DraftDistribution* qpair) {
    constexpr int kCols      = 4;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig cfg = *config;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    __shared__ float sh_prob[kCols][kSamplerCandidateCap];
    __shared__ int sh_idx[kCols][kSamplerCandidateCap];
    __shared__ int sh_n[kCols];

    for (int col = 0; col < kCols; ++col) {
        __syncthreads();
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += kSamplerGroupBlock / 32) {
            const unsigned long long cand =
                (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t,
                                                                            lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, lane);
        }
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
        if (tid == 0) {
            spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
            const int n = n_support < kSamplerCandidateCap ? n_support : kSamplerCandidateCap;
            sh_n[col]   = n;
            for (int j = 0; j < n; ++j) {
                sh_idx[col][j]  = cand_idx[j];
                sh_prob[col][j] = prob[j];
            }
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const int L                   = *base_position;
    const unsigned long long seed = use_seed != 0 ? rng_seed : cfg.seed;
    const int da                  = drafts[0];  // slot 1: d0
    const int d1                  = drafts[1];  // slot 2: d1
    const int d2                  = drafts[2];  // slot 3: d2

    auto p_at = [&](int col, int id) {
        const int n = sh_n[col];
        for (int j = 0; j < n; ++j) {
            if (sh_idx[col][j] == id) return sh_prob[col][j];
        }
        return 0.0f;
    };
    auto q_at = [&](const DraftDistribution& q, int qn, int id) {
        for (int j = 0; j < qn; ++j) {
            if (q.ids[j] == id) return q.probs[j];
        }
        return 0.0f;
    };
    auto q_ok = [&](const DraftDistribution& q, int qn) {
        if (q.n < 1 || qn < 1) return false;
        float s = 0.0f;
        for (int j = 0; j < qn; ++j) {
            if (!(q.probs[j] > 0.0f)) return false;
            s += q.probs[j];
        }
        return s > 1.0f - 2.0e-4f && s < 1.0f + 2.0e-4f;
    };

    const DraftDistribution& q0 = qpair[0];
    const int q0n               = q0.n < kDraftSupport ? q0.n : kDraftSupport;
    const float qa              = q_at(q0, q0n, da);
    const bool q0_valid         = q_ok(q0, q0n) && qa > 0.0f;

    int a    = 0;
    int term = 0;
    if (q0_valid) {
        const float pa = p_at(0, da);
        const float u0 = spec_uniform(seed, L, kSamplePurposeDecode);
        if (u0 * qa < pa) {
            // Branch A chain: d0 accepted -> test d1 -> d2 -> bonus from p3 (up to 4 tokens).
            const DraftDistribution& q1 = qpair[1];
            const int q1n               = q1.n < kDraftSupport ? q1.n : kDraftSupport;
            const float q1d             = q_at(q1, q1n, d1);
            const float p1d             = p_at(1, d1);
            const bool ok1              = q_ok(q1, q1n) && q1d > 0.0f;
            if (ok1 && spec_uniform(seed, L + 1, kSamplePurposeDecode) * q1d < p1d) {
                const DraftDistribution& q2 = qpair[2];
                const int q2n               = q2.n < kDraftSupport ? q2.n : kDraftSupport;
                const float q2d             = q_at(q2, q2n, d2);
                const float p2d             = p_at(2, d2);
                const bool ok2              = q_ok(q2, q2n) && q2d > 0.0f;
                if (ok2 && spec_uniform(seed, L + 2, kSamplePurposeDecode) * q2d < p2d) {
                    a    = 3;
                    term = spec_pick_bonus(sh_idx[3], sh_prob[3], sh_n[3],
                                           spec_uniform(seed, L + 3, kSamplePurposeDecode));
                } else {
                    a            = 2;
                    const int n2 = sh_n[2];
                    float qx[kSamplerCandidateCap];
                    const float ur2 =
                        spec_uniform(seed, L + 2, kSamplePurposeSpeculativeCorrection);
                    if (!ok2) {
                        term = sampling_pick_from_support(sh_idx[2], sh_prob[2], n2, d2, ur2);
                    } else {
                        for (int j = 0; j < n2; ++j) qx[j] = q_at(q2, q2n, sh_idx[2][j]);
                        term = tree4_pick_residual(sh_idx[2], sh_prob[2], qx, n2, ur2,
                                                   sh_idx[2][n2 - 1]);
                    }
                }
            } else {
                a            = 1;
                const int n1 = sh_n[1];
                float qx[kSamplerCandidateCap];
                const float ur1 =
                    spec_uniform(seed, L + 1, kSamplePurposeSpeculativeCorrection);
                if (!ok1) {
                    term = sampling_pick_from_support(sh_idx[1], sh_prob[1], n1, d1, ur1);
                } else {
                    for (int j = 0; j < n1; ++j) qx[j] = q_at(q1, q1n, sh_idx[1][j]);
                    term = tree4_pick_residual(sh_idx[1], sh_prob[1], qx, n1, ur1,
                                               sh_idx[1][n1 - 1]);
                }
            }
        } else {
            // Root rejection: residual draw from p0' = norm(max(0, p0 - q0)) vs q0.
            a                = 0;
            const int n0     = sh_n[0];
            float qx[kSamplerCandidateCap];
            const float ur0  = spec_uniform(seed, L, kSamplePurposeSpeculativeCorrection);
            for (int j = 0; j < n0; ++j) qx[j] = q_at(q0, q0n, sh_idx[0][j]);
            term = tree4_pick_residual(sh_idx[0], sh_prob[0], qx, n0, ur0, sh_idx[0][n0 - 1]);
        }
    } else {
        term = sampling_pick_from_support(sh_idx[0], sh_prob[0], sh_n[0], da,
                                          spec_uniform(seed, L,
                                                       kSamplePurposeSpeculativeCorrection));
    }

    for (int i = 0; i < 4; ++i) licensed_tokens[i] = 0;
    for (int i = 0; i < a; ++i) licensed_tokens[i] = drafts[i];
    licensed_tokens[a] = term;
    const int produced = a + 1;
    *licensed_count    = produced;
    *accepted          = a;
    *anchor            = term;
    *length += produced;
    *branch_mode = 0;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
        }
    }
}

}  // namespace

void speculative_accept_chain4(const float* logits, const std::int32_t* drafts,
                               const std::int32_t* base_position, std::int32_t token_domain,
                               const SamplingConfig* config, std::int32_t* length,
                               std::int32_t* anchor, std::int32_t* licensed_tokens,
                               std::int32_t* licensed_count, std::int32_t* accepted,
                               std::int32_t* branch_mode, void* workspace,
                               std::size_t workspace_bytes, hipStream_t stream,
                               const DraftDistribution* qpair,
                               const SpeculativeSamplingOptions* options) {
    if (drafts == nullptr || qpair == nullptr || workspace == nullptr) {
        throw std::invalid_argument("speculative_accept_chain4: null argument");
    }
    constexpr std::int32_t kCols = 4;
    if (!sampler_route_ok(token_domain, kCols)) {
        throw std::invalid_argument("speculative_accept_chain4: token domain out of range");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, kCols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept_chain4: workspace too small");
    }
    std::int32_t target_support = kSpecTargetSupport;
    std::uint64_t rng_seed      = 0;
    std::int32_t use_seed       = 0;
    if (options != nullptr) {
        if (options->target_support < 1 || options->target_support > kSpecTargetSupport) {
            throw std::invalid_argument(
                "speculative_accept_chain4: target_support must be in [1, kSpecTargetSupport]");
        }
        target_support = options->target_support;
        use_seed       = options->use_seed != 0 ? 1 : 0;
        rng_seed       = options->seed;
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const std::int32_t cap            = target_support < token_domain ? target_support : token_domain;
    speculative_chain4_partial_f4_kernel<<<dim3(static_cast<unsigned int>(num_tiles), 4u),
                                           kSamplerBlock, 0, stream>>>(
        logits, drafts, config, token_domain, num_tiles, target_support, scratch);
    QWR_HIP_CHECK(hipGetLastError());
    speculative_chain4_finalize_kernel<<<1, kSamplerGroupBlock, 0, stream>>>(
        drafts, base_position, length, anchor, licensed_tokens, licensed_count, accepted,
        branch_mode, config, num_tiles, cap, rng_seed, use_seed, scratch, qpair);
    QWR_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------------------------
// QWR_W20_CHAIN6 (default OFF): exact linear T=6 chain verifier, mirroring TREE6 branch A.
// Slots: [0=anchor(p0), 1=d0(p0+1), 2=d1(p0+2), 3=d2(p0+3), 4=d3(p0+4), 5=d4(p0+5)];
// drafts = [d0, d1, d2, d3, d4]; qpair = [q0, q1, q2, q3, q4]. No sibling columns or tests.
namespace {

__launch_bounds__(kSamplerBlock) __global__ void speculative_chain6_partial_f4_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ drafts,
    const SamplingConfig* __restrict__ config, std::int32_t token_domain, std::int32_t num_tiles,
    std::int32_t target_support, SamplingWorkspace workspace) {
    const int col  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SamplingConfig cfg = *config;
    const bool penalties     = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
    const int cap            = min(target_support, token_domain);
    // Linear chain: column c overlays all previous drafts (cols 0..5 -> ov_len = col).
    const std::int32_t* ov_ptr = drafts;
    const int ov_len           = col;

    const float* row  = logits + static_cast<std::int64_t>(col) * token_domain;
    int tile_len      = (token_domain + num_tiles - 1) / num_tiles;
    tile_len          = (tile_len + 3) & ~3;
    const int t_begin = tile * tile_len;
    const int t_end   = min(token_domain, t_begin + tile_len);
    const int span    = t_end > t_begin ? (t_end - t_begin) : 0;
    const int vfull   = t_begin + (((span & ~3) / 128) * 128);

    __shared__ unsigned long long sh[kSamplerBlock / 32][kSamplerCandidateCap];
    unsigned long long top = 0ull;
    for (int v = t_begin + warp * 128; v + 128 <= vfull; v += kSamplerBlock * 4) {
        const int i      = v + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row + i);
        const float a0   = penalties ? spec_adjusted_logit_exact(raw.x, i + 0, cfg, ov_ptr, ov_len) : raw.x;
        const float a1   = penalties ? spec_adjusted_logit_exact(raw.y, i + 1, cfg, ov_ptr, ov_len) : raw.y;
        const float a2   = penalties ? spec_adjusted_logit_exact(raw.z, i + 2, cfg, ov_ptr, ov_len) : raw.z;
        const float a3   = penalties ? spec_adjusted_logit_exact(raw.w, i + 3, cfg, ov_ptr, ov_len) : raw.w;
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a0, i + 0), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a1, i + 1), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a2, i + 2), cap, lane);
        top = sampling_warp_merge_top20_from32(top, sampling_sort_key(a3, i + 3), cap, lane);
    }
    for (int chunk = vfull + warp * 32; chunk < t_end; chunk += kSamplerBlock) {
        const int i            = chunk + lane;
        unsigned long long key = 0ull;
        if (i < t_end) {
            const float raw = row[i];
            const float adj = penalties ? spec_adjusted_logit_exact(raw, i, cfg, ov_ptr, ov_len) : raw;
            key             = sampling_sort_key(adj, i);
        }
        top = sampling_warp_merge_top20_from32(top, key, cap, lane);
    }
    if (lane < kSamplerCandidateCap) sh[warp][lane] = top;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? sh[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kSamplerBlock / 32; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? sh[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, tile, lane)] = merged;
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_chain6_finalize_kernel(
    const std::int32_t* drafts, const std::int32_t* base_position, std::int32_t* length,
    std::int32_t* anchor, std::int32_t* licensed_tokens, std::int32_t* licensed_count,
    std::int32_t* accepted, std::int32_t* branch_mode, const SamplingConfig* config,
    std::int32_t num_tiles, std::int32_t cap, std::uint64_t rng_seed,
    std::int32_t use_seed, SamplingWorkspace workspace, const DraftDistribution* qpair) {
    constexpr int kCols      = 6;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const SamplingConfig cfg = *config;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ unsigned long long smem[kSamplerGroupBlock / 32][kSamplerCandidateCap];
    __shared__ float sh_prob[kCols][kSamplerCandidateCap];
    __shared__ int sh_idx[kCols][kSamplerCandidateCap];
    __shared__ int sh_n[kCols];

    for (int col = 0; col < kCols; ++col) {
        __syncthreads();
        unsigned long long top20 = 0ull;
        for (int t = warp; t < num_tiles; t += kSamplerGroupBlock / 32) {
            const unsigned long long cand =
                (lane < cap) ? workspace.partial_keys[sampling_partial_offset(workspace, col, t,
                                                                            lane)]
                             : 0ull;
            top20 = sampling_warp_merge_top20(top20, cand, lane);
        }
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
        if (tid == 0) {
            spec_normalize_support_matched(cfg, cand_val, prob, &n_support, cap);
            const int n = n_support < kSamplerCandidateCap ? n_support : kSamplerCandidateCap;
            sh_n[col]   = n;
            for (int j = 0; j < n; ++j) {
                sh_idx[col][j]  = cand_idx[j];
                sh_prob[col][j] = prob[j];
            }
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const int L                   = *base_position;
    const unsigned long long seed = use_seed != 0 ? rng_seed : cfg.seed;

    auto p_at = [&](int col, int id) {
        const int n = sh_n[col];
        for (int j = 0; j < n; ++j) {
            if (sh_idx[col][j] == id) return sh_prob[col][j];
        }
        return 0.0f;
    };
    auto q_at = [&](const DraftDistribution& q, int qn, int id) {
        for (int j = 0; j < qn; ++j) {
            if (q.ids[j] == id) return q.probs[j];
        }
        return 0.0f;
    };
    auto q_ok = [&](const DraftDistribution& q, int qn) {
        if (q.n < 1 || qn < 1) return false;
        float s = 0.0f;
        for (int j = 0; j < qn; ++j) {
            if (!(q.probs[j] > 0.0f)) return false;
            s += q.probs[j];
        }
        return s > 1.0f - 2.0e-4f && s < 1.0f + 2.0e-4f;
    };

    // Cascading exact linear chain over 5 drafts: test level i against q_i / p_i; on first
    // rejection draw the residual from (p_i - q_i)+ (or plain support pick when q_i is invalid).
    int a           = 0;
    int term        = 0;
    bool all_accept = true;
    for (int i = 0; i < 5; ++i) {
        const int d                 = drafts[i];
        const DraftDistribution& qi = qpair[i];
        const int qin               = qi.n < kDraftSupport ? qi.n : kDraftSupport;
        const float qid             = q_at(qi, qin, d);
        const float pid             = p_at(i, d);
        const bool ok               = q_ok(qi, qin) && qid > 0.0f;
        if (ok && spec_uniform(seed, L + i, kSamplePurposeDecode) * qid < pid) {
            a = i + 1;
            continue;
        }
        all_accept = false;
        const int ni = sh_n[i];
        const float ur =
            spec_uniform(seed, L + i, kSamplePurposeSpeculativeCorrection);
        if (!ok) {
            term = sampling_pick_from_support(sh_idx[i], sh_prob[i], ni, d, ur);
        } else {
            float qx[kSamplerCandidateCap];
            for (int j = 0; j < ni; ++j) qx[j] = q_at(qi, qin, sh_idx[i][j]);
            term = tree4_pick_residual(sh_idx[i], sh_prob[i], qx, ni, ur, sh_idx[i][ni - 1]);
        }
        break;
    }
    if (all_accept) {
        a    = 5;
        term = spec_pick_bonus(sh_idx[5], sh_prob[5], sh_n[5],
                               spec_uniform(seed, L + 5, kSamplePurposeDecode));
    }

    for (int i = 0; i < 6; ++i) licensed_tokens[i] = 0;
    for (int i = 0; i < a; ++i) licensed_tokens[i] = drafts[i];
    licensed_tokens[a] = term;
    const int produced = a + 1;
    *licensed_count    = produced;
    *accepted          = a;
    *anchor            = term;
    *length += produced;
    *branch_mode = 0;
    if (cfg.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomicAdd(&cfg.token_counts[licensed_tokens[i]], 1);
        }
    }
}

}  // namespace

void speculative_accept_chain6(const float* logits, const std::int32_t* drafts,
                               const std::int32_t* base_position, std::int32_t token_domain,
                               const SamplingConfig* config, std::int32_t* length,
                               std::int32_t* anchor, std::int32_t* licensed_tokens,
                               std::int32_t* licensed_count, std::int32_t* accepted,
                               std::int32_t* branch_mode, void* workspace,
                               std::size_t workspace_bytes, hipStream_t stream,
                               const DraftDistribution* qpair,
                               const SpeculativeSamplingOptions* options) {
    if (drafts == nullptr || qpair == nullptr || workspace == nullptr) {
        throw std::invalid_argument("speculative_accept_chain6: null argument");
    }
    constexpr std::int32_t kCols = 6;
    if (!sampler_route_ok(token_domain, kCols)) {
        throw std::invalid_argument("speculative_accept_chain6: token domain out of range");
    }
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, kCols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept_chain6: workspace too small");
    }
    std::int32_t target_support = kSpecTargetSupport;
    std::uint64_t rng_seed      = 0;
    std::int32_t use_seed       = 0;
    if (options != nullptr) {
        if (options->target_support < 1 || options->target_support > kSpecTargetSupport) {
            throw std::invalid_argument(
                "speculative_accept_chain6: target_support must be in [1, kSpecTargetSupport]");
        }
        target_support = options->target_support;
        use_seed       = options->use_seed != 0 ? 1 : 0;
        rng_seed       = options->seed;
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles      = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const std::int32_t cap            = target_support < token_domain ? target_support : token_domain;
    speculative_chain6_partial_f4_kernel<<<dim3(static_cast<unsigned int>(num_tiles), 6u),
                                           kSamplerBlock, 0, stream>>>(
        logits, drafts, config, token_domain, num_tiles, target_support, scratch);
    QWR_HIP_CHECK(hipGetLastError());
    speculative_chain6_finalize_kernel<<<1, kSamplerGroupBlock, 0, stream>>>(
        drafts, base_position, length, anchor, licensed_tokens, licensed_count, accepted,
        branch_mode, config, num_tiles, cap, rng_seed, use_seed, scratch, qpair);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
