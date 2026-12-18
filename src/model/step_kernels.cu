#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/common/top2.cuh"
#include "kernels/head/sampling_device.cuh"
#include "kernels/head/sampling_workspace.h"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace qwr::model {
// Read the device-wide fixed-frequency timer without a host fence inside capture.
static __global__ void tick_kernel(std::uint64_t* dst) {
    *dst = wall_clock64();
}
void step_tick(std::uint64_t* dst, hipStream_t s) {
    tick_kernel<<<1, 1, 0, s>>>(dst);
}
static __global__ void signal_done_kernel(std::uint32_t* done_mapped, const StepInDev* in_dev) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile std::uint32_t*>(done_mapped) = in_dev->seq;
        __threadfence_system();
    }
}
void step_signal_done(std::uint32_t* done_mapped, const StepInDev* in_dev, hipStream_t s) {
    signal_done_kernel<<<1, 1, 0, s>>>(done_mapped, in_dev);
}
namespace {

constexpr int kThreads = 1024;
static_assert(kThreads <= 1024, "step workgroup limit");
static_assert(kThreads * int(sizeof(float)) < 64 * 1024, "sample LDS budget");
static_assert(kThreads * int(sizeof(std::int32_t)) < 64 * 1024, "sample index LDS budget");
static_assert(32 * int(sizeof(unsigned long long)) < 64 * 1024, "reduction LDS budget");
// select_mtp_qsa copies row A of the q-projection gate; the staging row strides are load-bearing.
static_assert(dims::kQsaQProjRows == 8192, "q_stage gate row stride moved");
static_assert(dims::kQsaQkvRows == 9216, "packed qkv gate row stride moved");

// The lm_head chunk epilogue packs the same key, so both paths pick the same token.
__device__ __forceinline__ unsigned long long order_key(float s, std::int32_t id) {
    return kernels::top2_order_key(s, id);
}
__device__ __forceinline__ std::int32_t key_id(unsigned long long k) {
    return kernels::top2_key_id(k);
}

__device__ __forceinline__ unsigned long long warp_max_key(unsigned long long v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down(v, off);
        if (o > v) v = o;
    }
    return v;
}
// One 1024-thread workgroup: 32 warp partials in shared, warp 0 reduces them.
__device__ __forceinline__ unsigned long long block_max_key(unsigned long long v,
                                                           unsigned long long* smem) {
    v = warp_max_key(v);
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    unsigned long long out = 0ull;
    if (warp == 0) {
        out = (lane < 32) ? smem[lane] : 0ull;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_down(out, off);
            if (o > out) out = o;
        }
    }
    __syncthreads();
    return out;
}

__global__ void copy16_kernel(int4* dst, const int4* src, int n) {
    for (int i = int(threadIdx.x) + int(blockIdx.x) * int(blockDim.x); i < n;
         i += int(blockDim.x) * int(gridDim.x)) {
        dst[i] = src[i];
    }
}

__global__ void finish_single_kernel(const StepInDev* in, StepOutDev* out) {
    if (threadIdx.x != 0) return;
    out->licensed_count = 1;
    out->accepted       = 0;
    out->anchor         = out->licensed[0];
    out->length         = in->length + 1;
}

__global__ void set_commit_kernel(const StepOutDev* out, kernels::GdnStepControl* control) {
    if (threadIdx.x == 0) control->commit = out->accepted + 1;
}

__global__ void logit_gaps_kernel(const float* logits, StepOutDev* out) {
    __shared__ float first[kThreads];
    __shared__ float second[kThreads];
    const int lane = int(threadIdx.x);
    const float* row = logits + std::size_t(blockIdx.x) * dims::kVocab;
    float a = -INFINITY, b = -INFINITY;
    for (int i = lane; i < dims::kVocab; i += kThreads) {
        const float v = row[i];
        if (v >= a) { b = a; a = v; } else b = fmaxf(b, v);
    }
    first[lane] = a;
    second[lane] = b;
    __syncthreads();
    for (int stride = kThreads / 2; stride; stride >>= 1) {
        if (lane < stride) {
            second[lane] = fmaxf(fminf(first[lane], first[lane + stride]),
                                 fmaxf(second[lane], second[lane + stride]));
            first[lane] = fmaxf(first[lane], first[lane + stride]);
        }
        __syncthreads();
    }
    if (lane == 0) out->target_gap[blockIdx.x] = first[0] - second[0];
}

__global__ void mtp_transition_kernel(const StepInDev* in, const StepOutDev* out, int32_t T,
                                      StepScratch* scratch, int32_t tree4) {
    // Branch B (QWR_MTP_TREE4) commits record rows [0, 3] with accepted == 1 (anchor@p0 -> d0_b@p0+1
    // -> bonus@p0+2). The next-token alignment for row 0 is d0_b (in->tokens[3]), for row 3 is
    // out->anchor, and the bridge/AR positions advance by accepted == 1 (NOT row index 3!).
    const std::int32_t bm = (tree4 != 0) ? scratch->branch_mode : 0;
    const int32_t bbase   = (T == 6) ? 4 : 3;
    const int32_t bslot   = bbase + (bm - 1);
    const int32_t A       = out->accepted;
    const int j           = int(threadIdx.x);
    if (j < T) {
        if (bm != 0) {
            scratch->alignment_ids[j] = (j == 0) ? in->tokens[bslot] : out->anchor;
        } else {
            scratch->alignment_ids[j] = j < A ? in->tokens[j + 1] : out->anchor;
        }
    }
    if (j < kMtpDrafts) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
    if (j < kStepMaxTokens) scratch->mtp_positions[j] = in->positions[0] + j;
    if (j == 0) scratch->bridge_pos = in->positions[0] + A;
}

// Marks a sampled draft as a point mass. This must be a device write: `dist` points into the
// StepRunner device arena, and the sampled branch is executed once inside the capture of the
// non-greedy bank during MTP warmup, where a host store to that pointer faults.
__global__ void draft_dist_reset_kernel(kernels::DraftDistribution* dist) {
    if (dist != nullptr && threadIdx.x == 0) dist->n = 0;
}

__global__ void select_hidden_kernel(const float* src, const StepOutDev* out, float* dst) {
    const int32_t A = out->accepted;
    const float4* s = reinterpret_cast<const float4*>(src + std::size_t(A) * dims::kStreamHidden);
    float4* d       = reinterpret_cast<float4*>(dst);
    for (int i = int(threadIdx.x) + int(blockIdx.x) * int(blockDim.x);
         i < dims::kStreamHidden / 4; i += int(blockDim.x) * int(gridDim.x)) {
        d[i] = s[i];
    }
}



__global__ void select_mtp_qsa_kernel(hip_bfloat16* q, hip_bfloat16* gate, int32_t gate_ld,
                                      hip_bfloat16* q_idx, float* inj, const float* x_mtp,
                                      const StepOutDev* out, float* x_ar, int32_t tree4,
                                      const StepScratch* scratch, int32_t tree_base,
                                      int32_t copy_q_idx) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    constexpr int kXVecs    = dims::kStreamHidden / 4;
    constexpr int kQVecs    = dims::kQsaAttnOut / 8;
    constexpr int kGateVecs = dims::kQsaQProjRows / 8;
    const int gate_row_v    = gate_ld / 8;
    constexpr int kIdxVecs  = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;
    const std::int32_t out_accepted = kernels::pdl_coherent(out)->accepted;
    const std::int32_t bm =
        (tree4 != 0 && scratch != nullptr) ? kernels::pdl_coherent(scratch)->branch_mode : 0;
    // Branch B/C commits rows [0, tree_base + bm - 1]: stage that row into row 0.
    const int32_t A = (bm != 0) ? (tree_base + bm - 1) : out_accepted;
    const int tid   = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (tid < kXVecs) {
        reinterpret_cast<float4*>(x_ar)[tid] =
            reinterpret_cast<const float4*>(kernels::pdl_coherent(x_mtp))[std::size_t(A) * kXVecs + tid];
        return;
    }
    if (A == 0) return;
    int off = tid - kXVecs;
    if (off < kQVecs) {
        auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q));
        v[off]  = v[std::size_t(A) * kQVecs + off];
        return;
    }
    off -= kQVecs;
    if (off < kGateVecs) {
        auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(gate));
        v[off]  = v[std::size_t(A) * gate_row_v + off];
        return;
    }
    off -= kGateVecs;
    if (off < kIdxVecs) {
        if (copy_q_idx != 0) {
            auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q_idx));
            v[off]  = v[std::size_t(A) * kIdxVecs + off];
        }
        return;
    }
    if (off == kIdxVecs) {
        auto* v = reinterpret_cast<float4*>(kernels::pdl_coherent(inj));
        v[0]    = v[A];
    }
}

// ---- QWR_MTP_TREE4 device glue --------------------------------------------------------------
//
// Slot 3 (d0_b) shares slot 1's query position p0+1. The indexer scores a query row against the
// block keys and its own position only, so copying slot 1's rotated indexer query into row 3 makes
// the shared partial/finalize route produce row 1's selection for row 3 exactly, instead of scoring
// an uninitialised row. 4 indexer heads x 128 = 512 bf16 = 1 KiB per row.
__global__ void tree4_mirror_idx_row_kernel(hip_bfloat16* q_idx, int32_t src_row,
                                            int32_t dst_row) {
    constexpr int kIdxRowVecs = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;  // uint4
    const int i = int(threadIdx.x);
    if (i >= kIdxRowVecs) return;
    auto* dst = reinterpret_cast<uint4*>(q_idx + std::size_t(dst_row) * kIdxRowVecs * 8);
    const auto* src =
        reinterpret_cast<const uint4*>(q_idx + std::size_t(src_row) * kIdxRowVecs * 8);
    dst[i] = src[i];
}

// Second root-level sibling from the same MTP distribution: d0_b ~ q0 \ {d0_a}, renormalized over
// the retained support. One thread; the support is already sorted and normalized, so the inverse-CDF
// walk is the plain sampler's comparison over the renormalized mass.
__global__ void tree4_sibling_sample_kernel(const kernels::DraftDistribution* q0,
                                            const std::int32_t* exclude_id,
                                            const std::int32_t* position,
                                            const kernels::SamplingConfig* config,
                                            std::int32_t* out_id, bool pair) {
    if (threadIdx.x != 0) return;
    const kernels::DraftDistribution& d = *q0;
    const int n  = d.n < kernels::kDraftSupport ? d.n : kernels::kDraftSupport;
    const int ex = *exclude_id;
    // ids[1] is the raw runner-up only for a tagged point mass. It is
    // outside the support and never participates in q normalization.
    if (pair && n == 1 && d.probs[1] == -1.f) {
        *out_id = d.ids[1];
        return;
    }
    int pick     = n > 0 ? d.ids[0] : ex;
    float mass   = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (d.ids[j] != ex) mass += d.probs[j];
    }
    if (n > 1 && mass > 0.0f) {
        const float u    = kernels::spec_uniform(config->seed, *position,
                                                 kernels::kSamplePurposeSpeculativeBonus);
        const float goal = u * mass;
        float acc        = 0.0f;
        int chosen       = -1;
        int last         = -1;
        for (int j = 0; j < n; ++j) {
            if (d.ids[j] == ex) continue;
            last = d.ids[j];
            acc += d.probs[j];
            chosen = d.ids[j];
            if (goal < acc) break;
        }
        if (chosen >= 0) pick = chosen;
        else if (last >= 0) pick = last;
    }
    *out_id = pick;
}

// QWR_W18_WILDCARD=1: leftover-tail sibling proposal. Build q_s(x) proportional to sqrt(q0(x))
// over the leftover support x != d0_a, export q_s for the verifier, and draw d0_b from that exact
// q_s. Flattening moves mass from q0's sharp head toward the tail where max(0, p0 - q0) lives on a
// root rejection; q_s is normalized and descending, so the verifier's residual correction is exact.
__global__ void w18_leftover_sibling_kernel(const kernels::DraftDistribution* q0,
                                            const std::int32_t* exclude_id,
                                            const std::int32_t* position,
                                            const kernels::SamplingConfig* config,
                                            std::int32_t* out_id,
                                            kernels::DraftDistribution* out_dist) {
    if (threadIdx.x != 0) return;
    const kernels::DraftDistribution& d = *q0;
    const int n  = d.n < kernels::kDraftSupport ? d.n : kernels::kDraftSupport;
    const int ex = *exclude_id;
    int32_t ids[kernels::kDraftSupport];
    float weights[kernels::kDraftSupport];
    int m       = 0;
    float total = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (d.ids[j] == ex || !(d.probs[j] > 0.0f)) continue;
        ids[m]     = d.ids[j];
        weights[m] = sqrtf(d.probs[j]);
        total += weights[m];
        ++m;
    }
    if (m <= 0) {
        const int32_t fb = n > 0 ? d.ids[0] : ex;
        if (out_dist != nullptr) {
            out_dist->n        = 1;
            out_dist->ids[0]   = fb;
            out_dist->probs[0] = 1.0f;
        }
        *out_id = fb;
        return;
    }
    const float inv = 1.0f / total;
    for (int j = 0; j < m; ++j) weights[j] *= inv;
    if (out_dist != nullptr) {
        out_dist->n = m;
        for (int j = 0; j < m; ++j) {
            out_dist->ids[j]   = ids[j];
            out_dist->probs[j] = weights[j];
        }
    }
    const float u    = kernels::spec_uniform(config->seed, *position,
                                             kernels::kSamplePurposeSpeculativeBonus);
    const float goal = u;
    float acc        = 0.0f;
    int32_t pick     = ids[m - 1];
    for (int j = 0; j < m; ++j) {
        acc += weights[j];
        pick = ids[j];
        if (goal < acc) break;
    }
    *out_id = pick;
}

__global__ void tree6_siblings_sample_kernel(const kernels::DraftDistribution* q0,
                                             const std::int32_t* exclude_a,
                                             const std::int32_t* position,
                                             const kernels::SamplingConfig* config,
                                             std::int32_t* out_b, std::int32_t* out_c,
                                             bool triple) {
    if (threadIdx.x != 0) return;
    const kernels::DraftDistribution& d = *q0;
    const int n  = d.n < kernels::kDraftSupport ? d.n : kernels::kDraftSupport;
    const int ea = *exclude_a;
    if (triple && n == 1 && d.probs[1] == -1.f && d.probs[2] == -1.f) {
        *out_b = d.ids[1];
        *out_c = d.ids[2];
        return;
    }
    int pick_b   = n > 0 ? d.ids[0] : ea;
    float mass_b = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (d.ids[j] != ea) mass_b += d.probs[j];
    }
    if (n > 1 && mass_b > 0.0f) {
        const float ub   = kernels::spec_uniform(config->seed, *position,
                                                 kernels::kSamplePurposeSpeculativeBonus);
        const float goal = ub * mass_b;
        float acc        = 0.0f;
        int chosen       = -1;
        int last         = -1;
        for (int j = 0; j < n; ++j) {
            if (d.ids[j] == ea) continue;
            last = d.ids[j];
            acc += d.probs[j];
            chosen = d.ids[j];
            if (goal < acc) break;
        }
        if (chosen >= 0) pick_b = chosen;
        else if (last >= 0) pick_b = last;
    }
    *out_b = pick_b;

    int pick_c   = pick_b;
    float mass_c = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (d.ids[j] != ea && d.ids[j] != pick_b) mass_c += d.probs[j];
    }
    if (n > 2 && mass_c > 0.0f) {
        const float uc   = kernels::spec_uniform(config->seed ^ 0x9E3779B97F4A7C15ull, *position,
                                                 kernels::kSamplePurposeSpeculativeBonus);
        const float goal = uc * mass_c;
        float acc        = 0.0f;
        int chosen       = -1;
        int last         = -1;
        for (int j = 0; j < n; ++j) {
            if (d.ids[j] == ea || d.ids[j] == pick_b) continue;
            last = d.ids[j];
            acc += d.probs[j];
            chosen = d.ids[j];
            if (goal < acc) break;
        }
        if (chosen >= 0) pick_c = chosen;
        else if (last >= 0) pick_c = last;
    }
    *out_c = pick_c;
}

// QWR_W20_CHAIN6_SHALLOW=1 / QWR_W20_CHAIN6_TAIL=<n>: independent inverse-CDF draws from the
// snapshot tail proposal q (already normalized top-20 support). Each draw uses the regular draft
// sampler's RNG key at that slot's ar position with kSamplePurposeDraft, and the same q is exported
// for the tail bridge slots so qpair matches the proposal exactly. Independent draws (no exclusion)
// leave the proposal q unchanged; any q is exact for speculative decoding as long as verifier qpair
// equals the q the draft was drawn from.
__global__ void chain6_tail_sample_kernel(const kernels::DraftDistribution* q,
                                          const std::int32_t* positions, int32_t count,
                                          const kernels::SamplingConfig* config,
                                          std::int32_t* out_drafts, std::int32_t* out_tokens,
                                          kernels::DraftDistribution* out_dists) {
    if (threadIdx.x != 0) return;
    const kernels::DraftDistribution d = *q;
    const int n = d.n < kernels::kDraftSupport ? d.n : kernels::kDraftSupport;
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (d.probs[j] > 0.0f) mass += d.probs[j];
    }
    for (int s = 0; s < count; ++s) {
        int32_t pick = n > 0 ? d.ids[0] : 0;
        if (n > 1 && mass > 0.0f) {
            const float u    = kernels::spec_uniform(config->seed, positions[s],
                                                     kernels::kSamplePurposeDraft);
            const float goal = u * mass;
            float acc        = 0.0f;
            int32_t chosen   = -1;
            int32_t last     = -1;
            for (int j = 0; j < n; ++j) {
                if (!(d.probs[j] > 0.0f)) continue;
                last = d.ids[j];
                acc += d.probs[j];
                chosen = d.ids[j];
                if (goal < acc) break;
            }
            if (chosen >= 0) pick = chosen;
            else if (last >= 0) pick = last;
        }
        out_drafts[s] = pick;
        out_tokens[s] = pick;
        if (out_dists != nullptr) out_dists[s] = d;
    }
}

// PLE conv fold for a tree round. The deployed fold commits c_record rows [0, n) (a prefix); branch B
// commits rows [0, 3] instead, so the last kPleConvState rows of (state || committed rows) have to be
// selected by an explicit row map. One workgroup-chunk per (i, 8-channel) unit, exactly the deployed
// fold's copy granularity.
__global__ void ple_fold_tree4_kernel(hip_bfloat16* conv_state, const hip_bfloat16* c_record,
                                      const std::int32_t* n_commit,
                                      const std::int32_t* branch_mode, int32_t max_commit) {
    constexpr int kChunks = dims::kStreamHidden / 8;
    const int chunk       = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (chunk >= kChunks) return;
    int n = *n_commit;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) return;
    const int bm          = *branch_mode;
    const int branch_base = (max_commit == 6) ? 4 : 3;
    const int bslot       = branch_base + (bm - 1);
    const int ch0         = chunk * 8;
#pragma unroll
    for (int i = 0; i < dims::kPleConvState; ++i) {
        const int j = n + i;
        uint4 val;
        if (j < dims::kPleConvState) {
            val = *reinterpret_cast<const uint4*>(conv_state + j * dims::kStreamHidden + ch0);
        } else {
            // Offset within the committed path: branch B/C is [slot 0, bslot].
            int off = j - dims::kPleConvState;
            int row = (bm != 0 && off > 0) ? bslot : off;
            if (row >= max_commit) row = max_commit - 1;
            if (row < 0) row = 0;
            val = *reinterpret_cast<const uint4*>(c_record +
                                                  std::size_t(row) * dims::kStreamHidden + ch0);
        }
        *reinterpret_cast<uint4*>(conv_state + i * dims::kStreamHidden + ch0) = val;
    }
}

__global__ void ar_advance_kernel(const float* src, float* dst, StepOutDev* out,
                                  StepScratch* scratch, int32_t slot) {    if (dst != nullptr && src != nullptr) {
        const float4* s = reinterpret_cast<const float4*>(src);
        float4* d       = reinterpret_cast<float4*>(dst);
        for (int t = int(threadIdx.x) + int(blockIdx.x) * int(blockDim.x);
             t < dims::kStreamHidden / 4; t += int(blockDim.x) * int(gridDim.x)) {
            d[t] = s[t];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok       = scratch->mtp_token[0];
        out->mtp_drafts[slot]   = tok;
        scratch->ar_token[slot] = tok;
    }
}

// ---- single-workgroup raw greedy -------------------------------------------------------------
// Tail shared by both verify entry points: first-mismatch accept, licensed tokens, length, GDN
// commit, optional MTP alignment. Runs in thread 0 after `out->target[0..T)` is filled.
__device__ __forceinline__ void greedy_accept_finish(int32_t T, const StepInDev* in,
                                                     StepOutDev* out, StepScratch* scratch,
                                                     kernels::GdnStepControl* gdn_control,
                                                     const kernels::SamplingConfig* config,
                                                     int32_t do_mtp) {
    const int32_t k = T - 1;
    int32_t extent  = in->k;
    if (extent < 0) extent = 0;
    if (extent > k) extent = k;
    int32_t a = 0;
    while (a < extent && out->target[a] == in->drafts[a]) ++a;
    const int32_t terminal = out->target[a];
    for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
    for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
    out->licensed[a]    = terminal;
    const int32_t prod  = a + 1;
    out->licensed_count = prod;
    out->accepted       = a;
    out->anchor         = terminal;
    out->length         = in->length + prod;
    if (config->token_counts) {
        for (int32_t i = 0; i < prod; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
    }
    gdn_control->commit = prod;
    if (do_mtp) {
        const int32_t p0 = in->positions[0];
        for (int32_t j = 0; j < T; ++j) {
            scratch->alignment_ids[j] = j < a ? in->tokens[j + 1] : terminal;
        }
        scratch->bridge_pos = p0 + a;
#pragma unroll
        for (int32_t j = 0; j < kMtpDrafts; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
    }
}

__global__ __launch_bounds__(kThreads) void greedy_decode_1_kernel(
    const float* __restrict__ logits, int32_t vocab, const StepInDev* __restrict__ in,
    StepOutDev* __restrict__ out, StepScratch* __restrict__ scratch,
    const kernels::SamplingConfig* __restrict__ config, int32_t do_mtp) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    logits = kernels::pdl_coherent(logits);
    in     = kernels::pdl_coherent(in);
    __shared__ unsigned long long red[32];
    unsigned long long best = 0ull;
    const int tid = int(threadIdx.x);
    for (int i = tid; i < vocab; i += kThreads) {
        const unsigned long long k = order_key(logits[i], i);
        if (k > best) best = k;
    }
    const unsigned long long win = block_max_key(best, red);
    if (tid != 0) return;
    const int32_t picked = key_id(win);
    out->licensed[0]     = picked;
    out->licensed_count  = 1;
    out->accepted        = 0;
    out->anchor          = picked;
    out->length          = in->length + 1;
    if (config->token_counts) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp) {
        const int32_t p0 = in->positions[0];
        scratch->alignment_ids[0] = picked;
        scratch->bridge_pos = p0;
#pragma unroll
        for (int j = 0; j < kMtpDrafts; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
}

__global__ __launch_bounds__(kThreads) void greedy_verify_accept_kernel(
    const float* __restrict__ logits, int32_t T, int32_t vocab, const StepInDev* __restrict__ in,
    StepOutDev* __restrict__ out, StepScratch* __restrict__ scratch,
    kernels::GdnStepControl* __restrict__ gdn_control,
    const kernels::SamplingConfig* __restrict__ config, int32_t do_mtp) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    logits = kernels::pdl_coherent(logits);
    in     = kernels::pdl_coherent(in);
    __shared__ unsigned long long red[32];
    const int tid = int(threadIdx.x);
    for (int32_t col = 0; col < T; ++col) {
        const float* row = logits + std::size_t(col) * dims::kVocab;
        unsigned long long best = 0ull;
        for (int i = tid; i < vocab; i += kThreads) {
            const unsigned long long k = order_key(row[i], i);
            if (k > best) best = k;
        }
        const unsigned long long win = block_max_key(best, red);
        if (tid == 0) out->target[col] = key_id(win);
        __syncthreads();
    }
    if (tid != 0) return;
    greedy_accept_finish(T, in, out, scratch, gdn_control, config, do_mtp);
}

// Raw-greedy verify from the head's per-chunk top-2 keys: no FP32 logits matrix is touched. The
// chunk maxima are merged in the same key order as the full-row reduction above, so `target` and
// the accepted length are identical.
__global__ __launch_bounds__(kThreads) void greedy_verify_accept_chunks_kernel(
    const kernels::Exl3HeadChunk* __restrict__ chunks, int32_t T, int32_t chunk_count,
    const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
    StepScratch* __restrict__ scratch, kernels::GdnStepControl* __restrict__ gdn_control,
    const kernels::SamplingConfig* __restrict__ config, int32_t do_mtp) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    chunks = kernels::pdl_coherent(chunks);
    in     = kernels::pdl_coherent(in);
    __shared__ unsigned long long red_best[32];
    __shared__ unsigned long long red_second[32];
    const int tid = int(threadIdx.x);
    for (int32_t col = 0; col < T; ++col) {
        const kernels::Exl3HeadChunk* row = chunks + std::size_t(col) * std::size_t(chunk_count);
        unsigned long long best = 0ull, second = 0ull;
        for (int32_t i = tid; i < chunk_count; i += kThreads) {
            kernels::top2_push(best, second, row[i].best);
            kernels::top2_push(best, second, row[i].second);
        }
        kernels::top2_wave(best, second);
        if ((tid & 31) == 0) {
            red_best[tid >> 5]   = best;
            red_second[tid >> 5] = second;
        }
        __syncthreads();
        if (tid < 32) {
            best   = red_best[tid];
            second = red_second[tid];
            kernels::top2_wave(best, second);
        }
        if (tid == 0) {
            out->target[col]     = kernels::top2_key_id(best);
            out->target_gap[col] = kernels::top2_key_value(best) -
                                   kernels::top2_key_value(second);
        }
        __syncthreads();
    }
    if (tid != 0) return;
    greedy_accept_finish(T, in, out, scratch, gdn_control, config, do_mtp);
}

// normalized q it drew from. Used only when QWR_SPEC_SAMPLED=1 and temperature > 0.
__device__ __forceinline__ float uniform01(std::uint64_t seed, std::int32_t pos,
                                           std::int32_t purpose);

__global__ __launch_bounds__(kThreads) void sampled_draft_advance_kernel(
    const float* __restrict__ logits, int32_t vocab, const int32_t* __restrict__ id_map,
    const float* __restrict__ src_hidden, float* __restrict__ dst_hidden,
    StepOutDev* __restrict__ out, StepScratch* __restrict__ scratch,
    const kernels::SamplingConfig* __restrict__ cfg,
    const std::int32_t* __restrict__ position, kernels::DraftDistribution* __restrict__ dist,
    int32_t slot, int32_t fast_topk, int32_t overlay_len) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    logits = kernels::pdl_coherent(logits);
    const int tid = int(threadIdx.x);
    if (src_hidden && dst_hidden) {
        const float4* s = reinterpret_cast<const float4*>(src_hidden);
        float4* d       = reinterpret_cast<float4*>(dst_hidden);
        for (int i = tid; i < dims::kStreamHidden / 4; i += kThreads) d[i] = s[i];
    }
    const kernels::SamplingConfig c = *cfg;
    const std::int32_t* counts = c.token_counts;
    const bool has_pen = c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f;
    const int32_t ov0 = overlay_len > 0 ? scratch->ar_token[0] : -1;
    auto adjusted = [&](int i) {
        float v = logits[i];
        if (!has_pen) return v;
        int cc = counts != nullptr ? counts[i] : 0;
        if (i == ov0) ++cc;
        for (int j = 1; j < overlay_len; ++j) {
            if (scratch->ar_token[j] == i) ++cc;
        }
        if (cc > 0) v -= c.presence_penalty + c.frequency_penalty * float(cc);
        return v;
    };
    if (!(c.temperature > 0.0f)) {
        // Defensive greedy branch (the host routes a zero-temperature config to the greedy kernel).
        __shared__ unsigned long long red[32];
        unsigned long long best = 0ull;
        for (int i = tid; i < vocab; i += kThreads) {
            const unsigned long long k = order_key(adjusted(i), i);
            if (k > best) best = k;
        }
        const unsigned long long win = block_max_key(best, red);
        if (tid != 0) return;
        const int32_t row    = key_id(win);
        const int32_t picked = id_map ? id_map[row] : row;
        out->mtp_drafts[slot]   = picked;
        scratch->ar_token[slot] = picked;
        if (dist) {
            dist->n        = 1;
            dist->ids[0]   = picked;
            dist->probs[0] = 1.0f;
            dist->probs[1] = 0.f;
        }
        return;
    }
    // Same semantic top-20 as the plain sampler (K = 20, top_k >= 20 keeps 20).
    constexpr int K = kernels::kDraftSupport < 20 ? kernels::kDraftSupport : 20;
    __shared__ float sval[kThreads];
    __shared__ std::int32_t sidx[kThreads];
    float vals[K];
    std::int32_t ids[K];
    // QWR_W12_MOON_TREE16: the same exact top-20, but selected with one pass over the vocab and the
    // zero-overhead warp bitonic merge the speculative verifier already uses, instead of K serial
    // full-vocab scans (K = 20) plus K block reductions. Identical support/order (logit descending,
    // lower id first), so the drawn draft token and the exported q are unchanged; only the cost
    // drops. Default off: the master 20-pass loop below stays byte-identical.
    if (fast_topk != 0 && K == 20) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        unsigned long long top20 = 0ull;
        // Uniform trip count across the warp/block: warp-wide ballot/shfl inside the merge needs
        // every lane to reach it, so out-of-range tail lanes contribute a zero key.
        const int trips = (vocab + kThreads - 1) / kThreads;
        for (int t = 0; t < trips; ++t) {
            const int i = t * kThreads + tid;
            const unsigned long long key =
                (i < vocab) ? kernels::sampling_sort_key(adjusted(i), i) : 0ull;
            top20 = kernels::sampling_warp_merge_top20_from32(top20, key, K, lane);
        }
        __shared__ unsigned long long warp_keys[kThreads / 32][K];
        if (lane < K) warp_keys[warp][lane] = top20;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < K) ? warp_keys[0][lane] : 0ull;
            for (int w = 1; w < kThreads / 32; ++w) {
                const unsigned long long cand = (lane < K) ? warp_keys[w][lane] : 0ull;
                merged = kernels::sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < K) {
                sval[lane] = kernels::sampling_key_float(merged);
                sidx[lane] = kernels::sampling_key_index(merged);
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < K; ++k) {
                vals[k] = sval[k];
                ids[k]  = sidx[k];
            }
        }
    } else {
        float prev = INFINITY;
        std::int32_t prev_id = -1;
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY;
            std::int32_t bi = vocab;
            for (int i = tid; i < vocab; i += kThreads) {
                const float v = adjusted(i);
                if ((v < prev || (v == prev && i > prev_id)) &&
                    (v > bv || (v == bv && i < bi))) {
                    bv = v;
                    bi = i;
                }
            }
            sval[tid] = bv;
            sidx[tid] = bi;
            __syncthreads();
            for (int stride = kThreads / 2; stride; stride >>= 1) {
                if (tid < stride) {
                    const float ov = sval[tid + stride];
                    const std::int32_t oi = sidx[tid + stride];
                    if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                        sval[tid] = ov;
                        sidx[tid] = oi;
                    }
                }
                __syncthreads();
            }
            prev    = sval[0];
            prev_id = sidx[0];
            if (tid == 0) {
                vals[k] = prev;
                ids[k]  = prev_id;
            }
            __syncthreads();
        }
    }
    if (tid != 0) return;
    float mx = vals[0];
    for (int k = 1; k < K; ++k) mx = fmaxf(mx, vals[k]);
    const float inv_t = 1.0f / c.temperature;
    float probs[K];
    float z = 0.0f;
    for (int k = 0; k < K; ++k) {
        probs[k] = __expf((vals[k] - mx) * inv_t);
        z += probs[k];
    }
    float maxp = 0.0f;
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
    const float u = uniform01(c.seed, *position, kernels::kSamplePurposeDraft);
    float cdf = 0.0f;
    int pick  = n - 1;
    for (int k = 0; k < n; ++k) {
        cdf += probs[k] / sum;
        if (u < cdf) { pick = k; break; }
    }
    const int32_t row    = ids[pick];
    const int32_t picked = id_map ? id_map[row] : row;
    out->mtp_drafts[slot]   = picked;
    scratch->ar_token[slot] = picked;
    if (dist) {
        dist->n = n;
        if (n == 1) dist->probs[1] = 0.f;
        for (int k = 0; k < n; ++k) {
            const int32_t kr = ids[k];
            dist->ids[k]     = id_map ? id_map[kr] : kr;
            dist->probs[k]   = probs[k] / sum;
        }
    }
}

__global__ __launch_bounds__(kThreads) void greedy_draft_advance_kernel(
    const float* __restrict__ logits, int32_t vocab, const int32_t* __restrict__ id_map,
    const float* __restrict__ src_hidden, float* __restrict__ dst_hidden,
    StepOutDev* __restrict__ out, StepScratch* __restrict__ scratch,
    kernels::DraftDistribution* __restrict__ dist, int32_t slot) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    logits = kernels::pdl_coherent(logits);
    const int tid = int(threadIdx.x);
    if (src_hidden && dst_hidden) {
        const float4* s = reinterpret_cast<const float4*>(src_hidden);
        float4* d       = reinterpret_cast<float4*>(dst_hidden);
        for (int i = tid; i < dims::kStreamHidden / 4; i += kThreads) d[i] = s[i];
    }
    __shared__ unsigned long long red[32];
    unsigned long long best = 0ull;
    for (int i = tid; i < vocab; i += kThreads) {
        const unsigned long long k = order_key(logits[i], i);
        if (k > best) best = k;
    }
    const unsigned long long win = block_max_key(best, red);
    if (tid != 0) return;
    const int32_t row    = key_id(win);
    const int32_t picked = id_map ? id_map[row] : row;
    out->mtp_drafts[slot]   = picked;
    scratch->ar_token[slot] = picked;
    if (dist) dist->n = 0;
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_CM1_POLSKI_MALL: tiled MTP draft selector.
//
// The deployed selector is one 1024-thread CTA per draft slot: the whole draft-head domain (the
// shortlist prefix, or a widened multilingual band) is scanned by a single CU while the rest of the
// chip idles. The tiled variant splits the domain across up to cm1::kTilesMax CTAs, keeps the exact
// warp-bitonic top-20 selection, and lets the last arriving CTA of the launch run the
// normalize/min-p/top-p/draw tail. `sampling_warp_merge_top20[_from32]` is a pure selection network
// whose key already carries the (value, id) total order, so the selected support does not depend on
// the visit order: the drafted token and the exported q are identical to the single-CTA route.
//
// The one semantic difference is opt-in and only reachable through an id remap: penalties and
// tie-breaks are evaluated in *global* id space (id_map[i]), which is what a two-band multilingual
// shortlist needs (a compact band of high Polish BPE ids scored as if it sat in the full 248K head).
// id_map == nullptr keeps the local-id keys of the default route byte for byte.
namespace cm1 {

constexpr int kTilesMax  = 64;
constexpr int kTileItems = 512;  // scan quantum used to size the tile count
constexpr int kThreads   = 256;
constexpr int kWarps     = kThreads / 32;
constexpr int kBits      = 128;             // logits per warp per vector step (4 per lane)
constexpr int kStep      = kThreads * 4;    // logits per block per vector step
constexpr int kSlots     = 8;
constexpr int kCap       = kernels::kSamplerCandidateCap;  // 20

struct Stage {
    unsigned long long keys[kSlots][kTilesMax][kCap];  // per-tile top-20, value/id key order
    std::int32_t arrivals[kSlots];                     // tiles finished per slot (mode 0 only)
};

}  // namespace cm1

// One Stage is ~82 KiB of module .bss: no runtime allocation, so the graph capture never sees a
// malloc. The sampled route runs scan (mode 1) then finalize (mode 2) with a kernel boundary between
// them, so the sampled selection never depends on how the scan CTAs interleaved; mode 0 keeps the
// original single-launch form and resets its arrival counter in the CTA that consumes it.
__device__ cm1::Stage g_cm1_draft_stage;

// QWR_W12_CM1_POLSKI_MALL=1 (or the squad-wide QWR_W12_CITADEL_MTP=1) arms the tiled draft selector.
// Cached once per process: the value must be stable across a HIP-graph capture.
bool cm1_polski_mall_enabled() {
    static const bool on = [] {
        const char* a = std::getenv("QWR_W12_CM1_POLSKI_MALL");
        const char* b = std::getenv("QWR_W12_CITADEL_MTP");
        const bool on_a = a != nullptr && std::atoi(a) != 0;
        const bool on_b = b != nullptr && std::atoi(b) != 0;
        return on_a || on_b;
    }();
    return on;
}

__global__ __launch_bounds__(cm1::kThreads) void sampled_draft_scan_kernel(
    const float* __restrict__ logits, int32_t vocab, const int32_t* __restrict__ id_map,
    const float* __restrict__ src_hidden, float* __restrict__ dst_hidden,
    StepOutDev* __restrict__ out, StepScratch* __restrict__ scratch,
    const kernels::SamplingConfig* __restrict__ cfg,
    const std::int32_t* __restrict__ position, kernels::DraftDistribution* __restrict__ dist,
    int32_t slot, int32_t num_tiles, int32_t tile_len, int32_t mode, bool pair_root,
    bool overlay_b, int32_t overlay_len) {
    kernels::pdl_wait();
    kernels::pdl_trigger();
    logits = kernels::pdl_coherent(logits);
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int tile  = int(blockIdx.x);
    const int vslot = (slot >= 0 && slot < cm1::kSlots) ? int(slot) : 0;
    if (tile == 0 && src_hidden != nullptr && dst_hidden != nullptr) {
        // Same staging copy the single-CTA selector performs; one CTA is enough for 8192 floats.
        const float4* s4 = reinterpret_cast<const float4*>(src_hidden);
        float4* d4       = reinterpret_cast<float4*>(dst_hidden);
        for (int i = tid; i < dims::kStreamHidden / 4; i += cm1::kThreads) d4[i] = s4[i];
    }
    const kernels::SamplingConfig c = *cfg;
    const std::int32_t* counts      = c.token_counts;
    const bool greedy               = !(c.temperature > 0.0f);
    const int cap                   = greedy ? 1 : cm1::kCap;
    const bool has_pen = c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f;
    const int32_t ov0 = overlay_len > 0 ? scratch->ar_token[0] : -1;
    const int t_begin               = tile * tile_len;
    const int t_end                 = min(vocab, t_begin + tile_len);
    // Global id of a local draft-head column: the identity unless a shortlist remap is installed.
    auto gid = [&](int i) { return id_map != nullptr ? static_cast<int>(id_map[i]) : i; };
    auto adjg = [&](float raw, int g) {
        if (!has_pen) { return raw; }
        int cc = counts != nullptr ? counts[g] : 0;
        if (g == ov0) { ++cc; }
        for (int j = 1; j < overlay_len; ++j) {
            if (scratch->ar_token[j] == g) { ++cc; }
        }
        if (cc <= 0) { return raw; }
        return raw - (c.presence_penalty + c.frequency_penalty * float(cc));
    };

    unsigned long long top = 0ull;
    if (greedy) {
        // Defensive greedy branch (the host routes a zero-temperature config to the greedy kernel):
        // per-tile block max, merged across tiles by the finalizer.
        __shared__ unsigned long long red[cm1::kWarps];
        unsigned long long best = 0ull;
        for (int i = t_begin + tid; i < t_end; i += cm1::kThreads) {
            const int g                  = gid(i);
            const unsigned long long key = order_key(adjg(logits[i], g), g);
            if (key > best) best = key;
        }
        best = kernels::sampling_block_max_key(best, red);
        if (tid == 0) g_cm1_draft_stage.keys[vslot][tile][0] = best;
    } else {
        // Vectorized scan: four logits per lane per step (16 B per lane, 512 B per warp
        // instruction) instead of one, so the whole band is read in a quarter of the issues. Every
        // step covers one aligned 128-element chunk, so a short tile vectorizes too; the <= 130
        // element remainder goes through the warp-strided scalar tail.
        const int span      = t_end > t_begin ? (t_end - t_begin) : 0;
        const int vfull_end = t_begin + (((span & ~3) / cm1::kBits) * cm1::kBits);
        for (int v = t_begin + warp * cm1::kBits; v + cm1::kBits <= vfull_end; v += cm1::kStep) {
            const int i          = v + lane * 4;
            const float4 raw     = *reinterpret_cast<const float4*>(logits + i);
            const int g0         = gid(i + 0);
            const int g1         = gid(i + 1);
            const int g2         = gid(i + 2);
            const int g3         = gid(i + 3);
            top = kernels::sampling_warp_merge_top20_from32(
                top, kernels::sampling_sort_key(adjg(raw.x, g0), g0), cap, lane);
            top = kernels::sampling_warp_merge_top20_from32(
                top, kernels::sampling_sort_key(adjg(raw.y, g1), g1), cap, lane);
            top = kernels::sampling_warp_merge_top20_from32(
                top, kernels::sampling_sort_key(adjg(raw.z, g2), g2), cap, lane);
            top = kernels::sampling_warp_merge_top20_from32(
                top, kernels::sampling_sort_key(adjg(raw.w, g3), g3), cap, lane);
        }
        for (int chunk = vfull_end + warp * 32; chunk < t_end; chunk += cm1::kThreads) {
            const int i            = chunk + lane;
            unsigned long long key = 0ull;
            if (i < t_end) {
                const int g = gid(i);
                key         = kernels::sampling_sort_key(adjg(logits[i], g), g);
            }
            top = kernels::sampling_warp_merge_top20_from32(top, key, cap, lane);
        }
        __shared__ unsigned long long sh[cm1::kWarps][cm1::kCap];
        if (lane < cm1::kCap) sh[warp][lane] = top;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < cm1::kCap) ? sh[0][lane] : 0ull;
            for (int w = 1; w < cm1::kWarps; ++w) {
                const unsigned long long cand = (lane < cm1::kCap) ? sh[w][lane] : 0ull;
                merged = kernels::sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cap) g_cm1_draft_stage.keys[vslot][tile][lane] = merged;
        }
    }

    // Phase split (see the launcher): mode 1 is the scan pump - it publishes its tile list and stops,
    // so the lists reach the finalize across a kernel boundary and the merge cannot observe a tile
    // that has not been written yet (the exactness defect of the single-launch sampled form). mode 2
    // is the one-CTA finalize launch: it re-derives tile 0 identically from the same logits and then
    // merges every published list. mode 0 keeps the original single-launch form.
    if (mode == 1) { return; }
    __threadfence();
    __syncthreads();
    __shared__ int is_final;
    if (tid == 0) {
        is_final =
            (mode == 2)
                ? 1
                : ((atomicAdd(&g_cm1_draft_stage.arrivals[vslot], 1) == num_tiles - 1) ? 1 : 0);
    }
    __syncthreads();
    if (is_final == 0) { return; }

    if (greedy) {
        __shared__ unsigned long long red2[cm1::kWarps];
        unsigned long long best =
            (tid < num_tiles) ? g_cm1_draft_stage.keys[vslot][tid][0] : 0ull;
        best = kernels::sampling_block_max_key(best, red2);
        if (tid == 0) {
            const int32_t picked    = key_id(best);
            out->mtp_drafts[slot]   = picked;
            scratch->ar_token[slot] = picked;
            if (dist != nullptr) {
                dist->n        = 1;
                dist->ids[0]   = picked;
                dist->probs[0] = 1.0f;
                dist->probs[1] = 0.f;
            }
            g_cm1_draft_stage.arrivals[vslot] = 0;
        }
        return;
    }

    // Cross-tile merge of the per-tile top-20 lists (eight warps, then one warp merges the eight
    // partials), then the exact sampler tail.
    __shared__ float sval[cm1::kCap];
    __shared__ std::int32_t sidx[cm1::kCap];
    __shared__ unsigned long long fsh[cm1::kWarps][cm1::kCap];
    {
        unsigned long long part = 0ull;
        for (int t = warp; t < num_tiles; t += cm1::kWarps) {
            const unsigned long long cand =
                (lane < cm1::kCap) ? g_cm1_draft_stage.keys[vslot][t][lane] : 0ull;
            part = kernels::sampling_warp_merge_top20(part, cand, lane);
        }
        if (lane < cm1::kCap) fsh[warp][lane] = part;
        __syncthreads();
        if (warp == 0) {
            unsigned long long merged = (lane < cm1::kCap) ? fsh[0][lane] : 0ull;
            for (int w = 1; w < cm1::kWarps; ++w) {
                const unsigned long long cand = (lane < cm1::kCap) ? fsh[w][lane] : 0ull;
                merged = kernels::sampling_warp_merge_top20(merged, cand, lane);
            }
            if (lane < cm1::kCap) {
                sval[lane] = kernels::sampling_key_float(merged);
                sidx[lane] = kernels::sampling_key_index(merged);
            }
        }
    }
    __syncthreads();
    if (tid != 0) { return; }

    if (pair_root && dist && *position < 2044 &&
        (overlay_b || (c.presence_penalty == 0.f && c.frequency_penalty == 0.f)) &&
        sidx[1] >= 0 && sidx[1] < vocab) {
        out->mtp_drafts[slot] = scratch->ar_token[slot] = sidx[0];
        dist->n = 1;
        dist->ids[0] = sidx[0];
        dist->probs[0] = 1.f;
        dist->ids[1] = sidx[1];
        dist->probs[1] = -1.f;
        if (sidx[2] >= 0 && sidx[2] < vocab) {
            dist->ids[2]   = sidx[2];
            dist->probs[2] = -1.f;
        } else {
            dist->probs[2] = 0.f;
        }
        g_cm1_draft_stage.arrivals[vslot] = 0;
        return;
    }
    // --- identical to the single-CTA selector's tail from `constexpr int K = 20` onwards ---
    constexpr int K = cm1::kCap;
    float mx        = sval[0];
    for (int k = 1; k < K; ++k) mx = fmaxf(mx, sval[k]);
    const float inv_t = 1.0f / c.temperature;
    float probs[K];
    float z = 0.0f;
    for (int k = 0; k < K; ++k) {
        probs[k] = __expf((sval[k] - mx) * inv_t);
        z += probs[k];
    }
    float maxp = 0.0f;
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
    const float u = uniform01(c.seed, *position, kernels::kSamplePurposeDraft);
    float cdf     = 0.0f;
    int pick      = n - 1;
    for (int k = 0; k < n; ++k) {
        cdf += probs[k] / sum;
        if (u < cdf) { pick = k; break; }
    }
    const int32_t picked    = sidx[pick];
    out->mtp_drafts[slot]   = picked;
    scratch->ar_token[slot] = picked;
    if (dist) {
        dist->n = n;
        if (n == 1) dist->probs[1] = 0.f;
        for (int k = 0; k < n; ++k) {
            dist->ids[k]   = sidx[k];  // already a global id under the remap contract
            dist->probs[k] = probs[k] / sum;
        }
    }
    g_cm1_draft_stage.arrivals[vslot] = 0;
}

// ---- sampled T=1 ------------------------------------------------------------------------------
// One source of truth for the counter RNG: the plain sampler and the matched-support residual
// sampler both call spec_uniform01 (same seed ^ position<<32 ^ purpose hash, 24-bit draw).
__device__ __forceinline__ float uniform01(std::uint64_t seed, std::int32_t pos,
                                           std::int32_t purpose) {
    return spec::spec_uniform01(seed, pos, purpose);
}

__global__ __launch_bounds__(kThreads) void sample_kernel(const float* __restrict__ logits,
                                                          int32_t vocab,
                                                          const kernels::SamplingConfig* __restrict__ cfg,
                                                          const std::int32_t* __restrict__ position,
                                                          int32_t purpose, std::int32_t* out) {
    __shared__ float sval[kThreads];
    __shared__ std::int32_t sidx[kThreads];
    __shared__ unsigned long long red[32];
    const int tid = int(threadIdx.x);
    const kernels::SamplingConfig c = *cfg;
    const std::int32_t* counts = c.token_counts;
    auto adjusted = [&](int i) {
        float v = logits[i];
        if (counts) {
            const int cc = counts[i];
            if (cc > 0) v -= c.presence_penalty + c.frequency_penalty * float(cc);
        }
        return v;
    };
    if (!(c.temperature > 0.0f)) {
        unsigned long long best = 0ull;
        for (int i = tid; i < vocab; i += kThreads) {
            const unsigned long long k = order_key(adjusted(i), i);
            if (k > best) best = k;
        }
        const unsigned long long win = block_max_key(best, red);
        if (tid == 0) {
            const int32_t picked = key_id(win);
            out[0] = picked;
            if (counts) atomicAdd(&const_cast<std::int32_t*>(counts)[picked], 1);
        }
        return;
    }
    constexpr int K = 20;
    float vals[K];
    std::int32_t ids[K];
    float prev = INFINITY;
    std::int32_t prev_id = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        std::int32_t bi = vocab;
        for (int i = tid; i < vocab; i += kThreads) {
            const float v = adjusted(i);
            if ((v < prev || (v == prev && i > prev_id)) && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
        sval[tid] = bv;
        sidx[tid] = bi;
        __syncthreads();
        for (int stride = kThreads / 2; stride; stride >>= 1) {
            if (tid < stride) {
                const float ov = sval[tid + stride];
                const std::int32_t oi = sidx[tid + stride];
                if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                    sval[tid] = ov;
                    sidx[tid] = oi;
                }
            }
            __syncthreads();
        }
        prev    = sval[0];
        prev_id = sidx[0];
        if (tid == 0) {
            vals[k] = prev;
            ids[k]  = prev_id;
        }
        __syncthreads();
    }
    if (tid != 0) return;
    float mx = vals[0];
    for (int k = 1; k < K; ++k) mx = fmaxf(mx, vals[k]);
    const float inv_t = 1.0f / c.temperature;
    float probs[K];
    float z = 0.0f;
    for (int k = 0; k < K; ++k) {
        probs[k] = __expf((vals[k] - mx) * inv_t);
        z += probs[k];
    }
    float maxp = 0.0f;
    for (int k = 0; k < K; ++k) {
        probs[k] /= z;
        maxp = fmaxf(maxp, probs[k]);
    }
    // min-p, then top-p over the descending list.
    int n = K;
    if (c.min_p > 0.0f) {
        while (n > 1 && probs[n - 1] < c.min_p * maxp) --n;
    }
    if (c.top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 1;
        for (int k = 0; k < n; ++k) {
            cum += probs[k];
            keep = k + 1;
            if (cum >= c.top_p) break;
        }
        n = keep;
    }
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += probs[k];
    const float u = uniform01(c.seed, *position, purpose);
    float cdf = 0.0f;
    std::int32_t picked = ids[n - 1];
    for (int k = 0; k < n; ++k) {
        cdf += probs[k] / sum;
        if (u < cdf) { picked = ids[k]; break; }
    }
    out[0] = picked;
    if (counts) atomicAdd(&const_cast<std::int32_t*>(counts)[picked], 1);
}

// ---- matched-support speculative sampling ------------------------------------------------------
// One workgroup per row: the same exact warp-bitonic top-`cap` merge as the speculative partial
// scan, then the sampler's own normalization on thread 0. The output is the canonical p/q object
// both the verifier and the draft policy can compare.
__global__ __launch_bounds__(kThreads) void spec_build_support_kernel(
    const float* __restrict__ logits, int32_t rows, int32_t row_stride, int32_t vocab,
    const kernels::SamplingConfig* __restrict__ cfg, const std::int32_t* __restrict__ overlay,
    int32_t overlay_len, kernels::DraftDistribution* __restrict__ out) {
    const int row = int(blockIdx.x);
    if (row >= rows) { return; }
    const kernels::SamplingConfig c = *cfg;
    const bool greedy               = !(c.temperature > 0.0f);
    const int cap = greedy ? 1 : spec::spec_candidate_cap(c, vocab);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* x = logits + std::size_t(row) * std::size_t(row_stride);

    // The plain sampler's canonical width is 20; the warp merge below is a top-20 network, so this
    // builder's lane guards are pinned to kTargetSupportCap (independent of kDraftSupport = 32,
    // which is only the proposal/distribution capacity).
    __shared__ unsigned long long warp_keys[kThreads / 32][spec::kTargetSupportCap];
    unsigned long long top = 0ull;
    for (int base = warp * 32; base < vocab; base += kThreads) {
        const int v = base + lane;
        unsigned long long key = 0ull;
        if (v < vocab) {
            const float adjusted = spec::spec_adjusted_logit(x[v], v, c, overlay, overlay_len);
            key                  = spec::spec_order_key(adjusted, v);
        }
        top = kernels::sampling_warp_merge_top20_from32(top, key, cap, lane);
    }
    if (lane < spec::kTargetSupportCap) { warp_keys[warp][lane] = top; }
    __syncthreads();

    __shared__ float support_val[spec::kTargetSupportCap];
    __shared__ std::int32_t support_idx[spec::kTargetSupportCap];
    __shared__ float support_prob[spec::kTargetSupportCap];
    if (warp == 0) {
        unsigned long long merged =
            (lane < spec::kTargetSupportCap) ? warp_keys[0][lane] : 0ull;
        // Keep this loop rolled: unrolling 31 warp merges costs ~14k static instructions for a
        // 31-iteration dynamic loop and thrashes the instruction cache.
        for (int w = 1; w < kThreads / 32; ++w) {
            const unsigned long long cand =
                (lane < spec::kTargetSupportCap) ? warp_keys[w][lane] : 0ull;
            merged = kernels::sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < cap) {
            support_val[lane] = spec::spec_key_value(merged);
            support_idx[lane] = spec::spec_key_id(merged);
        }
    }
    __syncthreads();
    if (tid == 0) {
        spec::spec_normalize_sorted_to(c, support_val, support_idx, cap, support_prob,
                                       out[row]);
    }
}

__global__ __launch_bounds__(32) void spec_build_union_kernel(
    const kernels::DraftDistribution* __restrict__ p,
    const kernels::DraftDistribution* __restrict__ q, SpecCandidateUnion* __restrict__ out,
    int32_t rows) {
    const int row = int(blockIdx.x);
    if (row >= rows || threadIdx.x != 0) { return; }
    spec::spec_union_build(p[row], q[row], out[row]);
}

__global__ void spec_sample_residual_kernel(const SpecCandidateUnion* __restrict__ unions,
                                            int32_t rows, unsigned long long seed,
                                            const std::int32_t* __restrict__ positions,
                                            const std::int32_t* __restrict__ fallback,
                                            std::int32_t* __restrict__ out) {
    const int row = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (row >= rows) { return; }
    const SpecCandidateUnion& u = unions[row];
    const float r = spec::spec_uniform01(seed, positions[row],
                                         kernels::kSamplePurposeSpeculativeCorrection);
    const std::int32_t fb = fallback != nullptr ? fallback[row] : (u.n > 0 ? u.ids[0] : -1);
    out[row]              = spec::spec_pick_residual(u, r, fb);
}

__global__ void ablate_delta_add_kernel(float* __restrict__ X, const float* __restrict__ delta,
                                        const float* __restrict__ dir1,
                                        const float* __restrict__ weight1_ptr,
                                        const float* __restrict__ dir2,
                                        const float* __restrict__ weight2_ptr) {
    const int idx = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float w1 = *weight1_ptr;
    const float w2 = (dir2 && weight2_ptr) ? *weight2_ptr : 0.0f;
    float* xrow    = X + std::size_t(idx) * dims::kHidden;
    const float* drow = delta + std::size_t(idx) * dims::kHidden;
    if (w1 == 0.0f && w2 == 0.0f) {
        for (int d = tid; d < dims::kHidden; d += int(blockDim.x)) xrow[d] += drow[d];
        return;
    }
    float acc1 = 0.0f, acc2 = 0.0f;
    for (int d = tid; d < dims::kHidden; d += int(blockDim.x)) {
        const float v = drow[d];
        if (w1 != 0.0f) acc1 += dir1[d] * v;
        if (w2 != 0.0f) acc2 += dir2[d] * v;
    }
    __shared__ float smem1[256], smem2[256];
    smem1[tid] = acc1;
    smem2[tid] = acc2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) { smem1[tid] += smem1[tid + stride]; smem2[tid] += smem2[tid + stride]; }
        __syncthreads();
    }
    const float s1 = w1 * smem1[0], s2 = w2 * smem2[0];
    for (int d = tid; d < dims::kHidden; d += int(blockDim.x)) {
        float v = drow[d];
        if (w1 != 0.0f) v -= s1 * dir1[d];
        if (w2 != 0.0f) v -= s2 * dir2[d];
        xrow[d] += v;
    }
}

__global__ void log_softmax_topk_kernel(const float* __restrict__ logits, int32_t vocab, int32_t K,
                                        float* __restrict__ out_vals,
                                        std::int32_t* __restrict__ out_ids) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* x = logits + std::size_t(row) * vocab;
    __shared__ float sval[256];
    __shared__ std::int32_t sidx[256];
    float lmax = -INFINITY;
    for (int i = tid; i < vocab; i += 256) lmax = fmaxf(lmax, x[i]);
    sval[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sval[tid] = fmaxf(sval[tid], sval[tid + s]);
        __syncthreads();
    }
    const float rmax = sval[0];
    float lsum = 0.0f;
    for (int i = tid; i < vocab; i += 256) lsum += expf(x[i] - rmax);
    sval[tid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sval[tid] += sval[tid + s];
        __syncthreads();
    }
    const float lse = rmax + logf(sval[0]);
    float prev_val  = INFINITY;
    std::int32_t prev_id = -1;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        std::int32_t bi = vocab;
        for (int i = tid; i < vocab; i += 256) {
            const float v = x[i];
            if ((v < prev_val || (v == prev_val && i > prev_id)) &&
                (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
        sval[tid] = bv;
        sidx[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = sval[tid + s];
                const std::int32_t oi = sidx[tid + s];
                if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                    sval[tid] = ov;
                    sidx[tid] = oi;
                }
            }
            __syncthreads();
        }
        prev_val = sval[0];
        prev_id  = sidx[0];
        if (tid == 0) {
            out_vals[std::size_t(row) * K + k] = prev_val - lse;
            out_ids[std::size_t(row) * K + k]  = prev_id;
        }
        __syncthreads();
    }
}

__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int32_t vocab,
                                          const std::int32_t* __restrict__ ref_ids, int32_t K,
                                          float* __restrict__ out_lp,
                                          std::int32_t* __restrict__ out_argmax) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* x = logits + std::size_t(row) * vocab;
    __shared__ float sval[256];
    __shared__ std::int32_t sidx[256];
    float bv = -INFINITY;
    std::int32_t bi = vocab;
    for (int i = tid; i < vocab; i += 256) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = sval[tid + s];
            const std::int32_t oi = sidx[tid + s];
            if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                sval[tid] = ov; sidx[tid] = oi;
            }
        }
        __syncthreads();
    }
    const float rmax = sval[0];
    if (tid == 0 && out_argmax) out_argmax[row] = sidx[0];
    float lsum = 0.0f;
    for (int i = tid; i < vocab; i += 256) lsum += expf(x[i] - rmax);
    sval[tid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sval[tid] += sval[tid + s];
        __syncthreads();
    }
    const float lse = rmax + logf(sval[0]);
    const std::int32_t* ids = ref_ids + std::size_t(row) * K;
    float* dst = out_lp + std::size_t(row) * K;
    for (int k = tid; k < K; k += 256) dst[k] = x[ids[k]] - lse;
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, hipStream_t s) {
    if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
    copy16_kernel<<<1, 32, 0, s>>>(static_cast<int4*>(dst), static_cast<const int4*>(src),
                                   int(bytes / 16));
    QWR_HIP_CHECK(hipGetLastError());
}
void step_finish_single(const StepInDev* in, StepOutDev* out, hipStream_t s) {
    finish_single_kernel<<<1, 32, 0, s>>>(in, out);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_logit_gaps(const float* logits, std::int32_t rows, StepOutDev* out, hipStream_t s) {
    logit_gaps_kernel<<<unsigned(rows), kThreads, 0, s>>>(logits, out);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, hipStream_t s) {
    set_commit_kernel<<<1, 32, 0, s>>>(out, control);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, hipStream_t s, bool tree4) {
    mtp_transition_kernel<<<1, 32, 0, s>>>(in, out, T, scratch, tree4 ? 1 : 0);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_draft_dist_reset(kernels::DraftDistribution* dist, hipStream_t s) {
    draft_dist_reset_kernel<<<1, 32, 0, s>>>(dist);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, hipStream_t s) {
    select_hidden_kernel<<<4, 256, 0, s>>>(src, out, dst);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_select_mtp_qsa(hip_bfloat16* q, hip_bfloat16* gate, int32_t gate_ld,
                         hip_bfloat16* q_idx, float* inj, const float* x_mtp,
                         const StepOutDev* out, float* x_ar, hipStream_t s, bool tree4,
                         const StepScratch* scratch, std::int32_t tree_base, bool copy_q_idx) {
    // The gate is the q-projection output: ws.q_stage (row stride 8192) on the EXL3 path, or the
    // first 8192 columns of the packed ws.qkv (row stride 9216) on the GGUF path. Only those two
    // staging layouts exist, so reject a mismatched stride instead of reading the wrong row.
    if (gate_ld != dims::kQsaQProjRows && gate_ld != dims::kQsaQkvRows) {
        throw std::invalid_argument(
            "step_select_mtp_qsa: gate row stride must be q_stage 8192 or packed qkv 9216");
    }
    select_mtp_qsa_kernel<<<15, 256, 0, s>>>(q, gate, gate_ld, q_idx, inj, x_mtp, out, x_ar,
                                             tree4 ? 1 : 0, scratch, tree_base,
                                             copy_q_idx ? 1 : 0);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, hipStream_t s) {
    const bool copy = dst != nullptr && src != nullptr;
    ar_advance_kernel<<<copy ? 4 : 1, copy ? 256 : 32, 0, s>>>(src, dst, out, scratch, slot);
    QWR_HIP_CHECK(hipGetLastError());
}

namespace {
// Capture-time switch for the tree-shaped verify body (see step_kernels.h). Plain host state: the
// graph records whichever sequence the flag selects at capture time.
bool g_tree4_verify = false;
}  // namespace

void step_set_tree4_verify(bool on) { g_tree4_verify = on; }
bool step_tree4_verify() { return g_tree4_verify; }

void step_tree4_mirror_idx_row(hip_bfloat16* q_idx, int32_t src_row, int32_t dst_row,
                               hipStream_t s) {
    tree4_mirror_idx_row_kernel<<<1, 32, 0, s>>>(q_idx, src_row, dst_row);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_tree4_sibling_sample(const kernels::DraftDistribution* q0,
                               const std::int32_t* exclude_id, const std::int32_t* position,
                               const kernels::SamplingConfig* config, std::int32_t* out_id,
                               hipStream_t s) {
    static const bool pair = [] {
        const char* v = std::getenv("QWR_ASTRA_PAIR");
        return v && std::atoi(v) == 1;
    }();
    tree4_sibling_sample_kernel<<<1, 32, 0, s>>>(q0, exclude_id, position, config, out_id, pair);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_w18_leftover_sibling_sample(const kernels::DraftDistribution* q0,
                                      const std::int32_t* exclude_id,
                                      const std::int32_t* position,
                                      const kernels::SamplingConfig* config, std::int32_t* out_id,
                                      kernels::DraftDistribution* out_dist, hipStream_t s) {
    w18_leftover_sibling_kernel<<<1, 32, 0, s>>>(q0, exclude_id, position, config, out_id,
                                                 out_dist);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_tree6_siblings_sample(const kernels::DraftDistribution* q0,
                                const std::int32_t* exclude_a, const std::int32_t* position,
                                const kernels::SamplingConfig* config, std::int32_t* out_b,
                                std::int32_t* out_c, hipStream_t s) {
    static const bool triple = [] {
        const char* v = std::getenv("QWR_C14_TREE6_TRIPLE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    tree6_siblings_sample_kernel<<<1, 32, 0, s>>>(q0, exclude_a, position, config, out_b, out_c,
                                                  triple);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_chain6_tail_sample(const kernels::DraftDistribution* q, const std::int32_t* positions,
                             std::int32_t count, const kernels::SamplingConfig* config,
                             std::int32_t* out_drafts, std::int32_t* out_tokens,
                             kernels::DraftDistribution* out_dists, hipStream_t s) {
    chain6_tail_sample_kernel<<<1, 32, 0, s>>>(q, positions, count, config, out_drafts,
                                               out_tokens, out_dists);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_ple_fold_tree4(hip_bfloat16* conv_state, const hip_bfloat16* c_record,
                         const std::int32_t* n_commit, const std::int32_t* branch_mode,
                         int32_t max_commit, hipStream_t s) {
    if (conv_state == nullptr || c_record == nullptr) return;
    constexpr int kThreadsFold = 128;
    constexpr int kChunks      = dims::kStreamHidden / 8;
    const int blocks           = (kChunks + kThreadsFold - 1) / kThreadsFold;
    ple_fold_tree4_kernel<<<blocks, kThreadsFold, 0, s>>>(conv_state, c_record, n_commit,
                                                          branch_mode, max_commit);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_greedy_decode_1(const float* logits, std::int32_t vocab, const StepInDev* in,
                          StepOutDev* out, StepScratch* scratch,
                          const kernels::SamplingConfig* config, bool do_mtp, hipStream_t s) {
    greedy_decode_1_kernel<<<1, kThreads, 0, s>>>(logits, vocab, in, out, scratch, config,
                                                  do_mtp ? 1 : 0);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_greedy_verify_accept(const float* logits, std::int32_t T, std::int32_t vocab,
                               const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp, hipStream_t s) {
    greedy_verify_accept_kernel<<<1, kThreads, 0, s>>>(logits, T, vocab, in, out, scratch,
                                                       gdn_control, config, do_mtp ? 1 : 0);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_greedy_verify_accept_chunks(const kernels::Exl3HeadChunk* chunks, std::int32_t T,
                                      std::int32_t chunk_count, const StepInDev* in,
                                      StepOutDev* out, StepScratch* scratch,
                                      kernels::GdnStepControl* gdn_control,
                                      const kernels::SamplingConfig* config, bool do_mtp,
                                      hipStream_t s) {
    if (chunks == nullptr || chunk_count <= 0) {
        throw std::invalid_argument("step_greedy_verify_accept_chunks: bad chunk buffer");
    }
    greedy_verify_accept_chunks_kernel<<<1, kThreads, 0, s>>>(chunks, T, chunk_count, in, out,
                                                              scratch, gdn_control, config,
                                                              do_mtp ? 1 : 0);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_greedy_draft_advance(const float* logits, std::int32_t vocab, const std::int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist, int32_t slot,
                               hipStream_t s, const kernels::SamplingConfig* config,
                               const std::int32_t* position, bool force_sampled, bool pair_root) {
    // `config` is DEVICE memory (the kernel copies it), so the host must not inspect its fields;
    // the kernel's own temperature check handles the greedy case defensively.
    // QWR_W12_MOON_TREE16=1 replaces the draft sampler's 20 serial full-vocab top-20 scans with one
    // pass + warp bitonic merge (identical support, token and exported q). Default off.
    static const std::int32_t moon_tree16 = [] {
        const char* v = std::getenv("QWR_W12_MOON_TREE16");
        return (v != nullptr && std::atoi(v) != 0) ? std::int32_t{1} : std::int32_t{0};
    }();
    // QWR_W18_DRAFT=1 (default OFF): chained draft slot > 0 includes the pending draft tokens
    // already chosen in this round in the presence/frequency penalty history, matching the target
    // verifier's per-column overlay. This changes only the proposal q (and which token is drawn
    // from it); the exact residual verifier still consumes that same exported q.
    static const std::int32_t w18_overlay = [] {
        const char* v = std::getenv("QWR_W18_DRAFT");
        return (v != nullptr && std::atoi(v) != 0) ? std::int32_t{1} : std::int32_t{0};
    }();
    const int32_t overlay_len =
        (w18_overlay != 0 && slot > 0) ? (slot < kMtpDrafts ? slot : kMtpDrafts) : 0;
    if (config != nullptr && position != nullptr &&
        (force_sampled || step_spec_sampled_enabled())) {
        // QWR_W12_CM1_POLSKI_MALL: tiled scan (up to 64 CTAs) instead of one 1024-thread CTA. Requires
        // a 16 B-aligned row so the float4 scan is legal; tile_len is rounded up to a multiple of four
        // so every vector step starts aligned. Same selection and same tail math, so the drafted token
        // and q are unchanged; default path untouched.
        //
        // Sampled draws run as two launches: the scan pump publishes one top-20 list per tile and the
        // finalize CTA (mode 2) re-merges them after a kernel boundary. That boundary is what makes
        // the sampled support bit-identical to the deployed single-CTA selector - a same-launch
        // cross-CTA handoff of the tile lists is only safe for the degenerate max (greedy) case.
        // The id remap is refused here: the reference selector keys and penalises in *local* row
        // space, and a q drawn in global-id space would no longer be the distribution the verifier
        // accepts against (that is the sampled-mode drift this route used to cause).
        if (cm1_polski_mall_enabled() && id_map == nullptr && logits != nullptr && vocab > 0 &&
            (reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0u) {
            int ntiles = (vocab + cm1::kTileItems - 1) / cm1::kTileItems;
            if (ntiles < 1) ntiles = 1;
            if (ntiles > cm1::kTilesMax) ntiles = cm1::kTilesMax;
            int tile_len = (vocab + ntiles - 1) / ntiles;
            tile_len     = ((tile_len + 3) / 4) * 4;
            ntiles       = (vocab + tile_len - 1) / tile_len;
            if (ntiles > cm1::kTilesMax) ntiles = cm1::kTilesMax;
            sampled_draft_scan_kernel<<<unsigned(ntiles), cm1::kThreads, 0, s>>>(
                logits, vocab, id_map, src_hidden, dst_hidden, out, scratch, config, position,
                dist, slot, ntiles, tile_len, /*mode=*/1, false, false, overlay_len);
            QWR_HIP_CHECK(hipGetLastError());
            static const bool overlay_b = [] {
                const char* v = std::getenv("QWR_ASTRA_OVERLAY");
                return v && std::atoi(v) == 1;
            }();
            sampled_draft_scan_kernel<<<1u, cm1::kThreads, 0, s>>>(
                logits, vocab, id_map, src_hidden, dst_hidden, out, scratch, config, position,
                dist, slot, ntiles, tile_len, /*mode=*/2, pair_root, overlay_b, overlay_len);
            QWR_HIP_CHECK(hipGetLastError());
            return;
        }
        sampled_draft_advance_kernel<<<1, kThreads, 0, s>>>(
            logits, vocab, id_map, src_hidden, dst_hidden, out, scratch, config, position, dist,
            slot, moon_tree16, overlay_len);
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    greedy_draft_advance_kernel<<<1, kThreads, 0, s>>>(logits, vocab, id_map, src_hidden,
                                                       dst_hidden, out, scratch, dist, slot);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_sample(const float* logits, std::int32_t vocab, const kernels::SamplingConfig* config,
                 const std::int32_t* position, std::int32_t purpose, std::int32_t* out,
                 hipStream_t s) {
    sample_kernel<<<1, kThreads, 0, s>>>(logits, vocab, config, position, purpose, out);
    QWR_HIP_CHECK(hipGetLastError());
}

bool step_spec_sampled_enabled() {
    const char* v = std::getenv("QWR_SPEC_SAMPLED");
    return v != nullptr && std::atoi(v) != 0;
}

std::size_t step_spec_support_bytes(std::int32_t rows) {
    if (rows <= 0) { throw std::invalid_argument("step_spec_support_bytes: rows must be > 0"); }
    return sizeof(kernels::DraftDistribution) * static_cast<std::size_t>(rows);
}

std::size_t step_spec_union_bytes(std::int32_t rows) {
    if (rows <= 0) { throw std::invalid_argument("step_spec_union_bytes: rows must be > 0"); }
    return sizeof(SpecCandidateUnion) * static_cast<std::size_t>(rows);
}

void step_spec_build_support(const float* logits, std::int32_t rows, std::int32_t row_stride,
                             std::int32_t vocab, const kernels::SamplingConfig* config,
                             kernels::DraftDistribution* out, const std::int32_t* overlay,
                             std::int32_t overlay_len, hipStream_t s) {
    if (logits == nullptr || config == nullptr || out == nullptr) {
        throw std::invalid_argument("step_spec_build_support: null buffer");
    }
    if (rows <= 0 || vocab <= 0 || row_stride < vocab || overlay_len < 0) {
        throw std::invalid_argument("step_spec_build_support: bad geometry");
    }
    spec_build_support_kernel<<<unsigned(rows), kThreads, 0, s>>>(
        logits, rows, row_stride, vocab, config, overlay, overlay_len, out);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_spec_build_union(const kernels::DraftDistribution* p,
                           const kernels::DraftDistribution* q, SpecCandidateUnion* out,
                           std::int32_t rows, hipStream_t s) {
    if (p == nullptr || q == nullptr || out == nullptr) {
        throw std::invalid_argument("step_spec_build_union: null buffer");
    }
    if (rows <= 0) { throw std::invalid_argument("step_spec_build_union: rows must be > 0"); }
    spec_build_union_kernel<<<unsigned(rows), 32, 0, s>>>(p, q, out, rows);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_spec_sample_residual(const SpecCandidateUnion* unions, std::int32_t rows,
                               unsigned long long seed, const std::int32_t* positions,
                               const std::int32_t* fallback, std::int32_t* out, hipStream_t s) {
    if (unions == nullptr || positions == nullptr || out == nullptr) {
        throw std::invalid_argument("step_spec_sample_residual: null buffer");
    }
    if (rows <= 0) { throw std::invalid_argument("step_spec_sample_residual: rows must be > 0"); }
    const unsigned grid = unsigned((rows + 127) / 128);
    spec_sample_residual_kernel<<<grid, 128, 0, s>>>(unions, rows, seed, positions, fallback, out);
    QWR_HIP_CHECK(hipGetLastError());
}
__global__ void draft_confidence_kernel(const kernels::DraftDistribution* __restrict__ dists,
                                        std::int32_t slots, float* __restrict__ top1_out,
                                        float* __restrict__ entropy_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
    float top1    = 0.0f;
    float entropy = 0.0f;
    if (slots > 0) {
        const kernels::DraftDistribution& q = dists[0];
        const int n = q.n < kernels::kDraftSupport ? q.n : kernels::kDraftSupport;
        if (n <= 1) {
            top1 = 1.0f;
        } else {
            top1 = q.probs[0] > 0.0f ? q.probs[0] : 0.0f;
            for (int j = 0; j < n; ++j) {
                const float p = q.probs[j];
                if (p > 0.0f) entropy -= p * logf(p);
            }
        }
    }
    if (top1_out != nullptr) *top1_out = top1;
    if (entropy_out != nullptr) *entropy_out = entropy;
}

void step_draft_confidence(const kernels::DraftDistribution* dists, std::int32_t slots,
                           float* top1, float* entropy, hipStream_t s) {
    if (dists == nullptr || slots <= 0 || (top1 == nullptr && entropy == nullptr)) { return; }
    draft_confidence_kernel<<<1, 1, 0, s>>>(dists, slots, top1, entropy);
    QWR_HIP_CHECK(hipGetLastError());
}

void step_sample_tiled(const float* logits, std::int32_t vocab,
                       const kernels::SamplingConfig* config, const std::int32_t* position,
                       std::int32_t purpose, std::int32_t* out, void* workspace,
                       std::size_t workspace_bytes, hipStream_t s) {
    // Exactness contract: the tiled route mirrors sample_kernel only for temperature > 0; the
    // caller gates that (the device config cannot be inspected on the host). Tiny test
    // vocabularies and a missing/short workspace stay on the proven single-CTA route.
    if (config == nullptr || vocab <= kernels::kSamplerTileItems || vocab > dims::kVocab ||
        workspace == nullptr ||
        workspace_bytes < kernels::sampling_workspace_bytes(vocab, 1)) {
        step_sample(logits, vocab, config, position, purpose, out, s);
        return;
    }
    kernels::sample_plain_topk(logits, vocab, config, position, purpose, out, workspace,
                               workspace_bytes, s);
}
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, hipStream_t s, const float* dir2, const float* weight2) {
    ablate_delta_add_kernel<<<unsigned(T * dims::kStreams), 256, 0, s>>>(X, delta, dir, weight,
                                                                        dir2, weight2);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab, int32_t K,
                           float* out_vals, std::int32_t* out_ids, hipStream_t s) {
    log_softmax_topk_kernel<<<unsigned(rows), 256, 0, s>>>(logits, vocab, K, out_vals, out_ids);
    QWR_HIP_CHECK(hipGetLastError());
}
void step_log_softmax_gather(const float* logits, std::int32_t rows, std::int32_t vocab,
                             const std::int32_t* ref_ids, int32_t K, float* out_logprobs,
                             std::int32_t* out_argmax, hipStream_t s) {
    log_softmax_gather_kernel<<<unsigned(rows), 256, 0, s>>>(logits, vocab, ref_ids, K,
                                                            out_logprobs, out_argmax);
    QWR_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_INF_MTPGRAPH: MTP merge projection over a shared dense BF16 matrix.
//
// The MTP merge applies the same [kHidden][kHidden] BF16 matrix to `groups` consecutive rows:
// T token rows for fc_embedding and T*kStreams residual-stream rows for fc_hidden (the merge keeps
// the four streams of the target residual, so one token owns four rows). gemv_float_kernel walks
// `for (t = 0; t < tokens; ++t)` and re-reads the whole weight body per row, so a wide verify pays
// 4*T + T weight sweeps of 8 MiB inside one round of MTP drafting.
//
// This kernel keeps the same lane-strided accumulation (lane i, i+32, i+64, ...) and the same
// butterfly warp reduction, but holds one accumulator per row so a single weight pass feeds every
// row. Every output element is therefore bit-identical to the per-row launch it replaces: the
// per-row add sequence, the warp_sum tree (warp_sum4 is documented as the identical pairwise tree
// of four warp_sum calls) and the bf16_from_float store all match gemv_float_kernel + OutBf16.
//
// `streams` is 1 (one row per token) or 4 (the four residual streams of one token, which the
// warp_sum4 tree reduces in six shuffles instead of twenty).

namespace {

constexpr int kMtpFcWarps    = 8;
constexpr int kMtpFcThreads  = kMtpFcWarps * 32;
constexpr int kMtpFcMaxGroup = 8;  // T <= kMtpDrafts + 1 == 8

template <int G, int S>
__launch_bounds__(kMtpFcThreads) __global__ void mtp_fc_rows_kernel(
    const hip_bfloat16* __restrict__ w, const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out, std::int32_t k, std::int32_t n) {
    static_assert(S == 1 || S == 4, "mtp_fc_rows: only the 1- and 4-stream groups exist");
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kMtpFcWarps + warp;
    if (row >= n) return;  // warp-uniform: one warp owns one output row
    const hip_bfloat16* wr = w + static_cast<std::int64_t>(row) * k;
    float acc[G * S];
#pragma unroll
    for (int j = 0; j < G * S; ++j) acc[j] = 0.0f;
    for (std::int32_t i = lane; i < k; i += 32) {
        const float wv = kernels::bf16_to_float_d(wr[i]);
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const std::int64_t r = static_cast<std::int64_t>(g) * S + s;
                acc[g * S + s] += wv * kernels::bf16_to_float_d(x[r * k + i]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if constexpr (S == 4) {
            // Lanes 8*r..8*r+7 receive warp_sum(acc[g*4 + r]).
            const float sum = kernels::warp_sum4(acc[g * 4], acc[g * 4 + 1], acc[g * 4 + 2],
                                                 acc[g * 4 + 3], lane);
            if ((lane & 7) == 0) {
                const std::int64_t r = static_cast<std::int64_t>(g) * 4 + (lane >> 3);
                out[r * n + row] = kernels::bf16_from_float(sum);
            }
        } else {
            const float sum = kernels::warp_sum(acc[g]);
            if (lane == 0) {
                out[static_cast<std::int64_t>(g) * n + row] = kernels::bf16_from_float(sum);
            }
        }
    }
}

// QWR_SUP3_MTP_FC=1 (default OFF): 16 B uint4 coalesced weight + chunked LDS staging for
// mtp_fc_rows (G <= 4, S in {1,4}, k % 256 == 0). Replaces 2-byte scalar BF16 loads with 512 B
// coalesced warp bursts while keeping the exact lane-strided summation order (0/96 bit-identical).
template <int G, int S>
__launch_bounds__(kMtpFcThreads) __global__ void mtp_fc_rows_wide_kernel(
    const hip_bfloat16* __restrict__ w, const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out, std::int32_t k, std::int32_t n) {
    static_assert(S == 1 || S == 4);
    static_assert(G >= 1 && G <= 4);
    constexpr int kRows  = G * S;
    constexpr int kChunk = 256;  // 32 lanes * 8 BF16 (16 B uint4 per lane = 512 B burst)
    __shared__ float sx[kRows][kChunk];
    __shared__ float sw[kMtpFcWarps][kChunk];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kMtpFcWarps + warp;
    const hip_bfloat16* wr = w + static_cast<std::int64_t>(row) * k;

    float acc[kRows];
#pragma unroll
    for (int j = 0; j < kRows; ++j) acc[j] = 0.0f;

    for (std::int32_t base = 0; base < k; base += kChunk) {
        // Cooperatively stage [kRows][kChunk] BF16 -> F32 into LDS using uint4 loads.
        constexpr int kVecPerRow = kChunk / 8;  // 32 uint4 per row
        constexpr int kTotalVec  = kRows * kVecPerRow;
        for (int idx = tid; idx < kTotalVec; idx += kMtpFcThreads) {
            const int r = idx / kVecPerRow;
            const int c = (idx - r * kVecPerRow) * 8;
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(r) * k + base + c);
            auto unpack = [](std::uint32_t u, float& a, float& b) {
                a = __uint_as_float((u & 0xFFFFu) << 16);
                b = __uint_as_float(u & 0xFFFF0000u);
            };
            float f0, f1, f2, f3, f4, f5, f6, f7;
            unpack(raw.x, f0, f1);
            unpack(raw.y, f2, f3);
            unpack(raw.z, f4, f5);
            unpack(raw.w, f6, f7);
            *reinterpret_cast<float4*>(&sx[r][c])     = make_float4(f0, f1, f2, f3);
            *reinterpret_cast<float4*>(&sx[r][c + 4]) = make_float4(f4, f5, f6, f7);
        }
        if (row < n) {
            const uint4 raw = *reinterpret_cast<const uint4*>(wr + base + lane * 8);
            auto unpack = [](std::uint32_t u, float& a, float& b) {
                a = __uint_as_float((u & 0xFFFFu) << 16);
                b = __uint_as_float(u & 0xFFFF0000u);
            };
            float f0, f1, f2, f3, f4, f5, f6, f7;
            unpack(raw.x, f0, f1);
            unpack(raw.y, f2, f3);
            unpack(raw.z, f4, f5);
            unpack(raw.w, f6, f7);
            *reinterpret_cast<float4*>(&sw[warp][lane * 8])     = make_float4(f0, f1, f2, f3);
            *reinterpret_cast<float4*>(&sw[warp][lane * 8 + 4]) = make_float4(f4, f5, f6, f7);
        }
        __syncthreads();
        if (row < n) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int col  = lane + 32 * t;
                const float wv = sw[warp][col];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    acc[r] += wv * sx[r][col];
                }
            }
        }
        __syncthreads();
    }
    if (row >= n) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if constexpr (S == 4) {
            const float sum = kernels::warp_sum4(acc[g * 4], acc[g * 4 + 1], acc[g * 4 + 2],
                                                 acc[g * 4 + 3], lane);
            if ((lane & 7) == 0) {
                const std::int64_t r = static_cast<std::int64_t>(g) * 4 + (lane >> 3);
                out[r * n + row] = kernels::bf16_from_float(sum);
            }
        } else {
            const float sum = kernels::warp_sum(acc[g]);
            if (lane == 0) {
                out[static_cast<std::int64_t>(g) * n + row] = kernels::bf16_from_float(sum);
            }
        }
    }
}

bool sup3_mtp_fc_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_SUP3_MTP_FC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

template <int G, int S>
void launch_mtp_fc(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* out,
                   std::int32_t n, std::int32_t k, hipStream_t s) {
    const unsigned grid = static_cast<unsigned>((n + kMtpFcWarps - 1) / kMtpFcWarps);
    if constexpr (G <= 4) {
        if (sup3_mtp_fc_enabled() && (k % 256) == 0) {
            mtp_fc_rows_wide_kernel<G, S><<<grid, kMtpFcThreads, 0, s>>>(w, x, out, k, n);
            QWR_HIP_CHECK(hipGetLastError());
            return;
        }
    }
    mtp_fc_rows_kernel<G, S><<<grid, kMtpFcThreads, 0, s>>>(w, x, out, k, n);
    QWR_HIP_CHECK(hipGetLastError());
}

bool launch_mtp_fc_rows(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* out,
                        std::int32_t groups, std::int32_t streams, std::int32_t n, std::int32_t k,
                        hipStream_t s) {
#define QWR_MTP_FC_CASE(G)                                                        \
    if (groups == (G)) {                                                          \
        if (streams == 4) {                                                       \
            launch_mtp_fc<G, 4>(w, x, out, n, k, s);                              \
            return true;                                                          \
        }                                                                         \
        if (streams == 1) {                                                       \
            launch_mtp_fc<G, 1>(w, x, out, n, k, s);                              \
            return true;                                                          \
        }                                                                         \
        return false;                                                             \
    }
    QWR_MTP_FC_CASE(1)
    QWR_MTP_FC_CASE(2)
    QWR_MTP_FC_CASE(3)
    QWR_MTP_FC_CASE(4)
    QWR_MTP_FC_CASE(5)
    QWR_MTP_FC_CASE(6)
    QWR_MTP_FC_CASE(7)
    QWR_MTP_FC_CASE(8)
#undef QWR_MTP_FC_CASE
    return false;
}

}  // namespace

bool mtp_fc_rows_supported(std::int32_t groups, std::int32_t streams) {
    return groups >= 1 && groups <= kMtpFcMaxGroup && (streams == 1 || streams == 4);
}

void mtp_fc_rows(kernels::Bf16* out, const kernels::Bf16* x, std::int32_t groups, std::int32_t streams, const kernels::Bf16* w,
                 std::int32_t n, std::int32_t k, hipStream_t s) {
    if (out == nullptr || x == nullptr || w == nullptr || n <= 0 || k <= 0) {
        throw std::invalid_argument("mtp_fc_rows: null buffer or empty geometry");
    }
    if (!launch_mtp_fc_rows(w, x, out, groups, streams, n, k, s)) {
        throw std::invalid_argument("mtp_fc_rows: unsupported groups/streams");
    }
}

}  // namespace qwr::model


