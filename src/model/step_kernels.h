#pragma once

// Device-side glue for decode/verify steps. All fused kernels are single-workgroup (grid = 1):
// gfx1101 does not guarantee cross-CTA co-residency once grid > CUs x waves, so the CUDA port's
// spin barriers are replaced by one 1024-thread workgroup (Q4 blueprint Â§3.5.11).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "core/model_dims.h"
#include "kernels/exl3/exl3.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "qwr/types.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwr::model {

inline constexpr int32_t kStepMaxTokens = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts     = 7;

struct alignas(16) StepInDev {
    std::int32_t tokens[kStepMaxTokens];
    std::int32_t positions[kStepMaxTokens];
    std::int32_t drafts[kStepMaxTokens];
    std::int32_t k;
    std::int32_t length;
    std::uint32_t seq;
    std::int32_t draft_kind;
    std::int32_t ple_history[2];
    std::int32_t pad[2];
};

struct alignas(16) StepOutDev {
    std::int32_t licensed[kStepMaxTokens];
    std::int32_t licensed_count;
    std::int32_t accepted;
    std::int32_t anchor;
    std::int32_t length;
    std::int32_t mtp_drafts[kStepMaxTokens];
    std::int32_t target[kStepMaxTokens];
    float target_gap[kStepMaxTokens];
};

struct alignas(16) StepScratch {
    std::int32_t alignment_ids[kStepMaxTokens];
    std::int32_t mtp_token[kStepMaxTokens];
    std::int32_t ar_positions[kMtpDrafts];
    std::int32_t ar_token[kMtpDrafts];
    std::int32_t bridge_pos;
    std::int32_t accept_done;
    std::int32_t argmax_done[kStepMaxTokens];
    unsigned long long argmax_key[kStepMaxTokens];
    // QWR_MTP_TREE4 (default OFF) branch marker, written on the device by the tree verifier:
    //   0 = the committed path is record columns [0, commit) (branch A, or a non-tree round),
    //   1 = the committed path is columns [0, 3] (branch B: d0_b committed at p0+1).
    // It reaches gdn_fold_tree4 / qsa_commit_tree4 / ple_fold_tree4 and the MTP transition, whose
    // accepted-row index is 3 (not `accepted`) on branch B.
    std::int32_t branch_mode;
    std::int32_t tree_pad;
    // Contiguous drafter positions (p0 + t) for a tree round. The target's tree layout duplicates
    // position p0+1 for slot 3, which the MTP layer's own KV append and indexer cannot express
    // (both assume positions[t] = positions[0] + t), so the drafter batch is laid out
    // consecutively; only the draft proposal (never the emitted stream) sees that layout.
    std::int32_t mtp_positions[kStepMaxTokens];
};

struct alignas(16) StepDraftDists {
    kernels::DraftDistribution bridge[kStepMaxTokens];
    kernels::DraftDistribution next[kStepMaxTokens];
};

// The public ABI header (include/qwr/types.h) duplicates the step-width constants and the
// StepIn/StepOut layout; nothing else ties the two definitions together. A mismatch corrupts the
// mapped step I/O silently, so pin both the width and every array offset here.
static_assert(dims::kMaxStepTokens == qwr::kMaxStepTokens, "step I/O width mismatch");
static_assert(dims::kMaxGraphWidth == qwr::kMaxGraphWidth, "graph width mismatch");
static_assert(sizeof(StepInDev) == sizeof(qwr::StepIn), "StepIn ABI size mismatch");
static_assert(sizeof(StepOutDev) == sizeof(qwr::StepOut), "StepOut ABI size mismatch");
static_assert(alignof(StepInDev) == alignof(qwr::StepIn), "StepIn ABI alignment mismatch");
static_assert(alignof(StepOutDev) == alignof(qwr::StepOut), "StepOut ABI alignment mismatch");
static_assert(offsetof(StepInDev, tokens) == offsetof(qwr::StepIn, tokens), "StepIn.tokens");
static_assert(offsetof(StepInDev, drafts) == offsetof(qwr::StepIn, drafts), "StepIn.drafts");
static_assert(offsetof(StepOutDev, licensed) == offsetof(qwr::StepOut, licensed),
              "StepOut.licensed");
static_assert(offsetof(StepOutDev, mtp_drafts) == offsetof(qwr::StepOut, mtp_drafts),
              "StepOut.mtp_drafts");
static_assert(offsetof(StepOutDev, target_gap) == offsetof(qwr::StepOut, target_gap),
              "StepOut.target_gap");

// ---- matched-support speculative sampling -----------------------------------------------------
//
// Exact stochastic verification needs the target p and the draft q to be the *same kind of object*:
// a deterministic top-k truncation, exponentiated at `temperature`, pruned by min_p/top_p, and
// renormalized so each support sums to one. `kernels::DraftDistribution` is already that object
// (sorted ids/probs, capacity kDraftSupport = 32), so it is reused here rather than introducing a
// second layout. The target p is always truncated to kTargetSupportCap = 20 (the plain T=1
// sampler's fixed width); a proposal q may retain up to kProposalSupportCap = 32 candidates. The
// sorted union and residual live in `SpecCandidateUnion` (up to 52 ids).
//
// Exactness condition (see WAVE_W4_SPEC_C.md): if p and q are built by `spec_normalize_sorted`
// from identical truncation rules, d ~ q, and u is independent of d, then
//   P(X=x) = q(x) min(1, p(x)/q(x)) + TV(p,q) * max(0, p(x)-q(x)) / TV(p,q) = p(x).
// q may have support outside p (those ids enter the union with p = 0 and residual 0); p may have
// support outside q (residual = p there). The fixed-draft contract q = delta_d is the point-mass
// case. This is the residual sampler of Leviathan et al. with the plain sampler's counter RNG.
//
// Everything below is inert unless a caller invokes it; existing greedy/sampling kernels are
// unchanged (the helpers are the opt-in surface for QWR_SPEC_SAMPLED / verifier/policy owners).

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#    define QWR_STEP_SPEC_HD __host__ __device__
#else
#    define QWR_STEP_SPEC_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#    define QWR_STEP_SPEC_EXP(x) __expf(x)
#else
#    define QWR_STEP_SPEC_EXP(x) std::exp(x)
#endif

namespace spec {

// The plain T=1 sampler always ranks K = 20 candidates and ignores top_k; the verifier's p must use
// the same width, independent of the request's top_k. A proposal q is consumed as the distribution
// the draft was actually drawn from, so its capacity is the selector's 32 (kDraftSupport).
inline constexpr std::int32_t kTargetSupportCap   = 20;
inline constexpr std::int32_t kProposalSupportCap = kernels::kDraftSupport;  // 32
inline constexpr std::int32_t kSupportCap         = kProposalSupportCap;     // scratch capacity
inline constexpr std::int32_t kUnionCap = kTargetSupportCap + kProposalSupportCap;  // 52

// Deterministic total order identical to the sampler's top-k selection: score descending, lower id
// wins numeric ties, +0 and -0 compare equal. Key zero is the sentinel below every finite pair.
QWR_STEP_SPEC_HD inline std::uint32_t spec_float_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(v);
#else
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

QWR_STEP_SPEC_HD inline float spec_bits_float(std::uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

QWR_STEP_SPEC_HD inline std::uint64_t spec_order_key(float value, std::int32_t id) {
    if (id == INT_MAX) { return 0; }
    if (value == 0.0f) { value = 0.0f; }
    const std::uint32_t bits    = spec_float_bits(value);
    const std::uint32_t ordered = (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<std::uint64_t>(ordered) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

QWR_STEP_SPEC_HD inline float spec_key_value(std::uint64_t key) {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits =
        (ordered & 0x80000000u) != 0 ? (ordered ^ 0x80000000u) : ~ordered;
    return spec_bits_float(bits);
}

QWR_STEP_SPEC_HD inline std::int32_t spec_key_id(std::uint64_t key) {
    if (key == 0) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

// The plain sampler's counter RNG: one pure draw from (seed, absolute position, purpose). There is
// exactly one implementation in the tree, kernels::spec_uniform (head/head.h); the verifier and
// this model-side helper share it so a fully accepted speculative bonus token is bit-identical to
// the plain T=1 draw at the same seed/position. The residual/accept/bonus draws use
// kSamplePurposeSpeculative{Correction,Accept,Bonus} at the produced token's absolute position.
QWR_STEP_SPEC_HD inline std::uint64_t spec_splitmix64(std::uint64_t state) {
    return kernels::spec_splitmix64(state);
}

QWR_STEP_SPEC_HD inline float spec_uniform01(std::uint64_t seed, std::int32_t pos,
                                             std::int32_t purpose) {
    return kernels::spec_uniform(seed, pos, purpose);
}

// top_k candidate count for the matched builder. The plain sampler's semantic width is fixed at 20
// (it ignores top_k), so this never widens past kTargetSupportCap; top_k < 20 narrows it only for
// callers that are intentionally building a narrower experimental support. The verifier's p
// ignores top_k entirely and always uses 20.
QWR_STEP_SPEC_HD inline std::int32_t spec_candidate_cap(const kernels::SamplingConfig& cfg,
                                                        std::int32_t vocab) {
    std::int32_t cap = kTargetSupportCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap < 1 ? 1 : cap;
}

// Presence/frequency adjustment exactly as `sample_kernel` performs it (combined subtract), with
// the verifier's optional round-local count overlay for tokens already emitted in this round.
QWR_STEP_SPEC_HD inline float spec_adjusted_logit(float raw, std::int32_t v,
                                                  const kernels::SamplingConfig& cfg,
                                                  const std::int32_t* overlay = nullptr,
                                                  std::int32_t overlay_len = 0) {
    float x = raw;
    if (cfg.presence_penalty == 0.0f && cfg.frequency_penalty == 0.0f) { return x; }
    std::int32_t count = cfg.token_counts != nullptr ? cfg.token_counts[v] : 0;
    if (overlay != nullptr) {
        for (std::int32_t j = 0; j < overlay_len; ++j) {
            if (overlay[j] == v) { ++count; }
        }
    }
    if (count > 0) {
        x -= cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(count);
    }
    return x;
}

// Turns sorted top-k values/ids (score descending, lower id on ties) into the normalized support.
// Same arithmetic order as `sample_kernel`: exp((v - max) / T), divide by the top-k sum, min_p
// (relative to max), then top_p over the descending list, then renormalize. This is the single
// temperature/truncation path for both sides of a round: pass n = kTargetSupportCap for the target
// p, or n = kProposalSupportCap (32) for a proposal q built from a wide selector. The output support
// may be shorter after min_p/top_p. `probs` is caller scratch (kSupportCap floats): the device
// builder passes shared memory so the kernel carries no per-thread private array.
QWR_STEP_SPEC_HD inline void spec_normalize_sorted_to(const kernels::SamplingConfig& cfg,
                                                      const float* vals,
                                                      const std::int32_t* ids, std::int32_t n,
                                                      float* probs,
                                                      kernels::DraftDistribution& out) {
    out.n = 0;
    if (n <= 0) { return; }
    if (n > kProposalSupportCap) { n = kProposalSupportCap; }
    if (!(cfg.temperature > 0.0f)) {
        out.n       = 1;
        out.ids[0]  = ids[0];
        out.probs[0] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / cfg.temperature;
    const float mx    = vals[0];
    float sum = 0.0f;
    for (std::int32_t k = 0; k < n; ++k) {
        probs[k] = QWR_STEP_SPEC_EXP((vals[k] - mx) * inv_t);
        sum += probs[k];
    }
    float maxp = 0.0f;
    for (std::int32_t k = 0; k < n; ++k) {
        probs[k] /= sum;
        maxp = probs[k] > maxp ? probs[k] : maxp;
    }
    std::int32_t support = n;
    if (cfg.min_p > 0.0f) {
        while (support > 1 && probs[support - 1] < cfg.min_p * maxp) { --support; }
    }
    if (cfg.top_p < 1.0f) {
        float cum = 0.0f;
        std::int32_t keep = 1;
        for (std::int32_t k = 0; k < support; ++k) {
            cum += probs[k];
            keep = k + 1;
            if (cum >= cfg.top_p) { break; }
        }
        support = keep;
    }
    float keep_sum = 0.0f;
    for (std::int32_t k = 0; k < support; ++k) { keep_sum += probs[k]; }
    out.n = support;
    for (std::int32_t k = 0; k < support; ++k) {
        out.ids[k]   = ids[k];
        out.probs[k] = probs[k] / keep_sum;
    }
}

QWR_STEP_SPEC_HD inline void spec_normalize_sorted(const kernels::SamplingConfig& cfg,
                                                   const float* vals, const std::int32_t* ids,
                                                   std::int32_t n,
                                                   kernels::DraftDistribution& out) {
    float probs[kSupportCap];
    spec_normalize_sorted_to(cfg, vals, ids, n, probs, out);
}

// Matched target/proposal builders. Both apply the *same* pipeline: keep the top
// kTargetSupportCap=20 scores (the plain sampler's fixed width), scale by 1/T, min_p/top_p prune,
// renormalize. The target builder must be used for p; the proposal builder must be used by the
// drafter when it has candidate logits, so the q it draws from and exports is already the object
// the verifier consumes (a proposal q that is not the draw distribution cannot be corrected
// exactly by a post-hoc truncation). `ids`/`vals` must be sorted descending with the lower id on
// ties, which the selector's order key produces.
QWR_STEP_SPEC_HD inline void spec_build_matched_target(const kernels::SamplingConfig& cfg,
                                                       const float* vals, const std::int32_t* ids,
                                                       std::int32_t n,
                                                       kernels::DraftDistribution& out) {
    std::int32_t cap = n < kTargetSupportCap ? n : kTargetSupportCap;
    spec_normalize_sorted(cfg, vals, ids, cap, out);
}

QWR_STEP_SPEC_HD inline void spec_build_matched_proposal(const kernels::SamplingConfig& cfg,
                                                         const float* vals, const std::int32_t* ids,
                                                         std::int32_t n,
                                                         kernels::DraftDistribution& out) {
    std::int32_t cap = n < kTargetSupportCap ? n : kTargetSupportCap;
    spec_normalize_sorted(cfg, vals, ids, cap, out);
}

QWR_STEP_SPEC_HD inline std::int32_t spec_support_find(const kernels::DraftDistribution& d,
                                                       std::int32_t id) {
    const std::int32_t n = d.n < kProposalSupportCap ? d.n : kProposalSupportCap;
    for (std::int32_t j = 0; j < n; ++j) {
        if (d.ids[j] == id) { return j; }
    }
    return -1;
}

// Proposal contract shared by the verifier and the tests (WAVE W5 Â§4): n in [1,32], ids distinct,
// probabilities strictly positive, descending, and summing to one within float tolerance. A
// distribution that fails this was not the distribution the draft was drawn from, so exactness is
// not defined; the verifier rejects such a draft instead of silently renormalizing it.
QWR_STEP_SPEC_HD inline bool spec_support_valid(const kernels::DraftDistribution& d,
                                                float sum_tol = 2.0e-4f) {
    if (d.n < 1 || d.n > kProposalSupportCap) { return false; }
    float sum = 0.0f;
    for (std::int32_t j = 0; j < d.n; ++j) {
        const float p = d.probs[j];
        if (!(p > 0.0f) || !(p <= 1.0f)) { return false; }
        if (j > 0 && p > d.probs[j - 1]) { return false; }
        for (std::int32_t t = 0; t < j; ++t) {
            if (d.ids[t] == d.ids[j]) { return false; }
        }
        sum += p;
    }
    return sum > 1.0f - sum_tol && sum < 1.0f + sum_tol;
}

QWR_STEP_SPEC_HD inline float spec_support_prob(const kernels::DraftDistribution& d,
                                                std::int32_t id) {
    const std::int32_t j = spec_support_find(d, id);
    return j >= 0 ? d.probs[j] : 0.0f;
}

// The fixed-draft contract: q = delta_id (the greedy drafter's one-hot distribution).
QWR_STEP_SPEC_HD inline void spec_point_mass(std::int32_t id,
                                             kernels::DraftDistribution& out) {
    out.n       = 1;
    out.ids[0]  = id;
    out.probs[0] = 1.0f;
}

// The inverse-CDF draw over one normalized support, identical to sample_kernel's pick (probs are
// already divided by the support sum). `u` must be in [0,1); returns -1 for an empty support.
QWR_STEP_SPEC_HD inline std::int32_t spec_pick_support(const kernels::DraftDistribution& d,
                                                       float u) {
    const std::int32_t n = d.n < kProposalSupportCap ? d.n : kProposalSupportCap;
    if (n <= 0) { return -1; }
    float cdf = 0.0f;
    std::int32_t picked = d.ids[n - 1];
    for (std::int32_t j = 0; j < n; ++j) {
        cdf += d.probs[j];
        if (u < cdf) {
            picked = d.ids[j];
            break;
        }
    }
    return picked;
}

// Draw from a support with the plain sampler's key discipline (draft proposals use kSamplePurpose-
// Draft, the bonus token uses kSamplePurposeSpeculativeBonus at the produced position).
QWR_STEP_SPEC_HD inline std::int32_t spec_sample_support(const kernels::DraftDistribution& d,
                                                         std::uint64_t seed, std::int32_t pos,
                                                         std::int32_t purpose) {
    return spec_pick_support(d, spec_uniform01(seed, pos, purpose));
}

// Deterministic sorted candidate union of p and q. Every id appears once, ordered by descending
// (p+q) with the lower id on exact ties; p/q are looked up from the two supports and default to 0.
// `residual[]` is max(0, p-q) renormalized by its own mass (TV(p,q)), so it sums to 1 when q != p.
// q ids outside p are retained (p = 0) so the union is a complete support for the residual; their
// residual is exactly 0. When p == q the mass is 0 and every residual entry is 0.
struct alignas(16) SpecCandidateUnion {
    std::int32_t n             = 0;
    float residual_mass        = 0.0f;
    std::int32_t ids[kUnionCap]      = {};
    float p[kUnionCap]               = {};
    float q[kUnionCap]               = {};
    float residual[kUnionCap]        = {};
};

QWR_STEP_SPEC_HD inline std::int32_t spec_union_find(const SpecCandidateUnion& u,
                                                     std::int32_t id) {
    const std::int32_t n = u.n < kUnionCap ? u.n : kUnionCap;
    for (std::int32_t j = 0; j < n; ++j) {
        if (u.ids[j] == id) { return j; }
    }
    return -1;
}

QWR_STEP_SPEC_HD inline void spec_union_add(SpecCandidateUnion& out, std::int32_t id, float pv,
                                            float qv) {
    if (out.n >= kUnionCap) { return; }
    out.ids[out.n] = id;
    out.p[out.n]   = pv;
    out.q[out.n]   = qv;
    ++out.n;
}

QWR_STEP_SPEC_HD inline void spec_union_build(const kernels::DraftDistribution& p,
                                              const kernels::DraftDistribution& q,
                                              SpecCandidateUnion& out) {
    out.n             = 0;
    out.residual_mass = 0.0f;
    const std::int32_t pn = p.n < kProposalSupportCap ? p.n : kProposalSupportCap;
    const std::int32_t qn = q.n < kProposalSupportCap ? q.n : kProposalSupportCap;
    for (std::int32_t j = 0; j < pn; ++j) {
        spec_union_add(out, p.ids[j], p.probs[j], spec_support_prob(q, p.ids[j]));
    }
    for (std::int32_t j = 0; j < qn; ++j) {
        if (spec_union_find(out, q.ids[j]) < 0) {
            spec_union_add(out, q.ids[j], spec_support_prob(p, q.ids[j]), q.probs[j]);
        }
    }
    // Insertion sort by descending combined mass, lower id on an exact tie. n <= p(20)+q(32)=52.
    for (std::int32_t i = 1; i < out.n; ++i) {
        const std::int32_t id = out.ids[i];
        const float pv        = out.p[i];
        const float qv        = out.q[i];
        const float score     = pv + qv;
        std::int32_t j        = i - 1;
        while (j >= 0 &&
               (out.p[j] + out.q[j] < score ||
                (out.p[j] + out.q[j] == score && out.ids[j] > id))) {
            out.ids[j + 1] = out.ids[j];
            out.p[j + 1]   = out.p[j];
            out.q[j + 1]   = out.q[j];
            --j;
        }
        out.ids[j + 1] = id;
        out.p[j + 1]   = pv;
        out.q[j + 1]   = qv;
    }
    float mass = 0.0f;
    for (std::int32_t j = 0; j < out.n; ++j) {
        const float rv = out.p[j] - out.q[j];
        out.residual[j] = rv > 0.0f ? rv : 0.0f;
        mass += out.residual[j];
    }
    out.residual_mass = mass;
    if (mass > 0.0f) {
        const float inv = 1.0f / mass;
        for (std::int32_t j = 0; j < out.n; ++j) { out.residual[j] *= inv; }
    } else {
        for (std::int32_t j = 0; j < out.n; ++j) { out.residual[j] = 0.0f; }
    }
}

// Inverse-CDF draw from the normalized residual max(0,p-q)/Z. `fallback` is returned when Z == 0
// (p == q: the residual is empty and the caller must not reach this branch). The draw is
// r < cumulative, the same strict comparison the plain sampler uses.
QWR_STEP_SPEC_HD inline std::int32_t spec_pick_residual(const SpecCandidateUnion& u, float r,
                                                        std::int32_t fallback) {
    if (!(u.residual_mass > 0.0f)) { return fallback; }
    float cdf = 0.0f;
    std::int32_t picked = fallback;
    for (std::int32_t j = 0; j < u.n; ++j) {
        if (!(u.residual[j] > 0.0f)) { continue; }
        cdf += u.residual[j];
        picked = u.ids[j];
        if (r < cdf) { return picked; }
    }
    return picked;
}

// Exact acceptance test: accept with probability min(1, p(d)/q(d)) via u*q(d) < p(d). For q(d)=0
// the ratio is +inf and the token is always accepted (unreachable under matched sampling, kept
// well-defined for hand-built supports).
QWR_STEP_SPEC_HD inline bool spec_accept_token(float pd, float qd, float u) {
    return u * qd < pd;
}

}  // namespace spec

using SpecCandidateUnion = spec::SpecCandidateUnion;

#undef QWR_STEP_SPEC_EXP
#undef QWR_STEP_SPEC_HD

void step_copy(void* dst, const void* src, std::size_t bytes, hipStream_t s);
void step_tick(std::uint64_t* dst, hipStream_t s);
void step_finish_single(const StepInDev* in, StepOutDev* out, hipStream_t s);
void step_logit_gaps(const float* logits, std::int32_t rows, StepOutDev* out, hipStream_t s);
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, hipStream_t s);
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, std::int32_t T,
                         StepScratch* scratch, hipStream_t s, bool tree4 = false);
void step_draft_dist_reset(kernels::DraftDistribution* dist, hipStream_t s);
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, hipStream_t s);
// Select accepted row A of the MTP QSA staging (X_mtp -> x_ar, plus q/gate/q_idx rows and inj[A]
// -> row 0) so the MTP indexer, attention and w.o finish at T=1. `gate` is the q-projection
// output and `gate_ld` its row stride: ws.q_stage with 8192 (EXL3; the only buffer that path
// writes) or the packed ws.qkv with 9216 (GGUF; its first 8192 columns are the same gate).
void step_select_mtp_qsa(hip_bfloat16* q, hip_bfloat16* gate, std::int32_t gate_ld,
                         hip_bfloat16* q_idx, float* inj, const float* x_mtp,
                         const StepOutDev* out, float* x_ar, hipStream_t s, bool tree4 = false,
                         const StepScratch* scratch = nullptr, std::int32_t tree_base = 3,
                         bool copy_q_idx = true);
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     std::int32_t slot, hipStream_t s);

// ---- QWR_MTP_TREE4 (default OFF): exact T=4 two-branch tree --------------------------------
//
// Host-side, capture-time switch. The verify body builds a different kernel sequence for the tree
// round (tree-aware GDN/QSA verify, replicate-row QSA indexer, staged KV row), so the flag is set
// immediately before the 40-layer body of a sampled T=4 tree round and cleared right after it. It is
// a plain host bool (capture records the sequence it selects); every other width/mode sees the
// unmodified master sequence.
void step_set_tree4_verify(bool on);
[[nodiscard]] bool step_tree4_verify();

// Slot 3 shares slot 1's query position (p0+1), so it must attend the same key range. Scoring row
// 1's rotated indexer query a second time reproduces row 1's block selection exactly (the selection
// is a pure function of the query row, the block keys and the position), which is what the staged
// row needs; the copy is 1 KiB of q_idx.
void step_tree4_mirror_idx_row(hip_bfloat16* q_idx, std::int32_t src_row, std::int32_t dst_row,
                               hipStream_t s);

// Second root-level sibling: draw d0_b ~ q0 \ {d0_a} from the *same* MTP distribution that produced
// d0_a (zero extra MTP layer calls). q0 is already normalized, so the renormalized support is
// q0(x) / (1 - q0(d0_a)) for x != d0_a, and the inverse-CDF pick uses the counter RNG at the
// proposal's absolute position with kSamplePurposeSpeculativeBonus (a key the exact verifier never
// consumes). `out_id` receives the sibling draft.
void step_tree4_sibling_sample(const kernels::DraftDistribution* q0, const std::int32_t* exclude_id,
                               const std::int32_t* position,
                               const kernels::SamplingConfig* config, std::int32_t* out_id,
                               hipStream_t s);

// QWR_W18_WILDCARD=1 (default OFF): leftover-tail sibling proposal. The sibling is drawn from a
// normalized, tail-flattened view of q0 conditioned on excluding d0_a (q_s ~ q0(x)^0.5, x != d0_a)
// instead of the sharp q0 \ {d0_a}. The exact same q_s is exported to `out_dist` for the verifier,
// so rejection against the conditional target residual is corrected exactly and costs no extra pass.
void step_w18_leftover_sibling_sample(const kernels::DraftDistribution* q0,
                                      const std::int32_t* exclude_id,
                                      const std::int32_t* position,
                                      const kernels::SamplingConfig* config, std::int32_t* out_id,
                                      kernels::DraftDistribution* out_dist, hipStream_t s);

// Two additional root-level siblings from q0 without extra MTP passes:
// d0_b ~ q0 \ {d0_a}, d0_c ~ q0 \ {d0_a, d0_b}.
void step_tree6_siblings_sample(const kernels::DraftDistribution* q0,
                                const std::int32_t* exclude_a, const std::int32_t* position,
                                const kernels::SamplingConfig* config, std::int32_t* out_b,
                                std::int32_t* out_c, hipStream_t s);

// QWR_W20_CHAIN6_SHALLOW=1 / QWR_W20_CHAIN6_TAIL=<n>: draw `count` chain tail drafts
// independently from the snapshot distribution `q` (the last real chain distribution). Uses the
// draft-sampler RNG key (seed, positions[j], kSamplePurposeDraft), writes out_drafts[j] and
// out_tokens[j], and exports `q` into out_dists[j] so the exact verifier sees qpair == proposal q
// for every tail slot. Draws are independent (no exclusion of earlier drafts), keeping q intact.
void step_chain6_tail_sample(const kernels::DraftDistribution* q, const std::int32_t* positions,
                             std::int32_t count, const kernels::SamplingConfig* config,
                             std::int32_t* out_drafts, std::int32_t* out_tokens,
                             kernels::DraftDistribution* out_dists, hipStream_t s);

// PLE conv-state fold for a tree round: n = clamp(*n_commit, 0, max_commit) rows of c_record are
// committed. branch_mode == 0 folds rows [0, n) exactly like ple_fold; branch_mode == 1 folds
// record rows [0, 3] (slot 0 at p0, slot 3 = d0_b at p0+1) — the non-contiguous committed path of
// branch B, which the deployed fold cannot express because it always takes a prefix.
void step_ple_fold_tree4(hip_bfloat16* conv_state, const hip_bfloat16* c_record,
                         const std::int32_t* n_commit, const std::int32_t* branch_mode,
                         std::int32_t max_commit, hipStream_t s);

// Fused raw-greedy T=1 argmax + finish (+ optional MTP transition), one workgroup.
void step_greedy_decode_1(const float* logits, std::int32_t vocab, const StepInDev* in,
                          StepOutDev* out, StepScratch* scratch,
                          const kernels::SamplingConfig* config, bool do_mtp_transition,
                          hipStream_t s);
// Fused raw-greedy verify argmax + accept + length + GDN commit (+ MTP transition), one workgroup.
void step_greedy_verify_accept(const float* logits, std::int32_t T, std::int32_t vocab,
                               const StepInDev* in, StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               hipStream_t s);
// Same accept/length/GDN commit, but the argmax comes from the lm_head's per-(row, 128-column)
// top-2 keys instead of an FP32 logits matrix: the tail never materializes [T][vocab] logits.
void step_greedy_verify_accept_chunks(const kernels::Exl3HeadChunk* chunks, std::int32_t T,
                                      std::int32_t chunk_count, const StepInDev* in,
                                      StepOutDev* out, StepScratch* scratch,
                                      kernels::GdnStepControl* gdn_control,
                                      const kernels::SamplingConfig* config,
                                      bool do_mtp_transition, hipStream_t s);
// Fused raw-greedy draft argmax + optional hidden copy + ar_advance, one workgroup.
// Gate-off (default) is the legacy greedy walk, byte-identical. When QWR_SPEC_SAMPLED=1 (or
// `force_sampled` is set) and both `config` and `position` are non-null (config is DEVICE memory
// and is only read by the kernel), the draft is drawn from the plain sampler's exact top-20 q
// (temperature, presence/frequency penalties, min_p/top_p) and that q (normalized, descending) is
// exported to `dist`; `position` keys the deterministic draw with kSamplePurposeDraft. With the
// gate on but a greedy config, the kernel takes its greedy branch and `dist` is an explicit point
// mass (n = 1) instead of n = 0. `force_sampled` is for callers that armed exact verification
// without QWR_SPEC_SAMPLED (sampled MTP under QWR_MTP). With QWR_W18_DRAFT=1 (default OFF), a
// draft for slot > 0 counts pending ar_token[0..slot-1] in penalty history, matching the target
// verifier's round-local column overlay; q is still exported verbatim for exact residual checks.
void step_greedy_draft_advance(const float* logits, std::int32_t vocab, const std::int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               std::int32_t slot, hipStream_t s,
                               const kernels::SamplingConfig* config = nullptr,
                               const std::int32_t* position = nullptr,
                               bool force_sampled = false, bool pair_root = false);

// Sampled T=1 decode (temperature > 0): top-20 exact, min-p/top-p, counter RNG. One workgroup.
void step_sample(const float* logits, std::int32_t vocab, const kernels::SamplingConfig* config,
                 const std::int32_t* position, std::int32_t purpose, std::int32_t* out,
                 hipStream_t s);

// Token-identical tiled replacement for step_sample on the T=1 decode point: one coalesced
// vocabulary pass (<=64 CTAs) + one finalize CTA instead of 20 serial full-vocab passes. Call
// only when the host config has temperature > 0 (the caller knows; the config pointer is
// device-resident). Falls back to step_sample for vocab <= 256 or a missing/short workspace.
void step_sample_tiled(const float* logits, std::int32_t vocab,
                       const kernels::SamplingConfig* config, const std::int32_t* position,
                       std::int32_t purpose, std::int32_t* out, void* workspace,
                       std::size_t workspace_bytes, hipStream_t s);

// ---- matched-support speculative sampling (opt-in; only callers behind QWR_SPEC_SAMPLED) ---------
//
// `step_spec_sampled_enabled` reads QWR_SPEC_SAMPLED (default off) so the verifier and the engine
// policy share one gate. The helpers themselves have no effect unless called.
[[nodiscard]] bool step_spec_sampled_enabled();

// One kernels::DraftDistribution per row (32-slot capacity, n <= 20 for a matched target builder).
// Union workspace is one SpecCandidateUnion per row (52 slots).
[[nodiscard]] std::size_t step_spec_support_bytes(std::int32_t rows);
[[nodiscard]] std::size_t step_spec_union_bytes(std::int32_t rows);

// Builds the deterministic top-k -> exp/T -> min_p/top_p -> renormalize support for `rows` logit
// rows in one launch (one 1024-thread workgroup per row). `overlay` carries the round-local token
// counts for tokens already emitted in the current speculative round. Supports any row stride;
// only vocabulary ids < `vocab` participate. `config` is a device pointer (HIP-graph capturable).
// This is the canonical builder for BOTH sides of a round: target p and (with the drafter's own
// logits) proposal q must be built here with the same SamplingConfig so temperature, top_k=20,
// min_p/top_p and the renormalization order match before acceptance. A q exported by a drafter that
// already drew from its own normalized support is consumed as-is (it is the draw distribution);
// see SpeculativeSamplingOptions::validate_proposal.
void step_spec_build_support(const float* logits, std::int32_t rows, std::int32_t row_stride,
                             std::int32_t vocab, const kernels::SamplingConfig* config,
                             kernels::DraftDistribution* out, const std::int32_t* overlay,
                             std::int32_t overlay_len, hipStream_t s);

// Sorted candidate union + normalized residual max(0,p-q) for `rows` (p,q) support pairs.
void step_spec_build_union(const kernels::DraftDistribution* p,
                           const kernels::DraftDistribution* q, SpecCandidateUnion* out,
                           std::int32_t rows, hipStream_t s);

// Residual sampler with the plain sampler's key discipline: one draw
// spec_uniform01(seed, positions[row], kSamplePurposeSpeculativeCorrection) per row, then the
// inverse-CDF pick over that row's normalized residual. `fallback` may be null (first union id).
void step_spec_sample_residual(const SpecCandidateUnion* unions, std::int32_t rows,
                               unsigned long long seed, const std::int32_t* positions,
                               const std::int32_t* fallback, std::int32_t* out, hipStream_t s);

// Fused top-1/entropy summary of the first draft distribution; writes straight to host-mapped
// memory (zero-copy, HIP-graph capturable). `top1`/`entropy` may be null. n <= 1 is the fixed-draft
// point mass, where top-1 is 1 and the entropy is 0.
void step_draft_confidence(const kernels::DraftDistribution* dists, std::int32_t slots,
                           float* top1, float* entropy, hipStream_t s);
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           std::int32_t T, hipStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);
void step_log_softmax_topk(const float* logits, std::int32_t rows, std::int32_t vocab, std::int32_t K,
                           float* out_vals, std::int32_t* out_ids, hipStream_t s);
void step_log_softmax_gather(const float* logits, std::int32_t rows, std::int32_t vocab,
                             const std::int32_t* ref_ids, std::int32_t K, float* out_logprobs,
                             std::int32_t* out_argmax, hipStream_t s);

// QWR_C14_SPIN_SYNC=1 (default OFF): system-scoped release write of in_dev->seq into host-mapped
// memory at the tail of the captured step graph, letting the host spin-poll without WDDM
// hipStreamSynchronize interrupt latency.
void step_signal_done(std::uint32_t* done_mapped, const StepInDev* in_dev, hipStream_t s);

}  // namespace qwr::model

namespace qwr::kernels {
// QWR_W18_WILDCARD=1: exact tree4 verifier variant consuming qpair[2] as the sibling proposal q_s
// exported by step_w18_leftover_sibling_sample. Same tree/KV state and RNG contract as tree4.
void speculative_accept_tree4_w18(const float* logits, const std::int32_t* drafts,
                                  const std::int32_t* base_position, std::int32_t token_domain,
                                  const SamplingConfig* config, std::int32_t* length,
                                  std::int32_t* anchor, std::int32_t* licensed_tokens,
                                  std::int32_t* licensed_count, std::int32_t* accepted,
                                  std::int32_t* branch_mode, void* workspace,
                                  std::size_t workspace_bytes, hipStream_t stream,
                                  const DraftDistribution* qpair,
                                  const SpeculativeSamplingOptions* options);
}  // namespace qwr::kernels

