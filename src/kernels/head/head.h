// Model head kernels for the GGUF Qwen4 build: embedding gather, FP32-logit argmax, exact
// top-20 sampling, speculative verification/acceptance, the MTP round transition, and the
// lm_head projection.
//
// Logits are FP32 row-major matrices; the row stride is kVocab unless the launcher takes an
// explicit stride or documents a token_domain-wide layout. Only vocabulary ids in
// [0, token_domain) participate. T (the number of logit columns) is at most 16. All launchers are
// HIP-graph capturable: per-step values are read from device memory, and nothing allocates or
// synchronizes.
#pragma once

#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

// ---------------------------------------------------------------- embedding

// X[t][s][d] = float(table[tokens[t]][d]) for the 4 residual streams; emb[t][d] = the same row
// as BF16 when emb is non-null. `table` is row-major [vocab][dims] in `type` (IQ4_NL here:
// 18 B per 32 values, 1152 B per 2048-dim row) and may be a host-mapped pointer.
void embed_gather(const void* table, GgmlType type, std::int32_t dims, const std::int32_t* tokens,
                  std::int32_t T, float* X, Bf16* emb, hipStream_t stream);

// ---------------------------------------------------------------- argmax

// out[t] = min argmax_{v < token_domain} logits[t][v] (ties go to the lower id).
void argmax(const float* logits, std::int32_t T, std::int32_t token_domain, std::int32_t* out,
            hipStream_t stream);

// ---------------------------------------------------------------- sampling

// Counter-based RNG subkey. Distinct purposes keep draws at the same position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDraft                 = 5,
};

// Device-resident sampling parameters.
struct SamplingConfig {
    float temperature          = 0.0f;  // <= 0 => greedy argmax
    std::int32_t top_k         = 20;    // contract [1,20]; <=0 or >=20 keeps 20 candidates
    float top_p                = 1.0f;  // >= 1 => disabled
    float min_p                = 0.0f;  // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
};

// Workspace for sample() over at most `max_columns` (<= 16) columns.
[[nodiscard]] std::size_t sampling_workspace_bytes(std::int32_t token_domain,
                                                   std::int32_t max_columns);

// One token per logit column t < T, all columns sharing `config`.
void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes, hipStream_t stream);

// Exact one-row tiled top-20 sampler for temperature > 0. Bit-identical to
// step_kernels.cu's sample_kernel: same value/id ranking (zeros tie), penalty adjustment,
// __expf association, min-p/top-p order, and counter RNG (seed, *position, purpose). One pass
// over the vocabulary
// (<=64 CTAs, 20 keys per tile) followed by one finalize CTA, instead of 20 serial full-vocab
// passes in a single CTA. Requires the sample() workspace contract and token_domain in
// (kSamplerTileItems, kVocab].
void sample_plain_topk(const float* logits, std::int32_t token_domain,
                       const SamplingConfig* config, const std::int32_t* position,
                       std::int32_t purpose, std::int32_t* out, void* workspace,
                       std::size_t workspace_bytes, hipStream_t stream);

// The truncated distribution a draft token was drawn from (ids, descending probability), and the
// maximum proposal support the verifier consumes. 20 was the old value; a caller may now retain up
// to 32 candidates from its selector (the caller owns proposal expansion). The list must be
// normalized over n entries and every proposed token must appear with probs[i] > 0.
inline constexpr std::int32_t kDraftSupport = 32;
struct alignas(16) DraftDistribution {
    std::int32_t n                 = 0;
    std::int32_t ids[kDraftSupport] = {};
    float probs[kDraftSupport]      = {};
};

// Exact sampled verification (temperature >= 0). The target support is the semantic top-20 the
// plain T=1 sampler (step_kernels.cu sample_kernel) always ranks, independent of the requested
// top_k. `target_support` may only lower that width; a wider target would no longer be the marginal
// the deployed sampler emits. A proposal q may list up to kDraftSupport (32) candidates even though
// p keeps 20; tokens of q outside p are always rejected and add no residual mass, which keeps the
// emitted marginal exactly p (the residual is enumerated over p only).
inline constexpr std::int32_t kSpecTargetSupport = 20;
inline constexpr std::int32_t kSpecProposalSupport = kDraftSupport;

struct SpeculativeSamplingOptions {
    // 1 = matched exact sampled verifier (target support and RNG keys match the plain sampler);
    // 0 = legacy behaviour (the default: a default-constructed options object is inert). A null
    // options pointer falls back to QWR_SPEC_SAMPLED=1, the production gate.
    std::int32_t sampled        = 0;
    std::int32_t target_support = kSpecTargetSupport;  // [1, kSpecTargetSupport]
    // Maximum proposal entries consumed; q.n above this (or above kDraftSupport) is a contract
    // violation. The default accepts the full 32-wide selector support.
    std::int32_t proposal_support = kSpecProposalSupport;  // [1, kSpecProposalSupport]
    // 1 = enforce the proposal contract on device: ids distinct, probs strictly positive,
    // descending, and normalized (sum == 1 within 2e-4). A violating draft is rejected; it is
    // never silently renormalized, because q must be the exact distribution the draft was drawn
    // from for the residual identity to hold. 0 skips the check for callers that guarantee it.
    std::int32_t validate_proposal = 1;
    // Deterministic test/replay seed path. When use_seed != 0 the exact path keys every draw with
    // `seed` instead of config->seed; config->seed (and therefore the plain sampler) is untouched.
    // Both fields are ignored in legacy and greedy modes. This lets host/GPU tests compare runs
    // without mutating the SamplingConfig and lets a caller reproduce one speculative round.
    std::int32_t use_seed = 0;
    std::uint64_t seed    = 0;
};

// Plain-sampler RNG, byte-identical to step_kernels.cu's `uniform01(seed, pos, purpose)`:
// splitmix64(seed ^ (uint32(position) << 32) ^ uint32(purpose)), 24 bits mantissa-free [0,1).
// The exact verifier keys every draw this way, so (seed, position, kSamplePurposeDecode) is exactly
// the uniform the plain T=1 path uses for the token at that position.
//
// Stream semantics (documented contract):
//   * Every exact draw is a pure function of (seed, absolute token position, purpose); there is no
//     mutable RNG state, so HIP-graph replay and identical re-runs produce identical tokens.
//   * Column i drafts the token produced at position L+i: accept and the (fully accepted) bonus use
//     kSamplePurposeDecode at L+i, exactly the plain T=1 key for that position; correction uses
//     kSamplePurposeSpeculativeCorrection at L+i, a separate key. The last column's bonus is keyed
//     at L+extent. Draft proposal draws use kSamplePurposeDraft at the token's position.
//   * Consequence: a fully accepted round's bonus token is bit-identical to a plain T=1 draw at the
//     same (seed, position). Switching plain <-> speculative decode does not shift the stream for
//     positions emitted by the plain path; speculative-only draws use purposes 2..5 and never reuse
//     the plain key. The plain sampler's distribution is not altered by this mode.
//   * use_seed/seed above replace only `seed`; positions and purposes are unchanged.
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#    define QWR_SPEC_HD __host__ __device__ inline
#else
#    define QWR_SPEC_HD inline
#endif

QWR_SPEC_HD unsigned long long spec_stream_key(unsigned long long seed, std::int32_t position,
                                               std::int32_t purpose) {
    return seed ^ (static_cast<unsigned long long>(static_cast<std::uint32_t>(position)) << 32) ^
           static_cast<unsigned long long>(static_cast<std::uint32_t>(purpose));
}

QWR_SPEC_HD unsigned long long spec_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

QWR_SPEC_HD float spec_uniform(unsigned long long seed, std::int32_t position,
                               std::int32_t purpose) {
    const unsigned long long v = spec_splitmix64(spec_stream_key(seed, position, purpose));
    return static_cast<float>((v >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

#undef QWR_SPEC_HD

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map,
                   const SamplingConfig* config, const std::int32_t* positions,
                   std::int32_t position_offset, const std::uint32_t* draw,
                   const std::int32_t* overlay, std::int32_t overlay_len, std::int32_t* out,
                   DraftDistribution* dist, void* workspace, std::size_t workspace_bytes,
                   hipStream_t stream);

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, hipStream_t stream);

// ---------------------------------------------------------------- speculative round

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       hipStream_t stream);

[[nodiscard]] std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                                             std::int32_t max_drafts);

// `logits` is a row-major [k+1][token_domain] matrix: column i of the round reads row i at
// `logits + i * token_domain`. Production passes token_domain == dims::kVocab, so the layout is
// bit-identical to the deployed [T][kVocab] logits buffer; callers (and tests) may pass a compact
// token_domain-wide matrix without every column past the first reading outside it.
//
// Opt-in accelerators (default OFF, value != 0), cached once per process so a HIP-graph capture sees
// a stable decision:
//   QWR_W12_CM1_POLSKI_MALL=1 / QWR_W12_CITADEL_MTP=1
// fuses the greedy round's per-column merge, the target normalization and the accept walk into a
// single launch with a float4 logit scan. A greedy round scans nothing (column 0 compares the head's
// target tokens against the drafts), so there is no cross-CTA handoff and the emitted stream is
// identical; the win is one launch removed per round.
//   QWR_W12_OV2_SAMPLER_FAST=1
// additionally routes *exact sampled* rounds through that one-launch form. Without it, an exact
// round keeps the deployed scan + per-column finalize pair, whose producer/consumer ordering comes
// from a kernel boundary. That is the sampled path's exactness contract: the one-launch form hands
// per-tile top-20 lists from the scanning CTAs to a same-launch finalizer, which is only safe for the
// degenerate greedy case (nothing is handed off). Default is therefore the two-launch sampled route.
//
// Multilingual two-band draft shortlists: a draft head that scores a compact band of high Polish BPE
// ids (which sit above a prefix-clipped QWR_DRAFT_VOCAB) can still be verified losslessly, because
// this verifier always re-ranks the full token_domain == dims::kVocab row. The draft selector must
// then score in *global* id space: pass the same `id_map` (shortlist column -> global id) used by
// sample_drafts, so penalties and the (value, id) tie-break are the ones the target uses. The tiled
// draft selector deliberately refuses a remap (it falls back to the deployed single-CTA selector),
// because a q drawn in a different id space than the one the verifier accepts against changes the
// emitted tokens.
void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor,
                        std::int32_t* licensed_tokens, std::int32_t* licensed_count,
                        std::int32_t* accepted, void* workspace, std::size_t workspace_bytes,
                        hipStream_t stream, const DraftDistribution* draft_dist = nullptr,
                        const std::int32_t* draft_kind = nullptr,
                        const SpeculativeSamplingOptions* options = nullptr);

// QWR_MTP_TREE4 (default OFF): exact acceptance for the 4-wide two-branch MTP tree
//   slot 0 = root/anchor at p0, slot 1 = d0_a at p0+1, slot 2 = d1_a at p0+2, slot 3 = d0_b at p0+1
// where d0_a and d0_b are two *distinct* draws from one MTP distribution q0 (qpair[0]; d0_b was drawn
// from q0 \ {d0_a}) and d1_a follows from the slot-1 MTP continuation (qpair[1]).
//
// `logits` holds the four target rows [0..3][token_domain]. The walk is exact:
//   * accept d0_a with u < min(1, p0(d0_a)/q0(d0_a)); if accepted, continue the chain exactly as the
//     3-wide verifier does (accept d1_a against p1/q1, else residual draw from norm(max(0,p1-q1)));
//   * if d0_a was rejected, the conditional target over the first emitted token is
//     p0' = norm(max(0, p0 - q0)); test d0_b against the proposal q0'(x) = q0(x)/(1-q0(d0_a)) with
//     min(1, p0'(d0_b)/q0'(d0_b)). Accepted -> branch_mode = 1 and [d0_b, bonus from p3]; rejected ->
//     a residual draw from norm(max(0, p0' - q0')), branch_mode = 0.
// So P(first emitted token = x) = min(p0,q0) + (1 - sum min(p0,q0)) * p0' = p0, and the second token
// is the target's conditional draw: the emitted stream is exactly distributed (not token-identical to
// plain decoding, unlike the fully accepted chain round).
// `accepted` is the number of accepted drafts on the emitted path, so the fold commits
// accepted+1 record columns (branch 0: [0, commit); branch 1: [0, 3]).
void speculative_accept_tree4(const float* logits, const std::int32_t* drafts,
                              const std::int32_t* base_position, std::int32_t token_domain,
                              const SamplingConfig* config, std::int32_t* length,
                              std::int32_t* anchor, std::int32_t* licensed_tokens,
                              std::int32_t* licensed_count, std::int32_t* accepted,
                              std::int32_t* branch_mode, void* workspace,
                              std::size_t workspace_bytes, hipStream_t stream,
                              const DraftDistribution* qpair,
                              const SpeculativeSamplingOptions* options = nullptr);

// QWR_MTP_TREE6 (default OFF): exact acceptance for the 6-wide depth-3 + 3-root-sibling tree
//   slot 0 = root/anchor at p0, slot 1 = d0_a at p0+1, slot 2 = d1_a at p0+2, slot 3 = d2_a at p0+3,
//   slot 4 = d0_b at p0+1, slot 5 = d0_c at p0+1
// drafts = [d0_a, d1_a, d2_a, d0_b, d0_c]; qpair[0..2] = [q0, q1, q2].
// branch_mode: 0 = chain [0..a] (up to 4 tokens), 1 = [0, 4] (d0_b + bonus), 2 = [0, 5] (d0_c + bonus).
void speculative_accept_tree6(const float* logits, const std::int32_t* drafts,
                              const std::int32_t* base_position, std::int32_t token_domain,
                              const SamplingConfig* config, std::int32_t* length,
                              std::int32_t* anchor, std::int32_t* licensed_tokens,
                              std::int32_t* licensed_count, std::int32_t* accepted,
                              std::int32_t* branch_mode, void* workspace,
                              std::size_t workspace_bytes, hipStream_t stream,
                              const DraftDistribution* qpair,
                              const SpeculativeSamplingOptions* options = nullptr);

// QWR_W20_CHAIN4 (default OFF): exact linear T=4 chain verifier. Slots: [0=anchor(p0),
// 1=d0(p0+1), 2=d1(p0+2), 3=d2(p0+3)]; drafts = [d0, d1, d2], qpair = [q0, q1, q2].
// The accept/residual walk is exactly TREE6's branch-A chain logic with no sibling tests.
// branch_mode is always 0.
void speculative_accept_chain4(const float* logits, const std::int32_t* drafts,
                               const std::int32_t* base_position, std::int32_t token_domain,
                               const SamplingConfig* config, std::int32_t* length,
                               std::int32_t* anchor, std::int32_t* licensed_tokens,
                               std::int32_t* licensed_count, std::int32_t* accepted,
                               std::int32_t* branch_mode, void* workspace,
                               std::size_t workspace_bytes, hipStream_t stream,
                               const DraftDistribution* qpair,
                               const SpeculativeSamplingOptions* options = nullptr);

// QWR_W20_CHAIN6 (default OFF): exact linear T=6 chain verifier. Slots:
// [0=anchor(p0), 1=d0(p0+1), ..., 5=d4(p0+5)]; drafts = [d0..d4], qpair = [q0..q4].
// The accept/residual walk is exactly TREE6's branch-A chain logic extended to 5 drafts.
// branch_mode is always 0.
void speculative_accept_chain6(const float* logits, const std::int32_t* drafts,
                               const std::int32_t* base_position, std::int32_t token_domain,
                               const SamplingConfig* config, std::int32_t* length,
                               std::int32_t* anchor, std::int32_t* licensed_tokens,
                               std::int32_t* licensed_count, std::int32_t* accepted,
                               std::int32_t* branch_mode, void* workspace,
                               std::size_t workspace_bytes, hipStream_t stream,
                               const DraftDistribution* qpair,
                               const SpeculativeSamplingOptions* options = nullptr);

void mtp_prepare_next_round(const std::int32_t* verify_ids, std::int32_t k,
                            const std::int32_t* next_anchor, const std::int32_t* accepted,
                            const std::int32_t* updated_frontier,
                            const std::int32_t* remaining_budget,
                            const std::int32_t* licensed_count, std::int32_t max_context,
                            std::int32_t* alignment_ids, std::int32_t* next_extent,
                            std::int32_t* ar_positions, std::int32_t* ar_valid,
                            hipStream_t stream);

// ---------------------------------------------------------------- lm_head

// logits[t][v] = hidden[t] . output.weight[v]  (Q5_K / Q4_K / Q8_0). StoreF32 epilogue, so the
// T >= 9 path writes the WMMA accumulator tile straight into `logits` and needs no workspace.
void lm_head(const Bf16* hidden, std::int32_t tokens, const QWeight& output_weight,
             float* logits, void* workspace, std::size_t workspace_bytes, hipStream_t stream);

}  // namespace qwr::kernels
