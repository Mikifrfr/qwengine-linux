#pragma once

// Host-only confidence/entropy-adaptive draft-length policy for sampled DFlash.
//
// At temperature > 0 the drafter samples every draft token from a distribution q_i. A fixed
// verify width (T=8) still pays for all eight rows even when the first draft is nearly uniform
// and the chain will almost never survive verification. This module walks the proposed chain in
// order and keeps the longest prefix whose cumulative q(top1) is at least QWR_DRAFT_MIN_PROB,
// clamped by the verifier width, the context budget and QWR_SPEC_MAX_DRAFTS.
//
// q(top1) is the confidence that the drafted token is the distribution's mode; normalized
// entropy H(q)/ln(n) measures how much of q lives outside that mode. Entropy discounts the
// expected-acceptance estimate used for tok/rd and (when rate_gate is on) can shrink the chain
// below the hard threshold prefix when the extra verify rows do not pay for themselves.
//
// Nothing here touches a device or the sampler: callers copy per-position q statistics to the
// host and receive a plain integer width.

#include <cstddef>
#include <cstdint>

namespace qwr::engine {

inline constexpr int kDraftPolicyMaxDrafts = 14;  // mirrors SpeculationController::kMaxModelDrafts
inline constexpr int kDraftPolicySupport   = 20;  // mirrors kernels::kDraftSupport
inline constexpr double kDraftPolicyDefaultMinProb = 0.35;

enum class DraftAbortReason : std::uint8_t {
    Unset = 0,              // policy off: QWR_SPEC_SAMPLED unset or QWR_DRAFT_MIN_PROB unset
    NoProposal,             // the controller proposed no model drafts
    MissingStats,           // proposals exist but no q statistics were supplied
    WidthLimited,           // kept every position allowed by width/context/max_drafts
    PrefixBelowThreshold,   // cumulative q(top1) fell below QWR_DRAFT_MIN_PROB
    RateLimited,            // threshold prefix passed, rate gate chose a shorter chain
    Count,
};
inline constexpr std::size_t kDraftAbortReasonCount =
    static_cast<std::size_t>(DraftAbortReason::Count);

const char* to_string(DraftAbortReason reason);

struct DraftPositionStats {
    float top1         = 0.0f;   // q(mode) in [0,1]
    float entropy_norm = 0.0f;   // H(q)/ln(n) in [0,1]; 0 = one-hot, 1 = uniform
    float acceptance   = -1.0f;  // optional observed accept rate in [0,1]; <0 derives from top1

    // Derive top1, normalized entropy and (optionally) an observed acceptance from one q draw.
    // Non-finite or negative probabilities are ignored; an all-zero support reports top1=0,
    // entropy_norm=1 so it cannot extend a chain.
    static DraftPositionStats from_probs(const float* probs, int n,
                                         float acceptance = -1.0f) noexcept;
};

struct DraftPolicyConfig {
    bool enabled      = false;  // QWR_SPEC_SAMPLED
    bool has_min_prob = false;  // QWR_DRAFT_MIN_PROB was set; unset keeps the master path
    double min_prob   = kDraftPolicyDefaultMinProb;
    int max_drafts    = 0;      // QWR_SPEC_MAX_DRAFTS; 0 uses the verifier/context width
    double entropy_weight = 0.5;  // discount applied to expected acceptance, [0,1]
    bool rate_gate        = true;  // shrink below the threshold prefix when tok/rd says so
    double rate_margin    = 0.0;   // required fractional gain over plain before drafting

    // Numeric-domain check. `max_drafts` is clamped by plan_draft() rather than rejected.
    bool valid() const noexcept;

    // Reads QWR_SPEC_SAMPLED, QWR_DRAFT_MIN_PROB, QWR_SPEC_MAX_DRAFTS and the optional
    // QWR_DRAFT_ENTROPY_WEIGHT / QWR_DRAFT_RATE_GATE knobs. The policy is enabled only when the
    // sampled flag is on *and* a valid threshold is present.
    static DraftPolicyConfig from_env();
};

struct DraftPolicyDecision {
    bool active       = false;  // enabled + threshold set + config valid
    int k             = 0;      // drafts kept, 0..max_drafts
    int aborted_at    = -1;     // 1-based position that ended the chain; -1 = no abort
    int max_drafts    = 0;      // effective cap after width/context/config clamps
    double prefix_prob = 1.0;   // cumulative q(top1) over the kept prefix
    double expected_accept = 0.0;  // sum of prefix accept probabilities, excludes the anchor
    double expected_tokens = 1.0;  // anchor + expected accepted drafts
    double expected_tokens_per_round = 0.0;
    double latency_seconds            = 0.0;
    DraftAbortReason reason           = DraftAbortReason::Unset;
};

// Pure, deterministic decision. `positions` is walked in draft order; only the first
// min(available, verify_width-1, context_drafts, max_drafts) entries are consulted. The latency
// model mirrors SpeculationController::step_latency(T) so the reported rate is directly
// comparable with the controller's expected_value().
DraftPolicyDecision plan_draft(const DraftPolicyConfig& config, const DraftPositionStats* positions,
                               int available, int verify_width, int context_drafts,
                               double base_seconds, double token_share, double cpu_delay = 0.0,
                               double cpu_token_seconds = 0.0) noexcept;

}  // namespace qwr::engine
