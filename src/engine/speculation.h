#pragma once

// Cost-model speculation controller (pure host logic) over DFlash2 / MTP / prompt lookup.
#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

#include "engine/draft_policy.h"

namespace qwr::engine {

enum class SpeculationMode { Auto, Mtp, DFlash, Lookup, None };
enum class SpecSource { None, Mtp, Lookup };

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s);
const char* to_string(SpeculationMode m);
const char* to_string(SpecSource s);

// ---------------------------------------------------------------- exact sampled speculation
//
// QWR_SPEC_SAMPLED=1 opts into model drafting (DFlash/MTP) while temperature > 0. That is legal
// only when the exact sampled-verify path is present (accept p/q, residual max(0, p-q), bonus
// draw over the *same* truncated target support as plain sampling). The device kernel is owned by
// a different workstream; this header is the host-side contract between it and the engine:
//
//   * the kernel/step layer publishes SampledVerifyCapability, either through the build define
//     QWR_EXACT_SAMPLED_VERIFY or by registering a probe with set_sampled_verify_probe();
//   * the engine passes one SamplingConfig (temperature and the resolved top_k below) to both the
//     drafter and the target/verify pass;
//   * if no probe/capability is present, QWR_SPEC_SAMPLED is inert and the engine keeps the plain
//     sampled path that master has today.
inline constexpr int kSampledSupportDefault = 20;  // mirrors kSamplerCandidateCap / kDraftSupport
inline constexpr int kSampledMaxDrafts      = 14;  // mirrors SpeculationController::kMaxModelDrafts

struct SampledVerifyCapability {
    bool compiled        = false;  // exact sampled-verify kernels are linked into this binary
    bool enabled         = false;  // their dispatch is armed for this process
    int max_verify_width = 0;      // maximum T (anchor + drafts) the verifier accepts
    int max_draft_width  = 0;      // maximum drafts the verifier accepts (T - 1)
    int support_width    = 0;      // candidate support (top-k) it normalises exactly, e.g. 20
};

using SampledVerifyProbe = SampledVerifyCapability (*)();

// Process-wide probe. Register it once during startup from the sampled-verify integration.
void set_sampled_verify_probe(SampledVerifyProbe probe);
SampledVerifyCapability sampled_verify_capability();

// QWR_SPEC_SAMPLED / QWR_SPEC_TOP_K / QWR_SPEC_MIN_SUPPORT / QWR_SPEC_MAX_DRAFTS /
// QWR_SPEC_STATS. Defaults: off, 20, 2, 0 (capability width), off.
struct SampledSpecConfig {
    bool enabled     = false;
    bool stats       = false;
    int top_k        = kSampledSupportDefault;
    int min_support  = 2;
    int max_drafts   = 0;
    static SampledSpecConfig from_env();
};

enum class SampledSpecStatus : std::uint8_t {
    Disabled,             // QWR_SPEC_SAMPLED is off
    TemperatureZero,      // temp <= 0: pass the controller decision through untouched
    VerifyUnavailable,    // exact sampled verify is not compiled or not enabled
    TinySupport,          // too few exactly-normalised candidates, or top_k below the minimum
    WidthUnavailable,     // verifier cannot accept at least one draft
    LookupUnsupported,    // prompt-lookup drafts carry no q; exact verify cannot use them
    NoProposal,           // sampled path is ready but the controller proposed nothing
    AcceptanceBound,      // telemetry width adaptation says plain is faster
    Drafting,             // sampling draft is allowed
};
const char* to_string(SampledSpecStatus s);

struct SampledSpecDecision {
    SampledSpecStatus status = SampledSpecStatus::Disabled;
    bool active              = false;  // policy applies (capabilities + support are usable)
    bool passthrough         = false;  // temp <= 0: caller must not modify its choice
    // temp > 0: exact sampled verify may license drafts. temp <= 0: mirrors the passed-through
    // controller choice (the greedy verifier licenses those drafts, not this policy).
    bool draft               = false;
    SpecSource source        = SpecSource::None;
    int k                    = 0;
    int top_k                = kSampledSupportDefault;
    int support_width        = 0;
    float temperature        = 0.0f;
    [[nodiscard]] int width() const { return 1 + k; }
};

// Pure policy evaluation. temp <= 0 is a passthrough (the caller never consults the policy on the
// temp=0 path); source/k/draft mirror the controller's proposal and passthrough is set. For
// temp > 0, `active` means exact verify is available and the support is wide enough; `draft`
// additionally requires a model proposal (SpecSource::Mtp) and telemetry_k >= 0.
// `telemetry_k` is the per-position-telemetry width upper bound (-1 = no adaptation).
SampledSpecDecision evaluate_sampled_spec(const SampledSpecConfig& config,
                                          const SampledVerifyCapability& caps, float temperature,
                                          int requested_top_k,
                                          SpecSource proposed_source = SpecSource::None,
                                          int proposed_k = 0, int telemetry_k = -1);

struct SampledSpecStats {
    std::uint64_t rounds          = 0;
    std::uint64_t drafts_offered  = 0;
    std::uint64_t drafts_accepted = 0;
    int top_k                     = 0;
    int support_width             = 0;
    // Last round's draft-side confidence (q top-1 and entropy of the first produced slot).
    float last_draft_confidence   = 0.0f;
    float last_draft_entropy      = 0.0f;
    std::array<std::uint64_t, kSampledMaxDrafts> offered_per_position{};
    std::array<std::uint64_t, kSampledMaxDrafts> accepted_per_position{};
    double acceptance() const {
        return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
    }
    double acceptance(int position) const;
    double tokens_per_round() const {
        return rounds ? 1.0 + double(drafts_accepted) / double(rounds) : 0.0;
    }
};

struct SpecDecision {
    SpecSource source = SpecSource::None;
    int k             = 0;
    double value      = 0.0;
    bool probe        = false;
    int width() const { return 1 + k; }
};

struct SpecSourceStats {
    std::uint64_t decisions = 0;
    std::uint64_t rounds    = 0;
    std::uint64_t drafts_offered = 0;
    std::uint64_t drafts_accepted = 0;
    double tokens_per_round() const {
        return rounds ? double(drafts_accepted + rounds) / double(rounds) : 0.0;
    }
    double acceptance() const {
        return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
    }
};

// Host-side telemetry for the adaptive sampled-draft policy. Decision counters describe what
// decide_sampled() chose; outcome counters describe what the verifier returned and only move when
// the caller records a round.
struct DraftPolicyStats {
    std::uint64_t decisions       = 0;
    std::uint64_t drafted_rounds  = 0;
    std::uint64_t plain_rounds    = 0;
    std::uint64_t proposed_drafts = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafts_offered  = 0;
    std::uint64_t drafts_accepted = 0;
    std::array<std::uint64_t, kDraftAbortReasonCount> aborted_reasons{};
    std::array<std::uint64_t, kDraftPolicyMaxDrafts> offered_per_position{};
    std::array<std::uint64_t, kDraftPolicyMaxDrafts> accepted_per_position{};

    double acceptance() const {
        return drafts_offered ? double(drafts_accepted) / double(drafts_offered) : 0.0;
    }
    double acceptance(int position) const {
        if (position < 0 || position >= kDraftPolicyMaxDrafts) return 0.0;
        const auto offered = offered_per_position[std::size_t(position)];
        return offered ? double(accepted_per_position[std::size_t(position)]) / double(offered)
                       : 0.0;
    }
    std::uint64_t aborted(DraftAbortReason reason) const {
        return aborted_reasons[std::size_t(reason)];
    }
    double tokens_per_round() const {
        return rounds ? double(rounds + drafts_accepted) / double(rounds) : 0.0;
    }
};

// Result of SpeculationController::decide_sampled(). `spec` is exactly what the engine executes;
// `policy` carries the pure policy detail for logging (prefix probability, expected tok/rd,
// abort reason).
struct SampledDecision {
    SpecDecision spec{};
    DraftPolicyDecision policy{};
    bool drafted() const { return spec.source == SpecSource::Mtp && spec.k > 0; }
};

class SpeculationController {
public:
    // Capacity is 16 columns (anchor + 15 drafts, i.e. two chained 8-row DFlash blocks). The
    // steady-state width stays 8 until the second draft block lands, so the first seven
    // acceptance entries (all the controller can currently observe) are unchanged.
    static constexpr int kMaxWidth         = 16;
    static constexpr int kMaxMtpDrafts     = 7;
    static constexpr int kMaxDflashDrafts  = 14;
    static constexpr int kMaxModelDrafts   = 14;
    static constexpr int kMaxLookupDrafts  = 7;
    static constexpr std::array<int, 3> kLookupWindows{8, 4, 2};
    static constexpr std::array<double, kMaxModelDrafts> kMtpAcceptance{
        0.7, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45,
        0.40, 0.37, 0.34, 0.31, 0.28, 0.25, 0.22};
    static constexpr std::array<double, kMaxModelDrafts> kDflashAcceptance{
        0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68,
        0.65, 0.62, 0.59, 0.56, 0.53, 0.50, 0.47};
    static constexpr double kStartWeight   = 10.0;
    static constexpr double kMaxWeight     = 50.0, kMinWeight = 5.0;
    static constexpr double kWeightDecay   = 0.99;
    static constexpr double kLookupAlpha   = 0.05;
    static constexpr double kBaseSeconds   = 0.0045;
    static constexpr double kTokenShare    = 0.06;
    static constexpr double kCpuDelay      = 0.0;
    static constexpr double kCpuTokenSeconds = 0.0;
    static constexpr double kBaseAlpha     = 0.2;
    static constexpr double kCpuTokenAlpha = 0.05;
    static constexpr double kTokenShareRate = 0.08;
    static constexpr double kCpuDelayRate  = 0.03;
    static constexpr double kMinTokenShare = 0.01, kMaxTokenShare = 0.5;
    static constexpr double kMaxCpuDelay   = 1.5;
    static constexpr int kProbeInterval    = 32;
    static constexpr int kMaxProbeInterval = 128;
    static constexpr double kProbeBudget   = 0.004;
    // Sampled-spec width adaptation: start at one draft for the first few rounds, then let the
    // per-position acceptance telemetry decide; require a 2% margin over plain before drafting.
    static constexpr int kSampledWarmupRounds = 8;
    static constexpr double kSampledMargin    = 0.02;
    // If the drafter's own q top-1 falls below this, even a perfect verifier cannot accept the
    // first draft often enough for the round to pay for itself; keep the plain path that round.
    static constexpr double kSampledMinConfidence = 0.01;

    explicit SpeculationController(SpeculationMode mode, int max_mtp = kMaxMtpDrafts,
                                   int max_lookup = kMaxLookupDrafts,
                                   DraftPolicyConfig draft_policy = {});

    SpecDecision decide(int mtp_drafts_available, int lookup_drafts_available,
                        float lookup_token_prob, int lookup_window = 0);

    // Confidence/entropy-adaptive model drafting for sampled (temperature > 0) DFlash/MTP.
    // `positions` are per-draft q statistics in draft order; `max_verify_width` is the T of the
    // fixed verify block (k <= T-1) and `context_drafts` the KV budget. When the policy is off or
    // QWR_DRAFT_MIN_PROB is unset this returns the ordinary decide() proposal unchanged, so a
    // caller may invoke it unconditionally. Lookup proposals carry no q and stay on decide().
    SampledDecision decide_sampled(int mtp_drafts_available, const DraftPositionStats* positions,
                                   int position_count, int max_verify_width = kMaxWidth,
                                   int context_drafts = kMaxModelDrafts);
    void set_draft_policy(DraftPolicyConfig config) { draft_policy_ = config; }
    const DraftPolicyConfig& draft_policy() const { return draft_policy_; }
    void record_sampled_outcome(int offered, int accepted);
    const DraftPolicyStats& draft_policy_stats() const { return draft_stats_; }
    double sampled_acceptance(int position) const { return draft_stats_.acceptance(position); }
    void record_step(int T, double seconds, double cpu_seconds);
    void record_mtp_outcome(int offered, int accepted);
    void record_lookup_outcome(int window, int offered, int accepted);
    void record_plain_round();
    // Exact sampled-verify telemetry: offered/accepted per draft position and the matched support
    // width used by both drafter and target. `draft_confidence`/`draft_entropy` are the q top-1 and
    // entropy of the drafts just produced (0 when the caller has no signal). Called only on
    // QWR_SPEC_SAMPLED rounds.
    void record_sampled_outcome(int offered, int accepted, int support_width,
                                float draft_confidence = 0.0f, float draft_entropy = 0.0f);
    const SampledSpecStats& sampled_stats() const { return sampled_; }
    // Upper bound on the model-draft width from the telemetry. 0 means plain is currently better;
    // a value < max_k is a shrink. -1 is never returned (callers clamp to >= 0).
    int sampled_width(int max_k) const;

    double step_latency(int T) const;
    double base_seconds() const { return base_; }
    double token_share() const { return token_share_; }
    double cpu_delay() const { return cpu_delay_; }
    double cpu_token_seconds() const { return cpu_token_; }
    std::uint64_t steps_measured(int T) const { return measured_[std::size_t(T - 1)]; }
    double mtp_acceptance(int position) const { return mtp_accept_[std::size_t(position - 1)]; }
    double lookup_acceptance(int window) const;
    double expected_value(SpecSource source, int k, double lookup_token_prob = 0.0) const;

    SpeculationMode mode() const { return mode_; }
    const SpecSourceStats& stats(SpecSource s) const { return stats_[std::size_t(s)]; }
    std::uint64_t probes() const { return probes_; }
    double tokens_per_round() const;

private:
    static int window_index(int window);
    double lookup_prob(float token_prob, int window) const;
    double expected_tokens(SpecSource source, int k, double p) const;
    void age_mtp(int offered);
    SpecDecision decide_impl(int mtp_drafts_available, int lookup_drafts_available,
                             float lookup_token_prob, int lookup_window, bool record_stats);

    SpeculationMode mode_;
    int max_mtp_;
    int max_lookup_;
    double base_        = kBaseSeconds;
    double token_share_ = kTokenShare;
    double cpu_delay_   = kCpuDelay;
    double cpu_token_   = kCpuTokenSeconds;
    double recent_width_ = 1.0;
    double recent_cpu_   = 0.0;
    bool measured_any_   = false;
    std::array<std::uint64_t, kMaxWidth> measured_{};
    std::array<double, kMaxModelDrafts> mtp_accept_ = kMtpAcceptance;
    std::array<double, kMaxModelDrafts> mtp_weight_{
        kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight,
        kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight, kStartWeight,
        kStartWeight, kStartWeight};
    std::array<double, kLookupWindows.size()> lookup_accept_{0.8, 0.8, 0.8};
    std::array<SpecSourceStats, 3> stats_{};
    SampledSpecStats sampled_{};
    DraftPolicyConfig draft_policy_{};
    DraftPolicyStats draft_stats_{};
    int since_probe_  = 0;
    bool probe_wider_ = false;
    std::uint64_t probes_ = 0;
};

}  // namespace qwr::engine
