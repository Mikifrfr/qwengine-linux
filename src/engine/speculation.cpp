#include "engine/speculation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>

#include "text/prompt_lookup.h"

namespace qwr::engine {

static_assert(SpeculationController::kLookupWindows[0] == int(text::PromptLookup::kWindows[0]) &&
                  SpeculationController::kLookupWindows[1] == int(text::PromptLookup::kWindows[1]) &&
                  SpeculationController::kLookupWindows[2] == int(text::PromptLookup::kWindows[2]),
              "lookup windows must match PromptLookup");
static_assert(1 + SpeculationController::kMaxLookupDrafts <= SpeculationController::kMaxWidth);
static_assert(SpeculationController::kMaxModelDrafts == kSampledMaxDrafts,
              "sampled telemetry width must match the controller width");
static_assert(kSampledSupportDefault == 20, "sampled verify support mirrors the sampler cap");

std::optional<SpeculationMode> parse_speculation_mode(std::string_view s) {
    if (s == "auto") return SpeculationMode::Auto;
    if (s == "mtp") return SpeculationMode::Mtp;
    if (s == "dflash") return SpeculationMode::DFlash;
    if (s == "lookup") return SpeculationMode::Lookup;
    if (s == "none") return SpeculationMode::None;
    return std::nullopt;
}
const char* to_string(SpeculationMode m) {
    switch (m) {
    case SpeculationMode::Auto: return "auto";
    case SpeculationMode::Mtp: return "mtp";
    case SpeculationMode::DFlash: return "dflash";
    case SpeculationMode::Lookup: return "lookup";
    case SpeculationMode::None: return "none";
    }
    return "?";
}
const char* to_string(SpecSource s) {
    switch (s) {
    case SpecSource::None: return "none";
    case SpecSource::Mtp: return "mtp";
    case SpecSource::Lookup: return "lookup";
    }
    return "?";
}
const char* to_string(SampledSpecStatus s) {
    switch (s) {
    case SampledSpecStatus::Disabled: return "disabled";
    case SampledSpecStatus::TemperatureZero: return "temperature_zero";
    case SampledSpecStatus::VerifyUnavailable: return "verify_unavailable";
    case SampledSpecStatus::TinySupport: return "tiny_support";
    case SampledSpecStatus::WidthUnavailable: return "width_unavailable";
    case SampledSpecStatus::LookupUnsupported: return "lookup_unsupported";
    case SampledSpecStatus::NoProposal: return "no_proposal";
    case SampledSpecStatus::AcceptanceBound: return "acceptance_bound";
    case SampledSpecStatus::Drafting: return "drafting";
    }
    return "?";
}

double SampledSpecStats::acceptance(int position) const {
    if (position < 0 || position >= kSampledMaxDrafts) return 0.0;
    const auto offered = offered_per_position[std::size_t(position)];
    if (offered == 0) return 0.0;
    return double(accepted_per_position[std::size_t(position)]) / double(offered);
}

SpeculationController::SpeculationController(SpeculationMode mode, int max_mtp, int max_lookup,
                                             DraftPolicyConfig draft_policy)
    : mode_(mode), max_mtp_(std::clamp(max_mtp, 0, kMaxModelDrafts)),
      max_lookup_(std::clamp(max_lookup, 0, kMaxLookupDrafts)),
      draft_policy_(draft_policy) {
    if (mode_ == SpeculationMode::DFlash || max_mtp_ > kMaxMtpDrafts) mtp_accept_ = kDflashAcceptance;
}

int SpeculationController::window_index(int window) {
    for (std::size_t i = 0; i < kLookupWindows.size(); ++i)
        if (kLookupWindows[i] == window) return int(i);
    return -1;
}
double SpeculationController::lookup_acceptance(int window) const {
    const int i = window_index(window);
    return i >= 0 ? lookup_accept_[std::size_t(i)]
                  : *std::min_element(lookup_accept_.begin(), lookup_accept_.end());
}
double SpeculationController::lookup_prob(float token_prob, int window) const {
    if (token_prob > 0.0f && token_prob <= 1.0f) return double(token_prob);
    return lookup_acceptance(window);
}
double SpeculationController::step_latency(int T) const {
    const double t = double(std::clamp(T, 1, kMaxWidth));
    return base_ * (1.0 + token_share_ * t) + cpu_delay_ * cpu_token_ * t;
}
double SpeculationController::expected_tokens(SpecSource source, int k, double p) const {
    double tokens = 1.0, run = 1.0;
    if (source == SpecSource::Mtp) {
        for (int i = 0; i < std::clamp(k, 0, max_mtp_); ++i) tokens += (run *= mtp_accept_[std::size_t(i)]);
    } else if (source == SpecSource::Lookup) {
        for (int i = 0; i < std::clamp(k, 0, kMaxLookupDrafts); ++i) tokens += (run *= p);
    }
    return tokens;
}
double SpeculationController::expected_value(SpecSource source, int k,
                                             double lookup_token_prob) const {
    if (source == SpecSource::Mtp) k = std::clamp(k, 0, max_mtp_);
    else if (source == SpecSource::Lookup) k = std::clamp(k, 0, kMaxLookupDrafts);
    else k = 0;
    return expected_tokens(source, k, lookup_prob(float(lookup_token_prob), 0)) /
           step_latency(1 + k);
}

SpecDecision SpeculationController::decide(int mtp_drafts_available, int lookup_drafts_available,
                                           float lookup_token_prob, int lookup_window) {
    return decide_impl(mtp_drafts_available, lookup_drafts_available, lookup_token_prob,
                       lookup_window, true);
}

SpecDecision SpeculationController::decide_impl(int mtp_drafts_available,
                                                int lookup_drafts_available,
                                                float lookup_token_prob, int lookup_window,
                                                bool record_stats) {
    const bool use_mtp = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Mtp ||
                         mode_ == SpeculationMode::DFlash;
    const bool use_lookup = mode_ == SpeculationMode::Auto || mode_ == SpeculationMode::Lookup;
    const int kmtp = use_mtp ? std::clamp(mtp_drafts_available, 0, max_mtp_) : 0;
    const int klook = use_lookup ? std::clamp(lookup_drafts_available, 0, max_lookup_) : 0;
    const double p = lookup_prob(lookup_token_prob, lookup_window);
    const auto value = [&](SpecSource source, int k) {
        return expected_tokens(source, k, p) / step_latency(1 + k);
    };
    if (mode_ == SpeculationMode::DFlash) {
        SpecDecision d{kmtp > 0 ? SpecSource::Mtp : SpecSource::None, kmtp,
                       kmtp > 0 ? value(SpecSource::Mtp, kmtp) : 1.0 / step_latency(1)};
        if (record_stats) ++stats_[std::size_t(d.source)].decisions;
        return d;
    }
    SpecDecision best{SpecSource::None, 0, 1.0 / step_latency(1)};
    const bool dflash_mode = max_mtp_ > kMaxMtpDrafts;
    for (int k = 1; k <= std::max(kmtp, klook); ++k) {
        if (k <= kmtp && (!dflash_mode || k == kmtp)) {
            const double v = value(SpecSource::Mtp, k);
            if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Mtp, k, v};
        }
        if (k <= klook) {
            const double v = value(SpecSource::Lookup, k);
            if (v > best.value * (1.0 + 1e-9)) best = {SpecSource::Lookup, k, v};
        }
    }
    if (!dflash_mode && (kmtp > 0 || klook > 0) && ++since_probe_ >= kProbeInterval) {
        const SpecSource source = best.source != SpecSource::None
                                      ? best.source
                                      : (kmtp > 0 ? SpecSource::Mtp : SpecSource::Lookup);
        const int available = source == SpecSource::Mtp ? kmtp : klook;
        const int wider     = best.k + 1 <= available ? best.k + 1 : 0;
        const int narrower  = best.k - 1 >= 1 ? best.k - 1 : 0;
        // Plain (best.k == 0) has only one neighbour: the one-draft probe. Without this the
        // narrow-side default selected k == 0 forever, so a controller that fell back to plain
        // could never re-measure drafting after the verify stream became faster or after a
        // context/mode change.
        int k = 0;
        if (best.k <= 0) {
            k = wider;
        } else if (best.k >= available) {
            k = narrower;
        } else {
            k = probe_wider_ ? (wider ? wider : narrower) : (narrower ? narrower : wider);
        }
        if (k > 0) {
            const double probe_value = value(source, k);
            const double lost_rounds =
                std::max(0.0, best.value - probe_value) * step_latency(1 + k) /
                (best.value * step_latency(1 + best.k));
            const double interval = std::min(double(kMaxProbeInterval), lost_rounds / kProbeBudget);
            if (double(since_probe_) >= interval) {
                probe_wider_ = best.k > 0 ? (k < best.k) : true;
                best         = {source, k, probe_value, true};
                since_probe_ = 0;
                ++probes_;
            }
        }
    }
    if (record_stats) ++stats_[std::size_t(best.source)].decisions;
    return best;
}

SampledDecision SpeculationController::decide_sampled(int mtp_drafts_available,
                                                      const DraftPositionStats* positions,
                                                      int position_count, int max_verify_width,
                                                      int context_drafts) {
    SampledDecision out;
    const int mtp_avail = std::clamp(mtp_drafts_available, 0, max_mtp_);
    out.spec = decide_impl(mtp_drafts_available, 0, 0.0f, 0, false);

    const auto fill_plain = [&](DraftAbortReason reason) {
        out.policy.active                    = draft_policy_.enabled && draft_policy_.has_min_prob;
        out.policy.reason                    = reason;
        out.policy.k                         = 0;
        out.policy.aborted_at                = -1;
        out.policy.max_drafts                = 0;
        out.policy.prefix_prob               = 1.0;
        out.policy.expected_accept           = 0.0;
        out.policy.expected_tokens           = 1.0;
        out.policy.latency_seconds           = step_latency(1);
        out.policy.expected_tokens_per_round = 1.0 / out.policy.latency_seconds;
    };

    if (!draft_policy_.enabled || !draft_policy_.has_min_prob || !draft_policy_.valid()) {
        // Master path: hand back the ordinary controller proposal untouched. The sampled policy
        // is inert unless both QWR_SPEC_SAMPLED and QWR_DRAFT_MIN_PROB opted in.
        fill_plain(DraftAbortReason::Unset);
        out.policy.active = false;
        ++stats_[std::size_t(out.spec.source)].decisions;
        return out;
    }

    if (out.spec.source != SpecSource::Mtp || mtp_avail <= 0) {
        out.spec = {SpecSource::None, 0, 1.0 / step_latency(1), false};
        fill_plain(DraftAbortReason::NoProposal);
        ++draft_stats_.decisions;
        ++draft_stats_.plain_rounds;
        ++draft_stats_.aborted_reasons[std::size_t(DraftAbortReason::NoProposal)];
        ++stats_[std::size_t(SpecSource::None)].decisions;
        return out;
    }

    if (positions == nullptr || position_count <= 0) {
        out.spec = {SpecSource::None, 0, 1.0 / step_latency(1), false};
        fill_plain(DraftAbortReason::MissingStats);
        ++draft_stats_.decisions;
        ++draft_stats_.plain_rounds;
        ++draft_stats_.aborted_reasons[std::size_t(DraftAbortReason::MissingStats)];
        ++stats_[std::size_t(SpecSource::None)].decisions;
        return out;
    }

    const int q_count = std::min({mtp_avail, position_count, kDraftPolicyMaxDrafts});

    // Blend observed per-position acceptance into positions the caller left unscored. The q
    // statistics themselves still drive the hard prefix threshold; telemetry only refines the
    // expected tok/rd (and the rate gate).
    std::array<DraftPositionStats, kDraftPolicyMaxDrafts> adjusted{};
    const DraftPositionStats* q = positions;
    bool overridden = false;
    for (int i = 0; i < q_count; ++i) {
        adjusted[std::size_t(i)] = positions[i];
        if (adjusted[std::size_t(i)].acceptance < 0.0f ||
            !std::isfinite(adjusted[std::size_t(i)].acceptance)) {
            if (draft_stats_.offered_per_position[std::size_t(i)] > 0) {
                adjusted[std::size_t(i)].acceptance = float(draft_stats_.acceptance(i));
                overridden                          = true;
            }
        }
    }
    if (overridden) q = adjusted.data();

    out.policy = plan_draft(draft_policy_, q, q_count, max_verify_width, context_drafts,
                            base_seconds(), token_share(), cpu_delay(), cpu_token_seconds());

    if (out.policy.k > 0) {
        out.spec = {SpecSource::Mtp, out.policy.k, out.policy.expected_tokens_per_round, false};
        ++draft_stats_.drafted_rounds;
        draft_stats_.proposed_drafts += std::uint64_t(out.policy.k);
    } else {
        out.spec = {SpecSource::None, 0, out.policy.expected_tokens_per_round, false};
        ++draft_stats_.plain_rounds;
    }
    ++draft_stats_.decisions;
    if (out.policy.reason != DraftAbortReason::Unset)
        ++draft_stats_.aborted_reasons[std::size_t(out.policy.reason)];
    ++stats_[std::size_t(out.spec.source)].decisions;
    return out;
}

void SpeculationController::record_sampled_outcome(int offered, int accepted) {
    offered = std::clamp(offered, 0, kDraftPolicyMaxDrafts);
    if (offered <= 0) return;
    accepted = std::clamp(accepted, 0, offered);
    ++draft_stats_.rounds;
    draft_stats_.drafts_offered += std::uint64_t(offered);
    draft_stats_.drafts_accepted += std::uint64_t(accepted);
    for (int i = 0; i < offered; ++i) {
        ++draft_stats_.offered_per_position[std::size_t(i)];
        if (i < accepted) ++draft_stats_.accepted_per_position[std::size_t(i)];
    }
}

void SpeculationController::record_step(int T, double seconds, double cpu_seconds) {
    if (T < 1 || T > kMaxWidth || !(seconds > 0.0) || !std::isfinite(seconds)) return;
    if (!(cpu_seconds >= 0.0) || !std::isfinite(cpu_seconds)) cpu_seconds = 0.0;
    ++measured_[std::size_t(T - 1)];
    const double t = double(T);
    if (!measured_any_) {
        base_ = std::max(0.1 * seconds, seconds - cpu_delay_ * cpu_seconds) /
                (1.0 + token_share_ * t);
        cpu_token_    = cpu_seconds / t;
        recent_width_ = t;
        recent_cpu_   = cpu_seconds;
        measured_any_ = true;
        return;
    }
    const double error = seconds - (base_ * (1.0 + token_share_ * t) + cpu_delay_ * cpu_seconds);
    const double dc    = cpu_seconds - recent_cpu_;
    const double dt    = t - recent_width_;
    const double c_floor = 0.05 * base_;
    cpu_delay_ = std::clamp(cpu_delay_ + kCpuDelayRate * error * dc / (dc * dc + c_floor * c_floor),
                            0.0, kMaxCpuDelay);
    if (std::fabs(dt) >= 0.5) {
        token_share_ = std::clamp(
            token_share_ + kTokenShareRate * error * dt / (base_ * (dt * dt + 0.25)), kMinTokenShare,
            kMaxTokenShare);
    }
    base_ = std::max(1e-6, base_ + kBaseAlpha * error / (1.0 + token_share_ * t));
    cpu_token_ += kCpuTokenAlpha * (cpu_seconds / t - cpu_token_);
    recent_width_ += kBaseAlpha * (t - recent_width_);
    recent_cpu_ += kBaseAlpha * (cpu_seconds - recent_cpu_);
}

void SpeculationController::age_mtp(int offered) {
    for (int i = std::max(offered, 0); i < max_mtp_; ++i)
        mtp_weight_[std::size_t(i)] = std::max(kMinWeight, mtp_weight_[std::size_t(i)] * kWeightDecay);
}
void SpeculationController::record_mtp_outcome(int offered, int accepted) {
    if (offered <= 0) return;
    accepted = std::clamp(accepted, 0, offered);
    const int observed = std::min({offered, accepted + 1, max_mtp_});
    for (int i = 0; i < observed; ++i) {
        double& w = mtp_weight_[std::size_t(i)];
        w         = std::min(kMaxWeight, w + 1.0);
        mtp_accept_[std::size_t(i)] +=
            ((i < accepted ? 1.0 : 0.0) - mtp_accept_[std::size_t(i)]) / w;
    }
    age_mtp(offered);
    auto& s = stats_[std::size_t(SpecSource::Mtp)];
    ++s.rounds;
    s.drafts_offered += std::uint64_t(offered);
    s.drafts_accepted += std::uint64_t(accepted);
}
void SpeculationController::record_lookup_outcome(int window, int offered, int accepted) {
    if (offered <= 0) return;
    accepted = std::clamp(accepted, 0, offered);
    if (const int w = window_index(window); w >= 0) {
        double& a = lookup_accept_[std::size_t(w)];
        for (int i = 1; i <= std::min(offered, accepted + 1); ++i)
            a += kLookupAlpha * ((i <= accepted ? 1.0 : 0.0) - a);
    }
    auto& s = stats_[std::size_t(SpecSource::Lookup)];
    ++s.rounds;
    s.drafts_offered += std::uint64_t(offered);
    s.drafts_accepted += std::uint64_t(accepted);
}
void SpeculationController::record_plain_round() {
    age_mtp(0);
    ++stats_[std::size_t(SpecSource::None)].rounds;
}
double SpeculationController::tokens_per_round() const {
    std::uint64_t rounds = 0, tokens = 0;
    for (const auto& s : stats_) {
        rounds += s.rounds;
        tokens += s.rounds + s.drafts_accepted;
    }
    return rounds ? double(tokens) / double(rounds) : 0.0;
}

void SpeculationController::record_sampled_outcome(int offered, int accepted, int support_width,
                                                   float draft_confidence, float draft_entropy) {
    offered = std::clamp(offered, 0, kMaxModelDrafts);
    if (offered <= 0) return;
    accepted = std::clamp(accepted, 0, offered);
    ++sampled_.rounds;
    sampled_.drafts_offered += std::uint64_t(offered);
    sampled_.drafts_accepted += std::uint64_t(accepted);
    sampled_.top_k          = std::clamp(support_width, 0, kSampledSupportDefault);
    sampled_.support_width  = sampled_.top_k;
    sampled_.last_draft_confidence =
        draft_confidence >= 0.0f && std::isfinite(draft_confidence) ? draft_confidence : 0.0f;
    sampled_.last_draft_entropy =
        draft_entropy >= 0.0f && std::isfinite(draft_entropy) ? draft_entropy : 0.0f;
    for (int i = 0; i < offered; ++i) {
        ++sampled_.offered_per_position[std::size_t(i)];
        if (i < accepted) ++sampled_.accepted_per_position[std::size_t(i)];
    }
}

int SpeculationController::sampled_width(int max_k) const {
    max_k = std::clamp(max_k, 0, kMaxModelDrafts);
    if (max_k <= 0) return 0;
    // Draft-side confidence gate: a q whose top-1 probability is below 1% cannot cover enough
    // target mass for the first draft to pay for its verify row; spend the round plain instead.
    // The value describes the drafts the drafter just produced, i.e. exactly the incoming set.
    if (sampled_.rounds > 0 && sampled_.last_draft_confidence > 0.0f &&
        sampled_.last_draft_confidence < kSampledMinConfidence) {
        return 0;
    }
    // A single draft is the safe probe: it is the cheapest verify shape and its acceptance is the
    // number that decides whether any wider chain can pay for itself.
    if (sampled_.rounds < std::uint64_t(kSampledWarmupRounds)) return 1;

    int observed = 0;
    for (int i = 0; i < kMaxModelDrafts; ++i)
        if (sampled_.offered_per_position[std::size_t(i)] > 0) observed = i + 1;
    // Explore at most one position beyond the widest one observed so far. Every additional draft
    // has to earn its row; the telemetry supplies accepted/offered per position. The single
    // unobserved exploration position is credited with the last observed position's survival:
    // crediting it with zero made a wider probe strictly slower than the current width with no
    // upside, so the width could never leave k=1 and the tree/chain producer was always verified
    // as a one-draft chain. Once the probe round runs, its real position acceptance replaces the
    // prior on the next call.
    const int explore = std::min(max_k, observed + 1);
    if (explore <= 0) return 1;
    const auto estimated_acceptance = [&](int position) {
        if (position < observed) return sampled_.acceptance(position);
        if (observed > 0) return sampled_.acceptance(observed - 1);
        return 0.0;
    };

    const double plain = 1.0 / step_latency(1);
    int best_k         = 0;
    double best_rate   = plain * (1.0 + kSampledMargin);
    for (int k = 1; k <= explore; ++k) {
        double tokens = 1.0;  // anchor
        for (int i = 0; i < k; ++i) tokens += estimated_acceptance(i);
        const double rate = tokens / step_latency(1 + k);
        if (rate > best_rate) {
            best_rate = rate;
            best_k    = k;
        }
    }
    return best_k;
}

namespace {

bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return false;
    const std::string_view text(value);
    return text != "0" && text != "false" && text != "off" && text != "no";
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value) return fallback;
    return int(std::clamp<long>(parsed, -1000000, 1000000));
}

SampledVerifyProbe g_sampled_verify_probe = nullptr;

}  // namespace

SampledSpecConfig SampledSpecConfig::from_env() {
    SampledSpecConfig config;
    config.enabled     = env_flag("QWR_SPEC_SAMPLED");
    config.stats       = env_flag("QWR_SPEC_STATS");
    config.top_k       = std::clamp(env_int("QWR_SPEC_TOP_K", kSampledSupportDefault), 1,
                                    kSampledSupportDefault);
    config.min_support = std::clamp(env_int("QWR_SPEC_MIN_SUPPORT", 2), 1, kSampledSupportDefault);
    config.max_drafts  = std::clamp(env_int("QWR_SPEC_MAX_DRAFTS", 0), 0, kSampledMaxDrafts);
    return config;
}

void set_sampled_verify_probe(SampledVerifyProbe probe) {
    g_sampled_verify_probe = probe;
}

SampledVerifyCapability sampled_verify_capability() {
    if (g_sampled_verify_probe != nullptr) return g_sampled_verify_probe();
#if defined(QWR_EXACT_SAMPLED_VERIFY)
    // The sampled-verify owner defines this when the exact accept/correction kernels and their
    // StepRunner dispatch are compiled. A probe can override the widths for a narrower build.
    return SampledVerifyCapability{true, true, SpeculationController::kMaxWidth,
                                   SpeculationController::kMaxModelDrafts, kSampledSupportDefault};
#else
    return SampledVerifyCapability{};
#endif
}

SampledSpecDecision evaluate_sampled_spec(const SampledSpecConfig& config,
                                          const SampledVerifyCapability& caps, float temperature,
                                          int requested_top_k, SpecSource proposed_source,
                                          int proposed_k, int telemetry_k) {
    SampledSpecDecision d;
    d.temperature = temperature;
    d.top_k       = requested_top_k > 0 ? requested_top_k : config.top_k;
    if (temperature <= 0.0f) {
        // The greedy/temp=0 path is untouched by this policy; pass the controller's decision
        // through so callers can assert that behaviour without special-casing. `draft` mirrors the
        // passed-through choice (a non-empty proposal is still the controller's choice to draft;
        // the greedy verifier licenses it, not the exact sampled verifier).
        d.status      = SampledSpecStatus::TemperatureZero;
        d.passthrough = true;
        d.source      = proposed_source;
        d.k           = std::max(proposed_k, 0);
        // Report the controller's own draft decision; the caller still executes it verbatim.
        d.draft       = d.source != SpecSource::None && d.k > 0;
        return d;
    }
    if (!config.enabled) {
        d.status = SampledSpecStatus::Disabled;
        return d;
    }
    if (!caps.compiled || !caps.enabled || caps.support_width <= 0) {
        d.status = SampledSpecStatus::VerifyUnavailable;
        return d;
    }
    d.support_width = caps.support_width;
    int top_k       = requested_top_k > 0 ? requested_top_k : config.top_k;
    top_k           = std::clamp(top_k, 1, caps.support_width);
    d.top_k         = top_k;
    const int min_support = std::max(2, config.min_support);
    if (caps.support_width < min_support || top_k < min_support) {
        d.status = SampledSpecStatus::TinySupport;
        return d;
    }
    if (caps.max_verify_width < 2 || caps.max_draft_width < 1) {
        d.status = SampledSpecStatus::WidthUnavailable;
        return d;
    }
    d.active = true;
    if (proposed_source == SpecSource::Lookup) {
        // Lookup proposals are not accompanied by a q distribution, so they cannot be verified
        // exactly; they keep the plain path.
        d.status = SampledSpecStatus::LookupUnsupported;
        return d;
    }
    if (proposed_source != SpecSource::Mtp) {
        d.status = SampledSpecStatus::NoProposal;
        return d;
    }
    int limit = caps.max_draft_width;
    limit     = std::min(limit, caps.max_verify_width - 1);
    if (config.max_drafts > 0) limit = std::min(limit, config.max_drafts);
    if (limit < 1) {
        d.status = SampledSpecStatus::WidthUnavailable;
        d.active = false;
        return d;
    }
    // QWR_W12_MEGAMTP: the offered width is the native MTP chain, not the adaptive probe result.
    // The exact sampled verifier still couples every accept/reject to the target distribution, so
    // widening here stays distribution-exact; only the *number* of offered columns changes. Default
    // OFF keeps the adaptive clamp this policy was tuned on.
    static const bool megamtp = [] {
        const char* v = std::getenv("QWR_W12_MEGAMTP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    int k = std::clamp(proposed_k, 0, limit);
    if (telemetry_k >= 0 && !megamtp) k = std::min(k, telemetry_k);
    if (k <= 0) {
        d.status = SampledSpecStatus::AcceptanceBound;
        return d;
    }
    d.status = SampledSpecStatus::Drafting;
    d.draft  = true;
    d.source = SpecSource::Mtp;
    d.k      = k;
    return d;
}

}  // namespace qwr::engine
