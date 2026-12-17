#include "engine/draft_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace qwr::engine {
namespace {

constexpr double kEps = 1e-12;

bool finite(double value) { return std::isfinite(value); }

bool env_flag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    const std::string_view text(value);
    if (text == "0" || text == "false" || text == "off" || text == "no") return false;
    return true;
}

double env_double(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    char* end         = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || !finite(parsed)) return fallback;
    return parsed;
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    char* end        = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0') return fallback;
    return int(std::clamp<long>(parsed, -1000000, 1000000));
}

double sanitize_prob(float value) {
    if (!finite(value)) return 0.0;
    return std::clamp(double(value), 0.0, 1.0);
}

double sanitize_entropy(float value) {
    if (!finite(value)) return 1.0;
    return std::clamp(double(value), 0.0, 1.0);
}

double sanitize_acceptance(float value, double fallback) {
    if (!finite(value) || value < 0.0f) return std::clamp(fallback, 0.0, 1.0);
    return std::clamp(double(value), 0.0, 1.0);
}

double step_latency(double base_seconds, double token_share, double cpu_delay,
                    double cpu_token_seconds, int T) {
    const double t = double(std::clamp(T, 1, kDraftPolicyMaxDrafts + 1));
    if (!finite(base_seconds) || base_seconds <= 0.0) base_seconds = 0.0045;
    if (!finite(token_share)) token_share = 0.0;
    token_share = std::clamp(token_share, 0.0, 10.0);
    if (!finite(cpu_delay) || cpu_delay < 0.0) cpu_delay = 0.0;
    if (!finite(cpu_token_seconds) || cpu_token_seconds < 0.0) cpu_token_seconds = 0.0;
    return std::max(1e-9, base_seconds * (1.0 + token_share * t) + cpu_delay * cpu_token_seconds * t);
}

}  // namespace

DraftPositionStats DraftPositionStats::from_probs(const float* probs, int n,
                                                  float acceptance) noexcept {
    DraftPositionStats stats;
    stats.acceptance = finite(acceptance) && acceptance >= 0.0f
                           ? float(std::clamp(double(acceptance), 0.0, 1.0))
                           : -1.0f;
    if (probs == nullptr || n <= 0) {
        stats.entropy_norm = 1.0f;
        return stats;
    }

    double sum = 0.0, top = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p = double(probs[i]);
        if (!finite(p) || p <= 0.0) continue;
        sum += p;
        top = std::max(top, p);
    }
    if (!(sum > 0.0)) {
        stats.entropy_norm = 1.0f;
        return stats;
    }

    stats.top1 = float(std::clamp(top / sum, 0.0, 1.0));

    double entropy = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p = double(probs[i]);
        if (!finite(p) || p <= 0.0) continue;
        const double q = p / sum;
        entropy -= q * std::log(q);
    }
    if (n > 1) entropy /= std::log(double(n));
    else entropy = 0.0;
    stats.entropy_norm = float(std::clamp(entropy, 0.0, 1.0));
    return stats;
}

bool DraftPolicyConfig::valid() const noexcept {
    return finite(min_prob) && min_prob > 0.0 && min_prob <= 1.0 && finite(entropy_weight) &&
           entropy_weight >= 0.0 && entropy_weight <= 1.0 && finite(rate_margin) &&
           rate_margin >= 0.0;
}

DraftPolicyConfig DraftPolicyConfig::from_env() {
    DraftPolicyConfig config;
    config.enabled = env_flag("QWR_SPEC_SAMPLED", false);

    config.has_min_prob = false;
    if (const char* value = std::getenv("QWR_DRAFT_MIN_PROB"); value != nullptr && *value != '\0') {
        char* end           = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end != value && *end == '\0' && finite(parsed) && parsed > 0.0 && parsed <= 1.0) {
            config.has_min_prob = true;
            config.min_prob     = parsed;
        }
    }

    config.max_drafts = std::clamp(env_int("QWR_SPEC_MAX_DRAFTS", 0), 0, kDraftPolicyMaxDrafts);
    config.entropy_weight =
        std::clamp(env_double("QWR_DRAFT_ENTROPY_WEIGHT", config.entropy_weight), 0.0, 1.0);
    config.rate_gate = env_flag("QWR_DRAFT_RATE_GATE", config.rate_gate);
    return config;
}

const char* to_string(DraftAbortReason reason) {
    switch (reason) {
    case DraftAbortReason::Unset: return "unset";
    case DraftAbortReason::NoProposal: return "no_proposal";
    case DraftAbortReason::MissingStats: return "missing_stats";
    case DraftAbortReason::WidthLimited: return "width_limited";
    case DraftAbortReason::PrefixBelowThreshold: return "prefix_below_threshold";
    case DraftAbortReason::RateLimited: return "rate_limited";
    case DraftAbortReason::Count: break;
    }
    return "?";
}

DraftPolicyDecision plan_draft(const DraftPolicyConfig& config, const DraftPositionStats* positions,
                               int available, int verify_width, int context_drafts,
                               double base_seconds, double token_share, double cpu_delay,
                               double cpu_token_seconds) noexcept {
    DraftPolicyDecision decision;
    decision.active = config.enabled && config.has_min_prob && config.valid();

    const int width = std::max(1, verify_width);
    const int avail = std::clamp(available, 0, kDraftPolicyMaxDrafts);
    const int ctx   = std::clamp(context_drafts, 0, kDraftPolicyMaxDrafts);
    int cap = std::min({avail, width - 1, ctx, kDraftPolicyMaxDrafts});
    if (config.max_drafts > 0) cap = std::min(cap, config.max_drafts);
    cap = std::max(cap, 0);
    decision.max_drafts = cap;

    const auto finish_plain = [&](DraftAbortReason reason) {
        decision.reason                    = reason;
        decision.k                         = 0;
        decision.aborted_at                = -1;
        decision.prefix_prob               = 1.0;
        decision.expected_accept           = 0.0;
        decision.expected_tokens           = 1.0;
        decision.latency_seconds =
            step_latency(base_seconds, token_share, cpu_delay, cpu_token_seconds, 1);
        decision.expected_tokens_per_round = 1.0 / decision.latency_seconds;
        return decision;
    };

    if (!decision.active) return finish_plain(DraftAbortReason::Unset);
    if (avail <= 0) return finish_plain(DraftAbortReason::NoProposal);
    if (cap <= 0) return finish_plain(DraftAbortReason::WidthLimited);
    if (positions == nullptr) return finish_plain(DraftAbortReason::MissingStats);

    const double min_prob       = std::clamp(config.min_prob, 0.0, 1.0);
    const double entropy_weight = std::clamp(config.entropy_weight, 0.0, 1.0);

    double tokens_at[kDraftPolicyMaxDrafts + 1]{};
    double prefix_at[kDraftPolicyMaxDrafts + 1]{};
    tokens_at[0] = 1.0;
    prefix_at[0] = 1.0;

    double prefix = 1.0, run = 1.0, tokens = 1.0;
    int prefix_k = 0, aborted_at = -1;
    DraftAbortReason reason = DraftAbortReason::WidthLimited;

    for (int i = 1; i <= cap; ++i) {
        const DraftPositionStats& position = positions[i - 1];
        const double top1 = sanitize_prob(position.top1);
        const double next = prefix * top1;
        // Strictly below the threshold aborts the chain; equality is kept. The tiny epsilon only
        // absorbs float->double rounding at the boundary (e.g. 0.5 * 0.7 vs 0.35).
        if (next < min_prob - 1e-9) {
            aborted_at = i;
            reason     = DraftAbortReason::PrefixBelowThreshold;
            break;
        }
        prefix = next;

        const double entropy = sanitize_entropy(position.entropy_norm);
        const double accept  = sanitize_acceptance(position.acceptance, top1);
        run *= accept * (1.0 - entropy_weight * entropy);
        tokens += run;

        prefix_k     = i;
        tokens_at[i] = tokens;
        prefix_at[i] = prefix;
    }

    int k            = prefix_k;
    double best_tokens = tokens_at[k];
    double best_rate =
        best_tokens / step_latency(base_seconds, token_share, cpu_delay, cpu_token_seconds, 1 + k);

    if (config.rate_gate && prefix_k > 0) {
        const double plain =
            1.0 / step_latency(base_seconds, token_share, cpu_delay, cpu_token_seconds, 1);
        const double floor = plain * (1.0 + std::max(0.0, config.rate_margin));
        double gate_rate   = floor;
        int gate_k         = 0;
        for (int j = 1; j <= prefix_k; ++j) {
            const double rate =
                tokens_at[j] /
                step_latency(base_seconds, token_share, cpu_delay, cpu_token_seconds, 1 + j);
            if (rate > gate_rate + kEps) {
                gate_rate = rate;
                gate_k    = j;
            }
        }
        if (gate_k < prefix_k) {
            k           = gate_k;
            best_tokens = tokens_at[k];
            best_rate   = best_tokens / step_latency(base_seconds, token_share, cpu_delay,
                                                     cpu_token_seconds, 1 + k);
            reason      = DraftAbortReason::RateLimited;
            aborted_at  = k + 1;
        }
    }

    decision.k                         = k;
    decision.aborted_at                = aborted_at;
    decision.prefix_prob               = prefix_at[k];
    decision.expected_tokens           = best_tokens;
    decision.expected_accept           = std::max(0.0, best_tokens - 1.0);
    decision.latency_seconds =
        step_latency(base_seconds, token_share, cpu_delay, cpu_token_seconds, 1 + k);
    decision.expected_tokens_per_round = best_rate;
    decision.reason                    = reason;
    return decision;
}

}  // namespace qwr::engine
