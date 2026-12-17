// Host-only tests for the confidence/entropy-adaptive sampled-draft policy. No HIP, no model
// files, no device work: every decision is pure arithmetic over per-position q statistics.
#include "engine/draft_policy.h"
#include "engine/speculation.h"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace qwr::engine;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) (void)setenv(name, value, 1);
    else (void)unsetenv(name);
#endif
}

void clear_policy_env() {
    set_env("QWR_SPEC_SAMPLED", nullptr);
    set_env("QWR_DRAFT_MIN_PROB", nullptr);
    set_env("QWR_SPEC_MAX_DRAFTS", nullptr);
    set_env("QWR_DRAFT_ENTROPY_WEIGHT", nullptr);
    set_env("QWR_DRAFT_RATE_GATE", nullptr);
}

DraftPolicyConfig policy_config(bool enabled = true, bool has_min_prob = true,
                                double min_prob = 0.35, int max_drafts = 0,
                                bool rate_gate = false) {
    DraftPolicyConfig config;
    config.enabled      = enabled;
    config.has_min_prob = has_min_prob;
    config.min_prob     = min_prob;
    config.max_drafts   = max_drafts;
    config.rate_gate    = rate_gate;
    return config;
}

std::vector<DraftPositionStats> positions(std::initializer_list<float> top1, float entropy = 0.2f,
                                          float acceptance = -1.0f) {
    std::vector<DraftPositionStats> out;
    out.reserve(top1.size());
    for (float p : top1) out.push_back(DraftPositionStats{p, entropy, acceptance});
    return out;
}

std::vector<DraftPositionStats> constant_positions(int n, float top1, float entropy = 0.2f) {
    std::vector<DraftPositionStats> out;
    out.reserve(std::size_t(n));
    for (int i = 0; i < n; ++i) out.push_back(DraftPositionStats{top1, entropy, -1.0f});
    return out;
}

DraftPolicyDecision run_plan(const DraftPolicyConfig& config,
                             const std::vector<DraftPositionStats>& q, int available = -1,
                             int verify_width = 8, int context_drafts = 14,
                             double base_seconds = 0.0045, double token_share = 0.06) {
    const int count = available < 0 ? int(q.size()) : available;
    return plan_draft(config, q.data(), count, verify_width, context_drafts, base_seconds,
                      token_share);
}

void test_probability_stats() {
    {
        const float probs[4] = {0.7f, 0.1f, 0.1f, 0.1f};
        const auto stats     = DraftPositionStats::from_probs(probs, 4);
        require(near(stats.top1, 0.7, 1e-6), "top1 from probs");
        require(stats.entropy_norm > 0.0f && stats.entropy_norm < 1.0f, "entropy in (0,1)");
        require(stats.acceptance < 0.0f, "derived acceptance is unset");
    }
    {
        const float probs[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        const auto stats     = DraftPositionStats::from_probs(probs, 4);
        require(near(stats.top1, 0.25, 1e-6), "uniform top1");
        require(near(stats.entropy_norm, 1.0, 1e-5), "uniform normalized entropy");
    }
    {
        const float probs[1] = {1.0f};
        const auto stats     = DraftPositionStats::from_probs(probs, 1, 0.4f);
        require(near(stats.top1, 1.0, 1e-6), "one-support top1");
        require(near(stats.entropy_norm, 0.0, 1e-6), "one-support entropy");
        require(near(stats.acceptance, 0.4, 1e-6), "explicit acceptance preserved");
    }
    {
        const float probs[3] = {0.0f, 0.0f, -1.0f};
        const auto stats     = DraftPositionStats::from_probs(probs, 3);
        require(near(stats.top1, 0.0, 1e-6), "empty support top1");
        require(near(stats.entropy_norm, 1.0, 1e-6), "empty support entropy");
    }
    {
        const float probs[2] = {2.0f, 2.0f};
        const auto stats     = DraftPositionStats::from_probs(probs, 2);
        require(near(stats.top1, 0.5, 1e-6), "unnormalized top1");
        require(near(stats.entropy_norm, 1.0, 1e-6), "unnormalized entropy");
    }
    std::cout << "  probability_stats ok\n";
}

void test_env_contract() {
    clear_policy_env();
    DraftPolicyConfig config = DraftPolicyConfig::from_env();
    require(!config.enabled && !config.has_min_prob, "policy defaults off / threshold unset");
    require(config.max_drafts == 0, "default max drafts");
    require(config.rate_gate, "rate gate defaults on");
    require(near(config.entropy_weight, 0.5), "default entropy weight");

    set_env("QWR_SPEC_SAMPLED", "1");
    config = DraftPolicyConfig::from_env();
    require(config.enabled && !config.has_min_prob, "sampled on, threshold still unset");

    set_env("QWR_DRAFT_MIN_PROB", "0.5");
    set_env("QWR_SPEC_MAX_DRAFTS", "3");
    set_env("QWR_DRAFT_ENTROPY_WEIGHT", "0.25");
    set_env("QWR_DRAFT_RATE_GATE", "0");
    config = DraftPolicyConfig::from_env();
    require(config.enabled && config.has_min_prob, "sampled + threshold on");
    require(near(config.min_prob, 0.5), "threshold parsed");
    require(config.max_drafts == 3, "max drafts parsed");
    require(near(config.entropy_weight, 0.25), "entropy weight parsed");
    require(!config.rate_gate, "rate gate parsed off");

    set_env("QWR_SPEC_MAX_DRAFTS", "99");
    require(DraftPolicyConfig::from_env().max_drafts == kDraftPolicyMaxDrafts,
            "max drafts clamps high");
    set_env("QWR_SPEC_MAX_DRAFTS", "-2");
    require(DraftPolicyConfig::from_env().max_drafts == 0, "max drafts clamps low");

    set_env("QWR_SPEC_SAMPLED", nullptr);
    set_env("QWR_DRAFT_MIN_PROB", "0.4");
    config = DraftPolicyConfig::from_env();
    require(!config.enabled && config.has_min_prob, "threshold alone does not enable");

    set_env("QWR_SPEC_SAMPLED", "1");
    set_env("QWR_DRAFT_MIN_PROB", "0");
    config = DraftPolicyConfig::from_env();
    require(!config.has_min_prob, "zero threshold is treated as unset");
    set_env("QWR_DRAFT_MIN_PROB", "1.5");
    require(!DraftPolicyConfig::from_env().has_min_prob, "out-of-range threshold rejected");

    clear_policy_env();
    config = DraftPolicyConfig::from_env();
    require(!config.enabled && !config.has_min_prob, "env cleanup");
    std::cout << "  env_contract ok\n";
}

void test_threshold_edges() {
    auto config = policy_config(true, true, 0.35, 0, false);

    const auto confident = positions({0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f});
    const auto decision  = run_plan(config, confident);
    require(decision.active, "policy active");
    require(decision.k == 3, "prefix keeps three drafts");
    require(decision.aborted_at == 4, "abort at fourth position");
    require(near(decision.prefix_prob, 0.9 * 0.8 * 0.7, 1e-6), "cumulative prefix probability");
    // Expected accepted drafts are the chain expectation, not the sum of per-position marginals:
    // a_i = q_i(top1) * (1 - entropy_weight * H_i) = q_i * 0.9 here, and position i only counts
    // when every earlier draft survived, so tokens = 1 + a1 + a1*a2 + a1*a2*a3.
    require(near(decision.expected_tokens, 2.760615956170559, 1e-6), "expected tokens");
    require(near(decision.expected_accept, 1.760615956170559, 1e-6),
            "expected accepted drafts");
    require(decision.expected_tokens_per_round > 0.0, "positive tok/rd estimate");
    require(decision.reason == DraftAbortReason::PrefixBelowThreshold, "threshold reason");

    const auto first_low = positions({0.34f, 0.9f, 0.9f});
    const auto zero      = run_plan(config, first_low);
    require(zero.k == 0 && zero.aborted_at == 1, "first low confidence aborts immediately");
    require(zero.reason == DraftAbortReason::PrefixBelowThreshold, "first-position reason");
    require(near(zero.expected_tokens, 1.0), "plain token count");
    require(near(zero.expected_tokens_per_round, 1.0 / (0.0045 * 1.06), 1e-9), "plain rate");

    // Equality at the threshold is kept; only strictly-below aborts.
    auto boundary_config = policy_config(true, true, 0.25, 0, false);
    const auto boundary  = run_plan(boundary_config, positions({0.5f, 0.5f, 0.5f}));
    require(boundary.k == 2 && boundary.aborted_at == 3, "threshold equality kept");
    require(near(boundary.prefix_prob, 0.25, 1e-9), "boundary prefix");

    auto perfect_config = policy_config(true, true, 1.0, 0, false);
    const auto perfect  = run_plan(perfect_config, positions({1.0f, 1.0f, 0.999f}));
    require(perfect.k == 2 && perfect.aborted_at == 3, "threshold 1 keeps only certainty");

    const auto disabled = run_plan(policy_config(false, true, 0.1, 0, false), confident);
    require(!disabled.active && disabled.k == 0, "disabled policy");
    require(disabled.reason == DraftAbortReason::Unset, "disabled reason");

    const auto no_threshold = run_plan(policy_config(true, false, 0.1, 0, false), confident);
    require(!no_threshold.active && no_threshold.k == 0, "unset threshold stays inert");
    require(no_threshold.reason == DraftAbortReason::Unset, "unset threshold reason");

    const auto invalid_threshold = run_plan(policy_config(true, true, 0.0, 0, false), confident);
    require(!invalid_threshold.active && invalid_threshold.k == 0, "invalid threshold inert");

    std::cout << "  threshold_edges ok\n";
}

void test_width_and_context_clamps() {
    auto config = policy_config(true, true, 0.35, 0, false);
    const auto all = constant_positions(10, 1.0f, 0.0f);

    require(run_plan(config, all, -1, 8).k == 7, "T=8 keeps seven drafts");
    require(run_plan(config, all, -1, 4).k == 3, "T=4 keeps three drafts");
    require(run_plan(config, all, -1, 2).k == 1, "T=2 keeps one draft");
    {
        const auto d = run_plan(config, all, -1, 1);
        require(d.k == 0 && d.reason == DraftAbortReason::WidthLimited, "T=1 cannot draft");
        require(near(d.expected_tokens_per_round, 1.0 / (0.0045 * 1.06), 1e-9),
                "width-limited rate is plain");
    }
    require(run_plan(config, all, -1, 8, 3).k == 3, "context clamp");
    require(run_plan(config, all, 2, 8, 14).k == 2, "available clamp");

    auto capped = config;
    capped.max_drafts = 2;
    require(run_plan(capped, all, -1, 8).k == 2, "QWR_SPEC_MAX_DRAFTS clamp");
    capped.max_drafts = 99;
    require(run_plan(capped, all, -1, 8).k == 7, "oversized max_drafts sanitized");

    const auto full = run_plan(config, all, -1, 8);
    require(full.reason == DraftAbortReason::WidthLimited && full.aborted_at == -1,
            "width-limited reason");

    std::cout << "  width_context_clamps ok\n";
}

void test_zero_and_one_support() {
    auto config = policy_config(true, true, 0.35, 0, false);
    const auto one = positions({0.9f});
    const auto d1  = run_plan(config, one, -1, 2);
    require(d1.k == 1 && d1.aborted_at == -1, "single confident draft");
    require(near(d1.prefix_prob, 0.9, 1e-6), "single draft prefix");

    const auto low = run_plan(config, positions({0.1f}), -1, 2);
    require(low.k == 0 && low.aborted_at == 1, "single low-confidence draft aborts");

    const auto none = run_plan(config, positions({}));
    require(none.k == 0 && none.reason == DraftAbortReason::NoProposal, "zero proposals");
    require(none.active, "policy still active without proposals");

    const auto missing =
        plan_draft(config, nullptr, 3, 8, 14, 0.0045, 0.06);
    require(missing.k == 0 && missing.reason == DraftAbortReason::MissingStats,
            "missing q statistics");
    require(near(missing.expected_tokens_per_round, 1.0 / (0.0045 * 1.06), 1e-9),
            "missing stats rate is plain");

    std::cout << "  zero_one_support ok\n";
}

void test_monotonic_confidence() {
    auto config = policy_config(true, true, 0.35, 0, false);
    int previous_k = 0;
    double previous_tokens = 0.0;
    double previous_rate = 0.0;
    for (int step = 1; step <= 19; ++step) {
        const float top1 = float(step) / 20.0f;
        const auto q     = constant_positions(8, top1, 0.2f);
        const auto d     = run_plan(config, q);
        require(d.k >= previous_k, "k is monotonic in top1 confidence");
        require(d.expected_tokens + 1e-12 >= previous_tokens, "tokens monotonic in confidence");
        require(d.expected_tokens_per_round + 1e-9 >= previous_rate, "rate monotonic in confidence");
        previous_k      = d.k;
        previous_tokens = d.expected_tokens;
        previous_rate   = d.expected_tokens_per_round;
    }
    std::cout << "  monotonic_confidence ok\n";
}

void test_entropy_adaptivity() {
    auto config = policy_config(true, true, 0.35, 0, true);
    const auto q = constant_positions(8, 0.7f);

    int previous_k = 99;
    double previous_rate = 1e9;
    int first_k = -1, last_k = -1;
    for (int i = 0; i <= 10; ++i) {
        const float entropy = float(i) / 10.0f;
        auto sample         = q;
        for (auto& position : sample) position.entropy_norm = entropy;
        const auto d = run_plan(config, sample, -1, 8, 14, 0.0045, 0.5);
        if (first_k < 0) first_k = d.k;
        last_k = d.k;
        require(d.k <= previous_k, "entropy never widens the chain");
        require(d.expected_tokens_per_round <= previous_rate + 1e-9,
                "entropy never raises tok/rd");
        previous_k    = d.k;
        previous_rate = d.expected_tokens_per_round;
    }
    require(first_k == 2, "low entropy keeps the threshold prefix");
    require(last_k < first_k, "high entropy rate-gates to a shorter chain");

    auto no_gate = config;
    no_gate.rate_gate = false;
    double previous_no_gate = 1e9;
    for (int i = 0; i <= 10; ++i) {
        auto sample = q;
        for (auto& position : sample) position.entropy_norm = float(i) / 10.0f;
        const auto d = run_plan(no_gate, sample, -1, 8, 14, 0.0045, 0.5);
        require(d.k == 2, "rate gate off keeps the threshold prefix");
        require(d.expected_tokens_per_round <= previous_no_gate + 1e-9,
                "entropy still lowers the reported rate");
        previous_no_gate = d.expected_tokens_per_round;
    }
    std::cout << "  entropy_adaptivity ok\n";
}

void test_determinism() {
    auto config = policy_config(true, true, 0.35, 0, true);
    const auto q = positions({0.88f, 0.77f, 0.66f, 0.55f, 0.44f, 0.33f});
    const auto reference = run_plan(config, q);
    for (int i = 0; i < 64; ++i) {
        const auto again = run_plan(config, q);
        require(again.active == reference.active && again.k == reference.k,
                "deterministic k");
        require(again.aborted_at == reference.aborted_at, "deterministic abort position");
        require(again.max_drafts == reference.max_drafts, "deterministic max width");
        require(again.reason == reference.reason, "deterministic reason");
        require(near(again.prefix_prob, reference.prefix_prob), "deterministic prefix");
        require(near(again.expected_accept, reference.expected_accept), "deterministic accept");
        require(near(again.expected_tokens, reference.expected_tokens), "deterministic tokens");
        require(near(again.expected_tokens_per_round, reference.expected_tokens_per_round),
                "deterministic rate");
    }

    SpeculationController a(SpeculationMode::DFlash, 7, 0);
    SpeculationController b(SpeculationMode::DFlash, 7, 0);
    a.set_draft_policy(config);
    b.set_draft_policy(config);
    const auto da = a.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    const auto db = b.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(da.spec.source == db.spec.source && da.spec.k == db.spec.k,
            "deterministic controller decision");
    require(near(da.spec.value, db.spec.value), "deterministic controller value");
    std::cout << "  determinism ok\n";
}

void test_controller_integration() {
    auto config = policy_config(true, true, 0.35, 0, false);
    SpeculationController controller(SpeculationMode::DFlash, 7, 0, config);
    const auto q = positions({0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f});

    const auto decision = controller.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(decision.drafted(), "controller drafts");
    require(decision.spec.source == SpecSource::Mtp, "model source");
    require(decision.spec.k == 3 && decision.spec.width() == 4, "controller width");
    require(near(decision.spec.value, decision.policy.expected_tokens_per_round),
            "controller value is the policy rate");

    auto stats = controller.draft_policy_stats();
    require(stats.decisions == 1 && stats.drafted_rounds == 1, "decision telemetry");
    require(stats.proposed_drafts == 3, "proposed draft telemetry");
    require(stats.plain_rounds == 0, "no plain round yet");
    require(stats.aborted(DraftAbortReason::PrefixBelowThreshold) == 1, "abort telemetry");
    require(stats.rounds == 0 && stats.drafts_offered == 0, "outcomes not recorded yet");

    controller.record_sampled_outcome(decision.spec.k, 2);
    stats = controller.draft_policy_stats();
    require(stats.rounds == 1 && stats.drafts_offered == 3 && stats.drafts_accepted == 2,
            "outcome telemetry");
    require(near(stats.acceptance(), 2.0 / 3.0), "overall acceptance");
    require(near(controller.sampled_acceptance(0), 1.0), "position 0 acceptance");
    require(near(controller.sampled_acceptance(1), 1.0), "position 1 acceptance");
    require(near(controller.sampled_acceptance(2), 0.0), "position 2 acceptance");
    require(near(stats.tokens_per_round(), 3.0), "telemetry tokens per round");

    const auto refined = controller.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(refined.spec.k == 3, "threshold unaffected by telemetry");
    require(!near(refined.policy.expected_tokens, decision.policy.expected_tokens),
            "observed acceptance refines the rate estimate");
    require(controller.draft_policy_stats().decisions == 2, "second decision counted");

    SpeculationController low(SpeculationMode::DFlash, 7, 0, config);
    const auto low_q = positions({0.1f, 0.9f, 0.9f});
    const auto low_decision = low.decide_sampled(7, low_q.data(), int(low_q.size()), 8, 7);
    require(!low_decision.drafted() && low_decision.spec.source == SpecSource::None,
            "low confidence falls back to plain");
    require(low_decision.spec.k == 0, "plain width");
    require(low_decision.policy.reason == DraftAbortReason::PrefixBelowThreshold,
            "low-confidence reason");
    require(low.draft_policy_stats().plain_rounds == 1, "plain round telemetry");

    SpeculationController no_proposal(SpeculationMode::DFlash, 7, 0, config);
    const auto empty = no_proposal.decide_sampled(0, q.data(), int(q.size()), 8, 7);
    require(empty.spec.source == SpecSource::None && empty.spec.k == 0, "no proposal is plain");
    require(empty.policy.reason == DraftAbortReason::NoProposal, "no proposal reason");
    require(no_proposal.draft_policy_stats().aborted(DraftAbortReason::NoProposal) == 1,
            "no proposal telemetry");

    SpeculationController missing(SpeculationMode::DFlash, 7, 0, config);
    const auto missing_stats = missing.decide_sampled(7, nullptr, 0, 8, 7);
    require(missing_stats.spec.source == SpecSource::None, "missing stats is plain");
    require(missing_stats.policy.reason == DraftAbortReason::MissingStats, "missing stats reason");
    require(missing.draft_policy_stats().aborted(DraftAbortReason::MissingStats) == 1,
            "missing stats telemetry");

    SpeculationController narrow(SpeculationMode::DFlash, 7, 0, config);
    const auto all = constant_positions(8, 1.0f, 0.0f);
    const auto narrow_decision = narrow.decide_sampled(7, all.data(), int(all.size()), 4, 7);
    require(narrow_decision.spec.k == 3, "verify width clamps controller width");
    require(narrow_decision.policy.reason == DraftAbortReason::WidthLimited,
            "verify width reason");

    std::cout << "  controller_integration ok\n";
}

void test_default_passthrough() {
    const auto q = positions({0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f});

    SpeculationController ordinary(SpeculationMode::DFlash, 7, 0);
    SpeculationController adaptive(SpeculationMode::DFlash, 7, 0);
    const auto expected = ordinary.decide(7, 0, 0.0f);
    const auto got      = adaptive.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(got.spec.source == expected.source && got.spec.k == expected.k,
            "policy off keeps the ordinary proposal");
    require(near(got.spec.value, expected.value), "policy off keeps the ordinary value");
    require(!got.policy.active && got.policy.reason == DraftAbortReason::Unset,
            "policy off is inert");
    require(adaptive.draft_policy_stats().decisions == 0, "inert policy records no decision");

    DraftPolicyConfig no_threshold;
    no_threshold.enabled      = true;
    no_threshold.has_min_prob = false;
    SpeculationController unset_threshold(SpeculationMode::DFlash, 7, 0, no_threshold);
    const auto unset = unset_threshold.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(unset.spec.source == expected.source && unset.spec.k == expected.k,
            "unset threshold keeps the ordinary proposal");
    require(!unset.policy.active, "unset threshold inert");

    // set_draft_policy is the engine owner's runtime seam.
    SpeculationController runtime(SpeculationMode::DFlash, 7, 0);
    runtime.set_draft_policy(policy_config(true, true, 0.35, 0, false));
    const auto configured = runtime.decide_sampled(7, q.data(), int(q.size()), 8, 7);
    require(configured.policy.active && configured.spec.k == 3, "runtime policy install");

    std::cout << "  default_passthrough ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_draft_policy]\n";
    try {
        test_probability_stats();
        test_env_contract();
        test_threshold_edges();
        test_width_and_context_clamps();
        test_zero_and_one_support();
        test_monotonic_confidence();
        test_entropy_adaptivity();
        test_determinism();
        test_controller_integration();
        test_default_passthrough();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
