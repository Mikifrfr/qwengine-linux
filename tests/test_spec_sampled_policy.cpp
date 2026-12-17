// Host-only policy tests for QWR_SPEC_SAMPLED (exact sampled speculative verification).
//
// The device kernel is owned by the w4-spec-a workstream; this test pins the host contract:
// temp=0 is a byte-for-byte passthrough, temp>0 is gated on a compiled+enabled verifier, the
// matched support width defaults to 20, and tiny supports fall back to the plain path.
#include "engine/speculation.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace qwr::engine;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

SampledSpecConfig enabled_config(int top_k = kSampledSupportDefault, int min_support = 2,
                                 int max_drafts = 0) {
    SampledSpecConfig config;
    config.enabled     = true;
    config.stats       = false;
    config.top_k       = top_k;
    config.min_support = min_support;
    config.max_drafts  = max_drafts;
    return config;
}

SampledVerifyCapability supported(int support_width = kSampledSupportDefault,
                                  int max_verify_width = 8, int max_draft_width = 7) {
    SampledVerifyCapability caps;
    caps.compiled        = true;
    caps.enabled         = true;
    caps.support_width   = support_width;
    caps.max_verify_width = max_verify_width;
    caps.max_draft_width  = max_draft_width;
    return caps;
}

void test_temperature_zero_passthrough() {
    const SampledSpecConfig config = enabled_config();
    const SampledVerifyCapability caps = supported();

    // The temp=0 path must never be re-clamped by this policy, even when the capability would
    // limit the width to three drafts.
    SampledVerifyCapability narrow = caps;
    narrow.max_draft_width         = 3;
    const SampledSpecDecision d = evaluate_sampled_spec(config, narrow, 0.0f, 0, SpecSource::Mtp,
                                                        7, 7);
    require(d.passthrough, "temp=0 must be a passthrough");
    require(d.status == SampledSpecStatus::TemperatureZero, "temp=0 status");
    require(d.draft && d.source == SpecSource::Mtp && d.k == 7, "temp=0 keeps the controller choice");

    // Temperature 0 is also untouched when the verifier is not compiled at all.
    SampledVerifyCapability unsupported;
    const SampledSpecDecision d2 =
        evaluate_sampled_spec(config, unsupported, 0.0f, 20, SpecSource::Lookup, 4, 4);
    require(d2.passthrough && d2.source == SpecSource::Lookup && d2.k == 4,
            "temp=0 bypasses capability checks");
}

void test_temperature_one_matched_top_k() {
    const SampledSpecConfig config = enabled_config();
    const SampledVerifyCapability caps = supported();

    // Request-time preparation (no proposal yet): resolve the support but draft nothing.
    const SampledSpecDecision ready = evaluate_sampled_spec(config, caps, 1.0f, 0);
    require(ready.active && !ready.draft && ready.status == SampledSpecStatus::NoProposal &&
                ready.top_k == 20,
            "request-time support resolution");

    const SampledSpecDecision d =
        evaluate_sampled_spec(config, caps, 1.0f, 0, SpecSource::Mtp, 7, 7);
    require(d.active && d.draft, "temp=1 with a supported verifier drafts");
    require(d.status == SampledSpecStatus::Drafting, "temp=1 status");
    require(d.temperature == 1.0f, "target and draft temperature are the same value");
    require(d.top_k == 20, "default support width is 20");
    require(d.k == 7 && d.width() == 8, "draft width fits the verifier");

    // A client top_k above the cap resolves to the same default support used by plain sampling.
    const SampledSpecDecision wide =
        evaluate_sampled_spec(config, caps, 1.0f, 256, SpecSource::Mtp, 7, 7);
    require(wide.top_k == 20, "top_k > cap resolves to 20");

    // A client top_k inside the support is preserved on both sides.
    const SampledSpecDecision five =
        evaluate_sampled_spec(config, caps, 1.0f, 5, SpecSource::Mtp, 7, 7);
    require(five.top_k == 5, "requested top_k inside the support is preserved");

    // A verifier narrower than the sampler clamps the matched width to its exact support.
    const SampledSpecDecision narrow =
        evaluate_sampled_spec(config, supported(8, 8, 7), 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(narrow.top_k == 8, "support width clamps the matched top_k");
}

void test_unsupported_verify() {
    const SampledSpecConfig config = enabled_config();

    SampledVerifyCapability caps = supported();
    caps.compiled                = false;
    SampledSpecDecision d =
        evaluate_sampled_spec(config, caps, 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft, "compiled=false falls back to plain");
    require(d.status == SampledSpecStatus::VerifyUnavailable, "compiled=false status");

    caps = supported();
    caps.enabled = false;
    d = evaluate_sampled_spec(config, caps, 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft, "enabled=false falls back to plain");

    // With the env flag off the policy must be inert even when the kernel is present.
    SampledSpecConfig off = config;
    off.enabled           = false;
    d = evaluate_sampled_spec(off, supported(), 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft && d.status == SampledSpecStatus::Disabled, "flag off is inert");
}

void test_tiny_support() {
    const SampledSpecConfig config = enabled_config();

    // A one-candidate support cannot represent the residual max(0, p-q): fallback to plain.
    SampledSpecDecision d =
        evaluate_sampled_spec(config, supported(1, 8, 7), 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft, "support_width=1 falls back");
    require(d.status == SampledSpecStatus::TinySupport, "support_width=1 status");

    // The request can also ask for a support below the minimum.
    d = evaluate_sampled_spec(config, supported(), 1.0f, 1, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft, "top_k below min_support falls back");
    require(d.status == SampledSpecStatus::TinySupport, "requested tiny support status");

    // A verifier that cannot accept even one draft is a width fallback, not a crash.
    d = evaluate_sampled_spec(config, supported(20, 1, 1), 1.0f, 20, SpecSource::Mtp, 7, 7);
    require(!d.active && !d.draft, "max_verify_width=1 falls back");
    require(d.status == SampledSpecStatus::WidthUnavailable, "empty verify width status");
}

void test_source_and_width_adaptation() {
    const SampledSpecConfig config = enabled_config();

    // Lookup proposals have no q distribution; they stay on the plain path.
    SampledSpecDecision d =
        evaluate_sampled_spec(config, supported(), 1.0f, 20, SpecSource::Lookup, 7, 7);
    require(d.active && !d.draft && d.status == SampledSpecStatus::LookupUnsupported,
            "lookup is not exactly verifiable");

    // Verifier capacity clamps the proposed width.
    d = evaluate_sampled_spec(config, supported(20, 8, 3), 1.0f, 20, SpecSource::Mtp, 7, -1);
    require(d.draft && d.k == 3, "max_draft_width clamps k");

    d = evaluate_sampled_spec(config, supported(20, 2, 7), 1.0f, 20, SpecSource::Mtp, 7, -1);
    require(d.draft && d.k == 1, "max_verify_width clamps k to T-1");

    // Telemetry can shrink the width, and a zero-width verdict falls back to plain.
    d = evaluate_sampled_spec(config, supported(), 1.0f, 20, SpecSource::Mtp, 7, 1);
    require(d.draft && d.k == 1, "telemetry shrinks k");
    d = evaluate_sampled_spec(config, supported(), 1.0f, 20, SpecSource::Mtp, 7, 0);
    require(d.active && !d.draft && d.status == SampledSpecStatus::AcceptanceBound,
            "telemetry zero width falls back");

    // QWR_SPEC_MAX_DRAFTS is an explicit cap on top of the capability width.
    SampledSpecConfig capped = enabled_config(kSampledSupportDefault, 2, 2);
    d = evaluate_sampled_spec(capped, supported(20, 8, 7), 1.0f, 20, SpecSource::Mtp, 7, -1);
    require(d.draft && d.k == 2, "QWR_SPEC_MAX_DRAFTS clamps k");
}

void set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr && value[0] != '\0') {
        (void)setenv(name, value, 1);
    } else {
        (void)unsetenv(name);
    }
#endif
}

void test_env_contract() {
    constexpr std::array<const char*, 5> names{
        "QWR_SPEC_SAMPLED", "QWR_SPEC_STATS", "QWR_SPEC_TOP_K", "QWR_SPEC_MIN_SUPPORT",
        "QWR_SPEC_MAX_DRAFTS"};
    std::array<std::string, names.size()> saved;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (const char* value = std::getenv(names[i]); value != nullptr) saved[i] = value;
    }
    set_test_env("QWR_SPEC_SAMPLED", "1");
    set_test_env("QWR_SPEC_STATS", "1");
    set_test_env("QWR_SPEC_TOP_K", "7");
    set_test_env("QWR_SPEC_MIN_SUPPORT", "1");
    set_test_env("QWR_SPEC_MAX_DRAFTS", "3");
    SampledSpecConfig config = SampledSpecConfig::from_env();
    require(config.enabled && config.stats, "QWR_SPEC_SAMPLED/STATS parsing");
    require(config.top_k == 7 && config.min_support == 1 && config.max_drafts == 3,
            "QWR_SPEC_TOP_K/MIN_SUPPORT/MAX_DRAFTS parsing");

    set_test_env("QWR_SPEC_SAMPLED", "0");
    set_test_env("QWR_SPEC_TOP_K", "999");
    set_test_env("QWR_SPEC_MIN_SUPPORT", "");
    set_test_env("QWR_SPEC_MAX_DRAFTS", "");
    config = SampledSpecConfig::from_env();
    require(!config.enabled, "QWR_SPEC_SAMPLED=0 disables");
    require(config.top_k == 20 && config.min_support == 2 && config.max_drafts == 0,
            "env defaults/clamps");

    for (std::size_t i = 0; i < names.size(); ++i) {
        if (saved[i].empty()) {
            set_test_env(names[i], "");
        } else {
            set_test_env(names[i], saved[i].c_str());
        }
    }
}

void test_controller_telemetry_and_width() {
    SpeculationController controller(SpeculationMode::DFlash, kSampledMaxDrafts, 7);

    // No telemetry yet: the safe probe is one draft.
    require(controller.sampled_width(7) == 1, "warmup width is one draft");

    // Eight rounds at width 7 with no acceptance must select the plain path.
    for (int i = 0; i < SpeculationController::kSampledWarmupRounds; ++i)
        controller.record_sampled_outcome(7, 0, 20);
    const SampledSpecStats& low = controller.sampled_stats();
    require(low.rounds == 8 && low.drafts_offered == 56 && low.drafts_accepted == 0,
            "low-acceptance counters");
    require(low.acceptance() == 0.0 && low.acceptance(0) == 0.0, "low-acceptance ratios");
    require(controller.sampled_width(7) == 0, "no accepted draft -> plain");

    // All accepted: the width can grow to the proposed cap and per-position a_i is reported.
    SpeculationController good(SpeculationMode::DFlash, kSampledMaxDrafts, 7);
    for (int i = 0; i < SpeculationController::kSampledWarmupRounds; ++i)
        good.record_sampled_outcome(7, 7, 20);
    require(good.sampled_width(7) == 7, "full acceptance grows to the proposed width");
    require(good.sampled_stats().acceptance(0) == 1.0, "position acceptance a0");
    require(good.sampled_stats().acceptance(6) == 1.0, "position acceptance a6");
    require(good.sampled_stats().tokens_per_round() == 8.0, "tokens/round = anchor + drafts");

    // Gradual widening: warmup ran one-draft rounds only. After warmup the unobserved next
    // position must be probed using the last observed survival instead of a zero prior, otherwise
    // the width is pinned at 1 forever and tree/chain producers are always verified as T=2 chains.
    SpeculationController gradual(SpeculationMode::Mtp, 7, 0);
    for (int i = 0; i < SpeculationController::kSampledWarmupRounds; ++i)
        gradual.record_sampled_outcome(1, 1, 20);
    const int widened = gradual.sampled_width(7);
    require(widened == 2, "warmup at width 1 probes width 2 using observed survival");
    require(gradual.sampled_stats().acceptance(1) == 0.0,
            "unobserved position is not reported as measured");

    // One accepted outcome at the probed width moves the observed frontier and keeps adapting.
    for (int i = 0; i < 8; ++i) gradual.record_sampled_outcome(2, 2, 20);
    require(gradual.sampled_width(7) == 3, "accepted probe advances to the next unobserved width");

    // Zero acceptance at width 1 still selects plain.
    SpeculationController zero_one(SpeculationMode::Mtp, 7, 0);
    for (int i = 0; i < SpeculationController::kSampledWarmupRounds; ++i)
        zero_one.record_sampled_outcome(1, 0, 20);
    require(zero_one.sampled_width(7) == 0, "zero acceptance at width 1 falls back to plain");
}

void test_controller_plain_probe() {
    // A controller that fell back to plain (all rejections + slow wide verify) must still issue a
    // periodic one-draft probe so a faster verify stream can be re-measured instead of being
    // locked behind a stale latency model.
    SpeculationController ctrl(SpeculationMode::Mtp, 3, 0);
    ctrl.record_step(1, 0.017, 0.0);
    ctrl.record_step(4, 0.070, 0.0);
    for (int i = 0; i < 200; ++i) ctrl.record_mtp_outcome(1, 0);

    bool saw_plain = false;
    bool saw_probe = false;
    for (int i = 0; i < 400 && !saw_probe; ++i) {
        const SpecDecision d = ctrl.decide(3, 0, 0.0f);
        if (d.source == SpecSource::None && d.k == 0) saw_plain = true;
        if (d.probe && d.source == SpecSource::Mtp && d.k == 1) saw_probe = true;
    }
    require(saw_plain, "low acceptance + slow verify selects plain");
    require(saw_probe, "plain fallback still probes one draft periodically");
    require(ctrl.probes() > 0, "probe counter reports the recovery probe");
}

}  // namespace

int main() {
    try {
        test_temperature_zero_passthrough();
        test_temperature_one_matched_top_k();
        test_unsupported_verify();
        test_tiny_support();
        test_source_and_width_adaptation();
        test_env_contract();
        test_controller_telemetry_and_width();
        test_controller_plain_probe();
        std::cout << "spec sampled policy: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "spec sampled policy: FAIL: " << error.what() << "\n";
        return 1;
    }
}
