// Host-only tests for the sampled prompt-lookup drafter (engine/lookup_draft).
//
// These cover the prompt-lookup const accessors, exact point-mass q, the common-prefix merge with
// DFlash proposals, seed/fallback modes, the total width cap, deterministic ordering and the
// default-off environment contract. No GPU calls are made.
#include "engine/lookup_draft.h"
#include "qwr/types.h"
#include "text/prompt_lookup.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwr;
using engine::DraftSlot;
using engine::DraftSource;
using engine::LookupDraftConfig;
using engine::LookupDraftMode;
using engine::LookupDraftResult;
using engine::LookupDraftTelemetry;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void require_close(float actual, float expected, float tolerance, const char* message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "FAIL: " << message << " (actual " << actual << ", expected " << expected
                  << ")\n";
        std::exit(1);
    }
}

bool same_tokens(std::span<const TokenId> actual, std::span<const TokenId> expected) {
    return actual.size() == expected.size() &&
           std::equal(actual.begin(), actual.end(), expected.begin());
}

void require_tokens(const LookupDraftResult& result, std::span<const TokenId> expected,
                    const char* message) {
    require(same_tokens(result.token_span(), expected), message);
    for (int i = 0; i < result.count; ++i) {
        require(result.slots[std::size_t(i)].token == result.tokens[std::size_t(i)],
                "slot/token alignment");
    }
}

// Every output column must expose an exact q: a point mass (n=1, p=1) or a normalised categorical
// distribution containing the selected token with positive mass.
void require_exact_q(const LookupDraftResult& result) {
    for (int i = 0; i < result.count; ++i) {
        const DraftSlot& slot = result.slots[std::size_t(i)];
        require(slot.token == result.tokens[std::size_t(i)], "slot/token alignment");
        if (slot.n == 1) {
            require(slot.ids[0] == slot.token, "point mass id");
            require(slot.probs[0] == 1.0F, "point mass probability");
            continue;
        }
        require(slot.n > 1 && slot.n <= engine::kLookupDraftSupport, "q support width");
        double sum      = 0.0;
        bool token_seen = false;
        for (int j = 0; j < slot.n; ++j) {
            require(std::isfinite(slot.probs[std::size_t(j)]) &&
                        slot.probs[std::size_t(j)] >= 0.0F,
                    "q probability valid");
            sum += static_cast<double>(slot.probs[std::size_t(j)]);
            if (slot.ids[std::size_t(j)] == slot.token && slot.probs[std::size_t(j)] > 0.0F) {
                token_seen = true;
            }
        }
        require(token_seen, "draft token inside q");
        require(std::abs(sum - 1.0) <= 2.0e-5, "q normalised");
    }
}

LookupDraftConfig make_config(LookupDraftMode mode, int width = engine::kLookupDraftWidth,
                              float fallback_confidence = 0.5F) {
    LookupDraftConfig config;
    config.mode                = mode;
    config.max_width           = width;
    config.fallback_confidence = fallback_confidence;
    return config;
}

std::array<DraftSlot, engine::kLookupDraftWidth> make_chain(std::initializer_list<TokenId> tokens,
                                                            float confidence) {
    std::array<DraftSlot, engine::kLookupDraftWidth> slots{};
    int index = 0;
    for (const TokenId token : tokens) {
        require(index < engine::kLookupDraftWidth, "synthetic chain fits");
        slots[std::size_t(index++)] = DraftSlot::point_mass(token, confidence);
    }
    return slots;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

class EnvGuard {
public:
    explicit EnvGuard(const char* name) : name_(name) {
        const char* value = std::getenv(name);
        present_          = value != nullptr;
        if (present_) { old_ = value; }
    }
    ~EnvGuard() { set_env(name_.c_str(), present_ ? old_.c_str() : nullptr); }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    std::string name_;
    std::string old_;
    bool present_ = false;
};

void test_prompt_lookup_accessors() {
    text::PromptLookup lookup;
    const std::vector<TokenId> context{1, 2, 3, 4, 7, 1, 2, 3, 4};
    std::array<TokenId, 5> out{};
    const auto count = lookup.propose(context, out);
    require(count == 5, "repeated suffix proposes 5 tokens");
    const std::array<TokenId, 5> expected{7, 1, 2, 3, 4};
    require(same_tokens(std::span<const TokenId>(out), std::span<const TokenId>(expected)),
            "repeated suffix continuation");
    require(lookup.last_window() == 1, "4-token window is selected");
    require(lookup.last_match() >= 4, "match length recorded");
    const auto last = lookup.last_proposal();
    require(last.size() == 5 && std::equal(last.begin(), last.end(), out.begin()),
            "last_proposal is a const view");
    const float probability = lookup.proposal_probability();
    require(probability > 0.0F && probability <= 0.97F, "proposal probability range");
    require_close(probability, std::exp(lookup.log_probability()), 1.0e-6F,
                  "proposal_probability == exp(log_probability)");
    require(!lookup.confident(), "long match is not yet over the confidence ceiling");

    text::PromptLookup none;
    const std::vector<TokenId> unique{10, 20, 30, 40, 50, 60, 70, 80};
    std::array<TokenId, 7> none_out{};
    require(none.propose(unique, none_out) == 0, "no match proposes nothing");
    require(none.last_proposal().empty(), "no-match proposal view empty");
    require(none.last_window() == -1 && none.last_match() == 0, "no-match window/match");
    require(none.proposal_probability() == 0.0F, "no-match probability zero");
    require(!none.confident(), "no-match is not confident");
    std::cout << "  prompt_lookup const accessors ok\n";
}

void test_prompt_lookup_window_priority() {
    // The 8-token suffix is [1..8] and its earlier occurrence continues with [5,6,7,8,...].
    // A newer 4-token occurrence of [5,6,7,8] continues with [1,2,3,4,...]; the longest window
    // must win deterministically, independent of recency.
    text::PromptLookup lookup;
    const std::vector<TokenId> context{1, 2, 3, 4, 5, 6, 7, 8, 100, 1, 2, 3, 4, 5, 6, 7, 8,
                                       5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8};
    std::array<TokenId, 7> out{};
    require(lookup.propose(context, out) == 7, "window-priority proposal width");
    const std::array<TokenId, 7> expected{5, 6, 7, 8, 1, 2, 3};
    require(same_tokens(std::span<const TokenId>(out), std::span<const TokenId>(expected)),
            "longest window wins");
    require(lookup.last_window() == 0, "8-token window selected");
    std::cout << "  prompt_lookup window priority ok\n";
}

void test_default_off_environment() {
    EnvGuard spec("QWR_SPEC_SAMPLED");
    EnvGuard mode("QWR_LOOKUP_MODE");
    EnvGuard width("QWR_LOOKUP_WIDTH");
    EnvGuard fallback("QWR_LOOKUP_FALLBACK_CONF");

    set_env("QWR_SPEC_SAMPLED", nullptr);
    set_env("QWR_LOOKUP_MODE", "fallback");
    set_env("QWR_LOOKUP_WIDTH", "3");
    set_env("QWR_LOOKUP_FALLBACK_CONF", "0.25");
    const auto off = engine::resolve_lookup_draft_config();
    require(off.mode == LookupDraftMode::Off && !off.enabled(), "default off without gate");

    set_env("QWR_SPEC_SAMPLED", "1");
    const auto parsed = engine::resolve_lookup_draft_config();
    require(parsed.mode == LookupDraftMode::Fallback && parsed.max_width == 3,
            "gate on parses mode and width");
    require_close(parsed.fallback_confidence, 0.25F, 1.0e-6F, "fallback confidence parsed");

    set_env("QWR_LOOKUP_MODE", "seed");
    set_env("QWR_LOOKUP_WIDTH", "99");
    set_env("QWR_LOOKUP_FALLBACK_CONF", "2");
    const auto clamped = engine::resolve_lookup_draft_config();
    require(clamped.mode == LookupDraftMode::Seed && clamped.max_width == 7,
            "width clamps to 7");
    require_close(clamped.fallback_confidence, 1.0F, 1.0e-6F, "fallback confidence clamps");

    set_env("QWR_LOOKUP_MODE", "off");
    require(engine::resolve_lookup_draft_config().mode == LookupDraftMode::Off,
            "mode off overrides the gate");

    set_env("QWR_LOOKUP_MODE", "bogus");
    set_env("QWR_LOOKUP_WIDTH", "abc");
    set_env("QWR_LOOKUP_FALLBACK_CONF", "nan");
    const auto defaults = engine::resolve_lookup_draft_config();
    require(defaults.mode == LookupDraftMode::Seed && defaults.max_width == 7,
            "invalid mode/width use seeded defaults");
    require_close(defaults.fallback_confidence, 0.5F, 1.0e-6F, "invalid fallback default");

    set_env("QWR_SPEC_SAMPLED", "0");
    require(!engine::sampled_spec_requested(), "QWR_SPEC_SAMPLED=0 is off");
    require(engine::resolve_lookup_draft_config().mode == LookupDraftMode::Off,
            "flag 0 keeps the drafter off");
    set_env("QWR_SPEC_SAMPLED", "yes");
    require(engine::sampled_spec_requested(), "truthy QWR_SPEC_SAMPLED");

    require(engine::parse_lookup_draft_mode("SEED").value() == LookupDraftMode::Seed,
            "mode parse is case-insensitive");
    require(engine::parse_lookup_draft_mode("none").value() == LookupDraftMode::Off,
            "mode parse none");
    require(!engine::parse_lookup_draft_mode("bogus").has_value(), "mode parse rejects garbage");
    require(std::string_view(engine::to_string(LookupDraftMode::Fallback)) == "fallback",
            "mode name");
    require(std::string_view(engine::to_string(DraftSource::Lookup)) == "lookup",
            "source name");
    std::cout << "  lookup draft environment/default-off ok\n";
}

void test_point_mass_and_q_validation() {
    const DraftSlot point = DraftSlot::point_mass(42, 0.9F);
    require(point.n == 1 && point.ids[0] == 42, "point mass id");
    require(point.probs[0] == 1.0F && point.probability(42) == 1.0F, "point mass probability");
    require(point.probability(7) == 0.0F, "point mass excludes other ids");

    const std::array<TokenId, 3> ids{5, 6, 7};
    const std::array<float, 3> probs{0.5F, 0.3F, 0.2F};
    DraftSlot distribution;
    engine::set_distribution(distribution, 6, ids, probs, 0.0F);
    const std::array<DraftSlot, 1> dflash{distribution};
    const auto kept =
        engine::merge_draft_proposals(std::span<const TokenId>(), 0.0F, dflash,
                                      make_config(LookupDraftMode::Seed));
    require(kept.count == 1 && kept.sources[0] == DraftSource::DFlash, "DFlash q retained");
    require(kept.slots[0].n == 3, "DFlash support retained");
    require_close(kept.slots[0].probability(6), 0.3F, 1.0e-6F, "DFlash q(selected)");
    require_exact_q(kept);

    // Token outside the support: replace with a point mass so the output q is still exact.
    DraftSlot malformed;
    engine::set_distribution(malformed, 9, ids, probs, 0.0F);
    const std::array<DraftSlot, 1> malformed_chain{malformed};
    const auto fixed = engine::merge_draft_proposals(std::span<const TokenId>(), 0.0F,
                                                     malformed_chain,
                                                     make_config(LookupDraftMode::Seed));
    require(fixed.count == 1 && fixed.slots[0].n == 1 && fixed.slots[0].ids[0] == 9,
            "invalid q degrades to an exact point mass");
    require_exact_q(fixed);

    // Non-normalised q is a contract violation and must not leak a fractional q.
    const std::array<float, 3> short_probs{0.5F, 0.3F, 0.1F};
    DraftSlot unnormalised;
    engine::set_distribution(unnormalised, 6, ids, short_probs, 0.0F);
    const std::array<DraftSlot, 1> unnormalised_chain{unnormalised};
    const auto normalised = engine::merge_draft_proposals(
        std::span<const TokenId>(), 0.0F, unnormalised_chain, make_config(LookupDraftMode::Seed));
    require(normalised.slots[0].n == 1, "unnormalised q degrades to point mass");
    require_exact_q(normalised);
    std::cout << "  point-mass q exactness ok\n";
}

void test_width_cap() {
    const std::array<TokenId, 7> lookup{100, 101, 102, 103, 104, 105, 106};
    const auto lookup_span = std::span<const TokenId>(lookup);

    const auto capped =
        engine::merge_draft_proposals(lookup_span, 0.9F, std::span<const DraftSlot>(),
                                      make_config(LookupDraftMode::Seed, 3));
    require(capped.count == 3 && capped.width_cap == 3, "width cap honoured");
    require(capped.width_capped, "over-offer flagged as capped");
    const std::array<TokenId, 3> first_three{100, 101, 102};
    require_tokens(capped, std::span<const TokenId>(first_three), "capped prefix order");
    require_exact_q(capped);

    const auto full = engine::merge_draft_proposals(
        lookup_span, 0.9F, std::span<const DraftSlot>(), make_config(LookupDraftMode::Seed, 99));
    require(full.count == 7 && full.width_cap == 7, "width clamps to 7");
    require(!full.width_capped, "7 offered under a 7 cap is not capped");

    const auto zero = engine::merge_draft_proposals(
        lookup_span, 0.9F, std::span<const DraftSlot>(), make_config(LookupDraftMode::Seed, 0));
    require(zero.empty() && zero.width_cap == 0, "zero cap returns nothing");

    const auto dflash = make_chain({4, 5, 6, 7, 8, 9, 10}, 0.4F);
    const auto hybrid =
        engine::merge_draft_proposals(lookup_span, 0.9F, dflash,
                                      make_config(LookupDraftMode::Seed, 4));
    require(hybrid.count <= 4, "merged width stays under the cap");
    require_exact_q(hybrid);
    std::cout << "  width cap ok\n";
}

void test_overlapping_drafts() {
    const auto config = make_config(LookupDraftMode::Seed);

    // Lookup is a prefix of DFlash: DFlash extends it, result keeps the model q.
    const std::array<TokenId, 2> lookup_prefix{4, 5};
    const auto dflash_long = make_chain({4, 5, 6, 7}, 0.7F);
    const auto extended = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup_prefix), 0.8F, dflash_long, config);
    const std::array<TokenId, 4> expected_dflash{4, 5, 6, 7};
    require_tokens(extended, std::span<const TokenId>(expected_dflash), "DFlash extends lookup");
    require(extended.shared_prefix == 2 && extended.lookup_chosen == 0 &&
                extended.dflash_chosen == 4,
            "lookup prefix is attributed to DFlash");
    require_exact_q(extended);

    // DFlash is a prefix of lookup: lookup extends it with point masses.
    const std::array<TokenId, 4> lookup_extend{4, 5, 8, 9};
    const auto dflash_prefix = make_chain({4, 5}, 0.7F);
    const auto extended2 = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup_extend), 0.9F, dflash_prefix, config);
    const std::array<TokenId, 4> expected_mixed{4, 5, 8, 9};
    require_tokens(extended2, std::span<const TokenId>(expected_mixed), "lookup extends DFlash");
    require(extended2.shared_prefix == 2 && extended2.dflash_chosen == 2 &&
                extended2.lookup_chosen == 2,
            "shared prefix keeps DFlash q, extension is lookup");
    require(extended2.sources[0] == DraftSource::DFlash &&
                extended2.sources[2] == DraftSource::Lookup,
            "mixed source attribution");
    require_exact_q(extended2);

    // Divergence after a shared prefix: higher estimated acceptance wins.
    const auto weak_dflash = make_chain({4, 5, 6, 7}, 0.2F);
    const auto lookup_wins = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup_extend), 0.9F, weak_dflash, config);
    const std::array<TokenId, 4> expected_lookup{4, 5, 8, 9};
    require_tokens(lookup_wins, std::span<const TokenId>(expected_lookup),
                   "lookup continuation wins at low DFlash confidence");
    require(lookup_wins.lookup_chosen == 2 && lookup_wins.dflash_chosen == 2,
            "divergence source split");

    const auto dflash_wins = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup_extend), 0.1F, weak_dflash, config);
    const std::array<TokenId, 4> expected_weak{4, 5, 6, 7};
    require_tokens(dflash_wins, std::span<const TokenId>(expected_weak),
                   "DFlash continuation wins at higher confidence");

    // Exact score tie keeps the model continuation (deterministic tie-break).
    const auto tied_dflash = make_chain({4, 5, 6, 7}, 0.5F);
    const auto tie = engine::merge_draft_proposals(std::span<const TokenId>(lookup_extend), 0.5F,
                                                   tied_dflash, config);
    require_tokens(tie, std::span<const TokenId>(expected_weak), "tie keeps DFlash");
    require(tie.sources[2] == DraftSource::DFlash && tie.sources[3] == DraftSource::DFlash,
            "tie source is DFlash");
    std::cout << "  overlapping draft merge ok\n";
}

void test_fallback_mode() {
    const std::array<TokenId, 2> lookup{8, 9};
    const auto low_dflash  = make_chain({4, 5}, 0.2F);
    const auto high_dflash = make_chain({4, 5}, 0.9F);
    const auto fallback    = make_config(LookupDraftMode::Fallback, engine::kLookupDraftWidth, 0.5F);

    const auto low = engine::merge_draft_proposals(std::span<const TokenId>(lookup), 0.9F,
                                                   low_dflash, fallback);
    require(low.count == 2 && low.fallback_used, "low DFlash triggers fallback");
    require(low.lookup_chosen == 2 && low.dflash_chosen == 0, "fallback uses lookup");
    const std::array<TokenId, 2> expected_lookup{8, 9};
    require_tokens(low, std::span<const TokenId>(expected_lookup), "fallback tokens");
    require_exact_q(low);

    const auto high = engine::merge_draft_proposals(std::span<const TokenId>(lookup), 0.99F,
                                                    high_dflash, fallback);
    require(high.count == 2 && !high.fallback_used, "high DFlash disables fallback");
    require(high.dflash_chosen == 2 && high.lookup_chosen == 0, "fallback keeps DFlash");
    const std::array<TokenId, 2> expected_dflash{4, 5};
    require_tokens(high, std::span<const TokenId>(expected_dflash), "high-confidence DFlash");

    const auto weak_lookup = engine::merge_draft_proposals(std::span<const TokenId>(lookup), 0.1F,
                                                           low_dflash, fallback);
    require(weak_lookup.lookup_chosen == 0 && !weak_lookup.fallback_used,
            "fallback does not force a worse lookup chain");

    const auto no_dflash = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup), 0.9F, std::span<const DraftSlot>(), fallback);
    require(no_dflash.count == 2 && !no_dflash.fallback_used,
            "no DFlash means lookup is the primary, not a fallback");
    std::cout << "  fallback mode ok\n";
}

void test_deterministic_ordering() {
    const std::array<TokenId, 5> lookup{4, 5, 8, 9, 10};
    const auto dflash = make_chain({4, 5, 6, 7, 11, 12}, 0.4F);
    const auto config = make_config(LookupDraftMode::Seed, 4);
    const auto first =
        engine::merge_draft_proposals(std::span<const TokenId>(lookup), 0.6F, dflash, config);
    const auto second =
        engine::merge_draft_proposals(std::span<const TokenId>(lookup), 0.6F, dflash, config);
    require(first.count == second.count, "deterministic count");
    require(first.width_cap == second.width_cap && first.shared_prefix == second.shared_prefix,
            "deterministic metadata");
    require(first.tokens == second.tokens && first.sources == second.sources,
            "deterministic tokens/sources");
    for (int i = 0; i < first.count; ++i) {
        const DraftSlot& a = first.slots[std::size_t(i)];
        const DraftSlot& b = second.slots[std::size_t(i)];
        require(a.token == b.token && a.n == b.n && a.ids == b.ids && a.probs == b.probs,
                "deterministic slot q");
    }
    require_exact_q(first);
    std::cout << "  deterministic ordering ok\n";
}

void test_telemetry() {
    LookupDraftTelemetry telemetry;
    const std::array<TokenId, 3> lookup{8, 9, 10};
    const auto dflash = make_chain({4, 5}, 0.3F);
    const auto seeded = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup), 0.9F, dflash, make_config(LookupDraftMode::Seed),
        &telemetry);
    const auto fallback = engine::merge_draft_proposals(
        std::span<const TokenId>(lookup), 0.9F, dflash, make_config(LookupDraftMode::Fallback),
        &telemetry);
    require(seeded.count == 3 && fallback.count == 3, "telemetry rounds produced drafts");
    require(telemetry.calls == 2, "telemetry calls");
    require(telemetry.proposed == 10, "telemetry proposed");
    require(telemetry.chosen == 6, "telemetry chosen");
    require(telemetry.lookup_proposed == 6 && telemetry.dflash_proposed == 4,
            "telemetry per-source proposed");
    require(telemetry.lookup_chosen == 6 && telemetry.dflash_chosen == 0,
            "telemetry per-source chosen");
    require(telemetry.fallback_rounds == 1, "telemetry fallback rounds");
    telemetry.reset();
    require(telemetry.calls == 0 && telemetry.chosen == 0, "telemetry reset");
    std::cout << "  telemetry ok\n";
}

void test_stateful_drafter() {
    engine::LookupDrafter drafter;
    const std::vector<TokenId> context{1, 2, 3, 4, 7, 1, 2, 3, 4};

    // Default off: no lookup index work and no output.
    const auto off = drafter.propose(context, std::span<const DraftSlot>(),
                                     make_config(LookupDraftMode::Off));
    require(off.empty(), "off mode is inert");
    require(drafter.telemetry().calls == 1 && drafter.telemetry().lookup_proposed == 0,
            "off mode records no lookup proposal");

    const auto seeded = drafter.propose(context, std::span<const DraftSlot>(),
                                        make_config(LookupDraftMode::Seed, 5));
    const std::array<TokenId, 5> expected{7, 1, 2, 3, 4};
    require_tokens(seeded, std::span<const TokenId>(expected), "stateful repeated suffix");
    require(seeded.lookup_chosen == 5 && seeded.dflash_chosen == 0, "lookup-only sources");
    require(seeded.lookup_confidence > 0.0F && seeded.lookup_confidence <= 0.97F,
            "lookup confidence reported");
    require_exact_q(seeded);
    for (int i = 0; i < seeded.count; ++i) {
        require(seeded.slots[std::size_t(i)].n == 1 &&
                    seeded.slots[std::size_t(i)].probs[0] == 1.0F,
                "lookup slots are exact point masses");
    }
    require(drafter.telemetry().calls == 2 && drafter.telemetry().lookup_chosen == 5,
            "stateful telemetry accumulates");

    // No repeated suffix in a fresh index: empty proposal, not a stale continuation.
    engine::LookupDrafter no_match;
    const std::vector<TokenId> unique{10, 20, 30, 40, 50, 60, 70, 80};
    const auto none = no_match.propose(unique, std::span<const DraftSlot>(),
                                       make_config(LookupDraftMode::Seed));
    require(none.empty() && no_match.telemetry().lookup_proposed == 0,
            "no-match stateful proposal");

    // observe() is a no-op for a no-match round and must not disturb the proposal state.
    no_match.observe(unique);
    std::cout << "  stateful drafter ok\n";
}

} // namespace

int main() {
    std::cout << "[test_lookup_draft]\n";
    try {
        static_assert(engine::kLookupDraftWidth == 7);
        static_assert(engine::kLookupDraftSupport >= 20);
        test_prompt_lookup_accessors();
        test_prompt_lookup_window_priority();
        test_default_off_environment();
        test_point_mass_and_q_validation();
        test_width_cap();
        test_overlapping_drafts();
        test_fallback_mode();
        test_deterministic_ordering();
        test_telemetry();
        test_stateful_drafter();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
