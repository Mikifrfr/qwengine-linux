#include "engine/lookup_draft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace qwr::engine {
namespace {

constexpr float kNeutralConfidence = 0.5F;
// A valid float32 top-k q sums to 1 within a few ulps. Anything further off is a contract
// violation; it becomes a point mass rather than a silently re-normalised distribution.
constexpr float kMaxQSumError = 1.0e-4F;

[[nodiscard]] bool env_flag(const char* name) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return false; }
    const std::string_view text(value);
    return text != "0" && text != "false" && text != "off" && text != "no";
}

[[nodiscard]] bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') { ca = static_cast<char>(ca - 'A' + 'a'); }
        if (cb >= 'A' && cb <= 'Z') { cb = static_cast<char>(cb - 'A' + 'a'); }
        if (ca != cb) { return false; }
    }
    return true;
}

[[nodiscard]] int env_int(const char* name, int fallback) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end   = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value) { return fallback; }
    return static_cast<int>(std::clamp<long>(parsed, -1000000, 1000000));
}

[[nodiscard]] float env_float(const char* name, float fallback) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end        = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || !std::isfinite(parsed)) { return fallback; }
    return parsed;
}

[[nodiscard]] float clamp_confidence(float value) noexcept {
    if (!std::isfinite(value)) { return 0.0F; }
    return std::clamp(value, 0.0F, 1.0F);
}

[[nodiscard]] int span_size(std::size_t size) noexcept {
    return static_cast<int>(
        std::min<std::size_t>(size, std::size_t(std::numeric_limits<int>::max())));
}

// A default-constructed slot (n == 0) is the absent tail of a fixed-width proposal array. The
// chain ends there: a later column has no conditioned prefix, so it cannot be merged or scored.
[[nodiscard]] int chain_length(std::span<const DraftSlot> slots) noexcept {
    const int limit = span_size(slots.size());
    int count       = 0;
    while (count < limit && slots[std::size_t(count)].n > 0) { ++count; }
    return count;
}

// Exact q: point mass on `token`, or a validated copy of the caller's categorical q. An invalid
// q (bad probability, duplicate id, token outside support, sum far from 1) is replaced by a point
// mass, which is always an exact distribution for a deterministic draft token.
[[nodiscard]] DraftSlot sanitize_slot(const DraftSlot& input) noexcept {
    DraftSlot slot       = input;
    slot.confidence      = std::isfinite(input.confidence) ? input.confidence : 0.0F;
    if (input.n <= 1) {
        set_point_mass(slot, input.token, slot.confidence);
        return slot;
    }
    bool valid      = input.n <= kLookupDraftSupport;
    bool token_seen = false;
    double sum      = 0.0;
    if (valid) {
        for (int i = 0; i < input.n; ++i) {
            const float probability = input.probs[i];
            if (!std::isfinite(probability) || probability < 0.0F) {
                valid = false;
                break;
            }
            for (int j = 0; j < i; ++j) {
                if (input.ids[j] == input.ids[i]) {
                    valid = false;
                    break;
                }
            }
            if (!valid) { break; }
            sum += static_cast<double>(probability);
            if (input.ids[i] == input.token && probability > 0.0F) { token_seen = true; }
        }
    }
    if (!valid || !token_seen || !std::isfinite(sum) || sum <= 0.0 ||
        std::abs(sum - 1.0) > static_cast<double>(kMaxQSumError)) {
        set_point_mass(slot, input.token, slot.confidence);
        return slot;
    }
    for (int i = input.n; i < kLookupDraftSupport; ++i) {
        slot.ids[std::size_t(i)]   = 0;
        slot.probs[std::size_t(i)] = 0.0F;
    }
    return slot;
}

[[nodiscard]] float slot_confidence(const DraftSlot& slot) noexcept {
    if (std::isfinite(slot.confidence) && slot.confidence > 0.0F) {
        return std::clamp(slot.confidence, 0.0F, 1.0F);
    }
    return clamp_confidence(slot.probability(slot.token));
}

// Expected accepted drafts from `start`, using each slot's confidence as P(accept | prefix).
[[nodiscard]] double chain_score(std::span<const DraftSlot> slots, int start) noexcept {
    double reach = 1.0;
    double score = 0.0;
    for (int i = start; i < static_cast<int>(slots.size()); ++i) {
        reach *= static_cast<double>(slot_confidence(slots[std::size_t(i)]));
        score += reach;
    }
    return score;
}

[[nodiscard]] double lookup_chain_score(int length, int start, float confidence) noexcept {
    double reach = 1.0;
    double score = 0.0;
    for (int i = start; i < length; ++i) {
        reach *= static_cast<double>(confidence);
        score += reach;
    }
    return score;
}

void append_slot(LookupDraftResult& result, const DraftSlot& slot, DraftSource source) noexcept {
    const auto index                  = std::size_t(result.count);
    result.tokens[index]              = slot.token;
    result.slots[index]               = slot;
    result.sources[index]             = source;
    result.count                      = result.count + 1;
}

void copy_dflash(LookupDraftResult& result, std::span<const DraftSlot> slots, int from,
                 int to) noexcept {
    for (int i = from; i < to; ++i) {
        append_slot(result, slots[std::size_t(i)], DraftSource::DFlash);
    }
}

void copy_lookup(LookupDraftResult& result, std::span<const TokenId> tokens, int from, int to,
                 float confidence) noexcept {
    for (int i = from; i < to; ++i) {
        append_slot(result, DraftSlot::point_mass(tokens[std::size_t(i)], confidence),
                    DraftSource::Lookup);
    }
}

void finalize_sources(LookupDraftResult& result) noexcept {
    result.lookup_chosen = 0;
    result.dflash_chosen = 0;
    for (int i = 0; i < result.count; ++i) {
        switch (result.sources[std::size_t(i)]) {
        case DraftSource::Lookup:
            ++result.lookup_chosen;
            break;
        case DraftSource::DFlash:
            ++result.dflash_chosen;
            break;
        case DraftSource::None:
            break;
        }
    }
}

} // namespace

const char* to_string(LookupDraftMode mode) noexcept {
    switch (mode) {
    case LookupDraftMode::Off: return "off";
    case LookupDraftMode::Seed: return "seed";
    case LookupDraftMode::Fallback: return "fallback";
    }
    return "off";
}

const char* to_string(DraftSource source) noexcept {
    switch (source) {
    case DraftSource::None: return "none";
    case DraftSource::Lookup: return "lookup";
    case DraftSource::DFlash: return "dflash";
    }
    return "none";
}

std::optional<LookupDraftMode> parse_lookup_draft_mode(std::string_view text) noexcept {
    if (iequals_ascii(text, "off") || iequals_ascii(text, "none") || text == "0") {
        return LookupDraftMode::Off;
    }
    if (iequals_ascii(text, "seed")) { return LookupDraftMode::Seed; }
    if (iequals_ascii(text, "fallback")) { return LookupDraftMode::Fallback; }
    return std::nullopt;
}

DraftSlot DraftSlot::point_mass(TokenId token, float confidence) noexcept {
    DraftSlot slot;
    set_point_mass(slot, token, confidence);
    return slot;
}

float DraftSlot::probability(TokenId token) const noexcept {
    if (n <= 1) { return token == this->token ? 1.0F : 0.0F; }
    const int limit = std::min<int>(n, kLookupDraftSupport);
    for (int i = 0; i < limit; ++i) {
        if (ids[std::size_t(i)] == token) { return probs[std::size_t(i)]; }
    }
    return 0.0F;
}

void set_point_mass(DraftSlot& slot, TokenId token, float confidence) noexcept {
    slot       = DraftSlot{};
    slot.token = token;
    slot.n     = 1;
    slot.ids[0]   = token;
    slot.probs[0] = 1.0F;
    slot.confidence = confidence;
}

void set_distribution(DraftSlot& slot, TokenId token, std::span<const TokenId> ids,
                      std::span<const float> probs, float confidence) noexcept {
    slot            = DraftSlot{};
    slot.token      = token;
    slot.confidence = confidence;
    const auto count =
        std::min({ids.size(), probs.size(), std::size_t(kLookupDraftSupport)});
    slot.n = static_cast<std::int32_t>(count);
    for (std::size_t i = 0; i < count; ++i) {
        slot.ids[i]   = ids[i];
        slot.probs[i] = probs[i];
    }
}

bool sampled_spec_requested() noexcept {
    return env_flag("QWR_SPEC_SAMPLED");
}

LookupDraftConfig resolve_lookup_draft_config() noexcept {
    LookupDraftConfig config;
    if (!sampled_spec_requested()) { return config; }

    config.mode = LookupDraftMode::Seed;
    if (const char* mode = std::getenv("QWR_LOOKUP_MODE"); mode != nullptr && *mode != '\0') {
        if (const auto parsed = parse_lookup_draft_mode(mode); parsed.has_value()) {
            config.mode = *parsed;
        }
    }
    config.max_width = std::clamp(env_int("QWR_LOOKUP_WIDTH", kLookupDraftWidth), 0,
                                  kLookupDraftWidth);
    config.fallback_confidence =
        std::clamp(env_float("QWR_LOOKUP_FALLBACK_CONF", 0.5F), 0.0F, 1.0F);
    return config;
}

void LookupDraftTelemetry::record(const LookupDraftResult& result) noexcept {
    ++calls;
    proposed += static_cast<std::uint64_t>(result.proposed());
    chosen += static_cast<std::uint64_t>(result.count);
    lookup_proposed += static_cast<std::uint64_t>(result.lookup_proposed);
    dflash_proposed += static_cast<std::uint64_t>(result.dflash_proposed);
    lookup_chosen += static_cast<std::uint64_t>(result.lookup_chosen);
    dflash_chosen += static_cast<std::uint64_t>(result.dflash_chosen);
    shared_prefix_tokens += static_cast<std::uint64_t>(result.shared_prefix);
    if (result.fallback_used) { ++fallback_rounds; }
    if (result.width_capped) { ++capped_rounds; }
}

LookupDraftResult merge_draft_proposals(std::span<const TokenId> lookup_tokens,
                                        float lookup_confidence,
                                        std::span<const DraftSlot> dflash,
                                        const LookupDraftConfig& config,
                                        LookupDraftTelemetry* telemetry) {
    const int dflash_length = chain_length(dflash);
    LookupDraftResult result;
    result.width_cap       = std::clamp(config.max_width, 0, kLookupDraftWidth);
    result.lookup_proposed = span_size(lookup_tokens.size());
    result.dflash_proposed = dflash_length;
    result.lookup_confidence =
        lookup_confidence > 0.0F ? clamp_confidence(lookup_confidence) : kNeutralConfidence;

    const auto done = [&]() -> LookupDraftResult {
        finalize_sources(result);
        if (telemetry != nullptr) { telemetry->record(result); }
        return result;
    };

    const int cap = result.width_cap;
    if (config.mode == LookupDraftMode::Off || cap == 0) { return done(); }

    result.width_capped = lookup_tokens.size() > std::size_t(cap) ||
                          dflash_length > cap;
    const int lookup_count = std::min(span_size(lookup_tokens.size()), cap);
    const int dflash_count = std::min(dflash_length, cap);

    std::array<DraftSlot, kLookupDraftWidth> dflash_slots{};
    for (int i = 0; i < dflash_count; ++i) {
        dflash_slots[std::size_t(i)] = sanitize_slot(dflash[std::size_t(i)]);
    }
    if (dflash_count > 0) {
        result.dflash_confidence = slot_confidence(dflash_slots[0]);
    }

    if (lookup_count == 0 && dflash_count == 0) { return done(); }
    if (lookup_count == 0) {
        copy_dflash(result, dflash_slots, 0, dflash_count);
        return done();
    }
    if (dflash_count == 0) {
        copy_lookup(result, lookup_tokens, 0, lookup_count, result.lookup_confidence);
        return done();
    }

    const bool fallback_mode = config.mode == LookupDraftMode::Fallback;
    const bool low_dflash    = result.dflash_confidence < config.fallback_confidence;
    if (fallback_mode && !low_dflash) {
        // Lookup is a fallback, not a competitor: high-confidence DFlash stands alone.
        copy_dflash(result, dflash_slots, 0, dflash_count);
        return done();
    }

    int shared = 0;
    const int common =
        std::min({lookup_count, dflash_count, static_cast<int>(kLookupDraftWidth)});
    while (shared < common &&
           lookup_tokens[std::size_t(shared)] == dflash_slots[std::size_t(shared)].token) {
        ++shared;
    }
    result.shared_prefix = shared;

    if (shared == lookup_count && shared == dflash_count) {
        // Identical chains: keep the model q (richer than a point mass) and attribute it to DFlash.
        copy_dflash(result, dflash_slots, 0, dflash_count);
    } else if (shared == dflash_count) {
        // DFlash is a prefix of the lookup chain; lookup extends it with point masses.
        copy_dflash(result, dflash_slots, 0, dflash_count);
        copy_lookup(result, lookup_tokens, dflash_count, lookup_count, result.lookup_confidence);
    } else if (shared == lookup_count) {
        // Lookup is a prefix of the DFlash chain; DFlash extends it.
        copy_dflash(result, dflash_slots, 0, dflash_count);
    } else {
        // Divergence: keep the shared prefix and append the continuation with the higher
        // expected accepted count. An exact tie keeps the model continuation.
        copy_dflash(result, dflash_slots, 0, shared);
        const double lookup_score =
            lookup_chain_score(lookup_count, shared, result.lookup_confidence);
        const double dflash_score =
            chain_score(std::span<const DraftSlot>(dflash_slots.data(),
                                                   std::size_t(dflash_count)),
                        shared);
        if (lookup_score > dflash_score) {
            copy_lookup(result, lookup_tokens, shared, lookup_count,
                        result.lookup_confidence);
        } else {
            copy_dflash(result, dflash_slots, shared, dflash_count);
        }
    }

    finalize_sources(result);
    result.fallback_used = fallback_mode && low_dflash && result.lookup_chosen > 0;
    return done();
}

LookupDraftResult LookupDrafter::propose(std::span<const TokenId> committed,
                                         std::span<const DraftSlot> dflash,
                                         const LookupDraftConfig& config) {
    std::array<TokenId, kLookupDraftWidth> proposed{};
    std::span<const TokenId> lookup_tokens;
    float confidence = 0.0F;
    if (config.enabled()) {
        const int cap = std::clamp(config.max_width, 0, kLookupDraftWidth);
        if (cap > 0 && committed.size() >= 2) {
            const auto count = lookup_.propose(
                committed, std::span<TokenId>(proposed.data(), std::size_t(cap)));
            lookup_tokens = std::span<const TokenId>(proposed.data(), std::size_t(count));
            if (count > 0) { confidence = lookup_.proposal_probability(); }
        }
    }
    return merge_draft_proposals(lookup_tokens, confidence, dflash, config, &telemetry_);
}

void LookupDrafter::observe(std::span<const TokenId> committed) {
    lookup_.observe(committed);
}

} // namespace qwr::engine
