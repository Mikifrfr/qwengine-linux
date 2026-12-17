#pragma once

// Host-side prompt-lookup drafter for sampled speculative decode.
//
// Prompt lookup proposes a deterministic continuation of the committed sequence: the tokens that
// followed the most recent earlier occurrence of its suffix. Its proposal distribution q is
// therefore an exact point mass, q(d) = 1 on the proposed token in every column. That makes it
// usable by an exact sampled verifier at temperature > 0 at zero GPU drafting cost, unlike a model
// drafter whose q has to be exported.
//
// The drafter can be combined with DFlash proposal columns. A speculative chain is only exact
// when every column's q is conditioned on the prefix that precedes it, so only chains that share
// a prefix may be merged: the longest common prefix is kept and the continuation with the higher
// estimated acceptance is appended. Disjoint chains are alternatives, not a concatenation.
//
// The whole module is inert unless LookupDraftMode is Off (the default). Nothing here changes the
// existing greedy prompt-lookup backend: PromptLookup::propose()/observe() keep their semantics.
#include "qwr/types.h"
#include "text/prompt_lookup.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace qwr::engine {

inline constexpr int kLookupDraftWidth   = 7;
inline constexpr int kLookupDraftSupport = 32;

enum class LookupDraftMode : std::uint8_t { Off, Seed, Fallback };
enum class DraftSource : std::uint8_t { None, Lookup, DFlash };

[[nodiscard]] const char* to_string(LookupDraftMode mode) noexcept;
[[nodiscard]] const char* to_string(DraftSource source) noexcept;
// "off"/"none"/"0" -> Off, "seed" -> Seed, "fallback" -> Fallback. Nothing else.
[[nodiscard]] std::optional<LookupDraftMode> parse_lookup_draft_mode(
    std::string_view text) noexcept;

// One draft column: the selected token and the exact distribution it was drawn from.
// n == 0 is an absent column and ends the chain (a fixed-width array's default-constructed tail is
// ignored); n == 1 is a point mass on `token` (ids[0]/probs[0] are ignored on input and normalised
// on output); n > 1 is a categorical q with unique ids and probs summing to 1. confidence is an
// optional estimate of P(accepted | prefix accepted) in [0, 1]; <= 0 means "derive from q(token)".
struct DraftSlot {
    TokenId token       = 0;
    std::int32_t n      = 0;
    std::array<TokenId, kLookupDraftSupport> ids{};
    std::array<float, kLookupDraftSupport> probs{};
    float confidence    = 0.0F;

    [[nodiscard]] static DraftSlot point_mass(TokenId token, float confidence = 1.0F) noexcept;
    // q(token): 1 for a point mass, the matching probs entry for a categorical q, 0 if absent.
    [[nodiscard]] float probability(TokenId token) const noexcept;
};

void set_point_mass(DraftSlot& slot, TokenId token, float confidence = 1.0F) noexcept;
// Copies at most min(ids.size(), probs.size(), kLookupDraftSupport) candidates. The slot is
// validated and normalised by merge_draft_proposals(): an invalid or unnormalised q becomes an
// exact point mass on `token` rather than silently changing the drafter's distribution.
void set_distribution(DraftSlot& slot, TokenId token, std::span<const TokenId> ids,
                      std::span<const float> probs, float confidence = 0.0F) noexcept;

struct LookupDraftConfig {
    LookupDraftMode mode       = LookupDraftMode::Off;
    int max_width              = kLookupDraftWidth;
    float fallback_confidence  = 0.5F; // fallback mode: lookup is eligible below this q(d0)
    [[nodiscard]] bool enabled() const noexcept {
        return mode != LookupDraftMode::Off && max_width > 0;
    }
};

// True when QWR_SPEC_SAMPLED is truthy (same convention as the sampled-verify policy).
[[nodiscard]] bool sampled_spec_requested() noexcept;
// Default off. When QWR_SPEC_SAMPLED is set, defaults to seed mode, width 7, fallback 0.5.
[[nodiscard]] LookupDraftConfig resolve_lookup_draft_config() noexcept;

struct LookupDraftResult {
    int count = 0;
    std::array<TokenId, kLookupDraftWidth> tokens{};
    std::array<DraftSlot, kLookupDraftWidth> slots{};
    std::array<DraftSource, kLookupDraftWidth> sources{};

    int width_cap           = 0;
    int shared_prefix       = 0;
    int lookup_proposed     = 0;
    int dflash_proposed     = 0;
    int lookup_chosen       = 0;
    int dflash_chosen       = 0;
    float lookup_confidence = 0.0F;
    float dflash_confidence = 0.0F;
    bool fallback_used      = false;
    bool width_capped       = false;

    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] int proposed() const noexcept { return lookup_proposed + dflash_proposed; }
    [[nodiscard]] std::span<const TokenId> token_span() const noexcept {
        return {tokens.data(), std::size_t(count)};
    }
    [[nodiscard]] std::span<const DraftSlot> slot_span() const noexcept {
        return {slots.data(), std::size_t(count)};
    }
};

struct LookupDraftTelemetry {
    std::uint64_t calls               = 0;
    std::uint64_t proposed            = 0; // lookup + DFlash columns offered (before the cap)
    std::uint64_t chosen              = 0; // columns in the merged result
    std::uint64_t lookup_proposed     = 0;
    std::uint64_t lookup_chosen       = 0;
    std::uint64_t dflash_proposed     = 0;
    std::uint64_t dflash_chosen       = 0;
    std::uint64_t shared_prefix_tokens = 0;
    std::uint64_t fallback_rounds     = 0; // fallback mode triggered by a low-confidence DFlash
    std::uint64_t capped_rounds       = 0;

    void record(const LookupDraftResult& result) noexcept;
    void reset() noexcept { *this = {}; }
};

// Pure merge, deterministic and allocation-free. lookup_tokens is a point-mass chain (each slot
// q = 1); lookup_confidence is the per-token commit estimate for every slot (<= 0 means unknown,
// scored as 0.5). dflash slots are copied with their q and are validated; the chain ends at the
// first absent (n == 0) slot, so a fixed-width proposal array may pass its full span. The result
// never exceeds config.max_width (clamped to [0, 7]) and never exceeds the longer input chain.
[[nodiscard]] LookupDraftResult merge_draft_proposals(
    std::span<const TokenId> lookup_tokens, float lookup_confidence,
    std::span<const DraftSlot> dflash, const LookupDraftConfig& config,
    LookupDraftTelemetry* telemetry = nullptr);

// Stateful convenience wrapper: owns one PromptLookup and its incremental suffix index.
// Not thread-safe; use one per request/stream.
class LookupDrafter {
public:
    LookupDrafter() = default;
    LookupDrafter(const LookupDrafter&)            = delete;
    LookupDrafter& operator=(const LookupDrafter&) = delete;

    // Calls PromptLookup::propose() only when config.enabled(), so the default path does no work
    // and leaves the lookup index untouched. dflash may be empty.
    [[nodiscard]] LookupDraftResult propose(std::span<const TokenId> committed,
                                            std::span<const DraftSlot> dflash,
                                            const LookupDraftConfig& config);
    // Scores the last lookup proposal against the target's committed tokens. Call after the round
    // verifies; a no-op when the last propose() found no match.
    void observe(std::span<const TokenId> committed);

    [[nodiscard]] const LookupDraftTelemetry& telemetry() const noexcept { return telemetry_; }
    void reset_telemetry() noexcept { telemetry_.reset(); }
    [[nodiscard]] text::PromptLookup& lookup() noexcept { return lookup_; }
    [[nodiscard]] const text::PromptLookup& lookup() const noexcept { return lookup_; }

private:
    text::PromptLookup lookup_;
    LookupDraftTelemetry telemetry_;
};

} // namespace qwr::engine
