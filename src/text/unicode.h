// Modified for qwr from cinference:src/text/unicode.h @ 383e5db. See NOTICE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qwr::text::unicode_internal {

struct CodepointSpan {
    std::int32_t value = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
};

std::string normalize_nfc(std::string_view text);
CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);

bool is_letter(std::int32_t codepoint) noexcept;
bool is_mark(std::int32_t codepoint) noexcept;
bool is_number(std::int32_t codepoint) noexcept;
bool is_whitespace(std::int32_t codepoint) noexcept;

} // namespace qwr::text::unicode_internal

// third_party/llama-jinja (vendored verbatim from cinference) names these helpers through the
// cinference namespace.
namespace ninfer::text {
namespace unicode_internal = ::qwr::text::unicode_internal;
} // namespace ninfer::text
