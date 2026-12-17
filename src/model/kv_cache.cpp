// Q4_0 paged KV cache: translation unit for the ABI probe and the layout documentation.
//
// The whole cache lives in kv_cache.h with inline definitions because src/model/CMakeLists.txt is
// owned by QR6 (Wave-2 file locks): this file exists so the engine can put it on its own target
// (`qwr_auto_library(qwr_model_runtime ... kv_cache.cpp)`) without a header-only dependency, and it
// keeps the numbers the kernels and the planner agree on in one compile-checked place.
//
// Nothing else in the tree needs a symbol from here, so a build that does not list this file still
// links and runs; tests/test_qsa.cpp exercises the header directly.
#include "model/kv_cache.h"

#include <cstddef>

namespace qwr::model {
namespace {

// Q4_0 geometry (Q4 blueprint §2.4): 512 values per token for K and 512 for V of two KV heads,
// 18 bytes per 32 values -> 2 * 2 * 144 = 576 B per token per layer, 360 MiB at 64K for 10 layers.
static_assert(kernels::kQ4_0BlockBytes == 18);
static_assert(kernels::kQ4_0HeadBytes == 144);
static_assert(kernels::qsa_kv_row_bytes(KvFormat::Q4_0) == 144);
static_assert(kernels::qsa_kv_page_bytes(KvFormat::Q4_0) == 18432);
static_assert(kernels::qsa_kv_bytes_per_token(KvFormat::Q4_0) == 576);
static_assert(kernels::qsa_kv_bytes_per_token(KvFormat::K8V4) == 804);
static_assert(kernels::qsa_kv_bytes_per_token(KvFormat::K8V8) == 1032);
static_assert(kernels::qsa_kv_bytes_per_token(KvFormat::BF16) == 2048);
static_assert(kernels::kQsaMaxKeys == 2051);
static_assert(kernels::kQsaKvPageTokens == qwr::kKvPageTokens);

// Indexer block keys + raw-key ring stay hot: 640 B/token/layer (16 blocks of 128 bf16 + 16*128).
static_assert(kernels::indexer_state_bytes(65536) == (16 + 16384) * 128 * 2);
static_assert(kernels::indexer_state_bytes(262144) == (16 + 65536) * 128 * 2);

// Wallet arithmetic of the three supported context lengths, at 10 QSA layers. The numbers are the
// blueprint's §2.4 rows: KV 360 / 720 / 1440 MiB plus indexer 40 / 80 / 160 MiB (rounded).
constexpr std::uint64_t mib(std::uint64_t value) { return value << 20; }

[[nodiscard]] constexpr std::uint64_t to_mib_round(std::uint64_t bytes) {
    return (bytes + mib(1) / 2) / mib(1);
}

[[nodiscard]] constexpr bool kv_arithmetic_ok() {
    constexpr std::uint32_t kLayers = 10;
    constexpr std::uint32_t kCtx[3] = {65536u, 131072u, 262144u};
    constexpr std::uint64_t kKvMib[3]      = {360u, 720u, 1440u};
    constexpr std::uint64_t kIndexerMib[3] = {40u, 80u, 160u};
    for (int i = 0; i < 3; ++i) {
        const std::uint64_t kv = static_cast<std::uint64_t>(kLayers) * kCtx[i] * 576u;
        const std::uint64_t indexer = kv_indexer_bytes(kLayers, kCtx[i]);
        if (kv != mib(kKvMib[i])) return false;
        if (to_mib_round(indexer) != kIndexerMib[i]) return false;
    }
    return true;
}
static_assert(kv_arithmetic_ok(), "Q4_0 KV + indexer bytes must match blueprint section 2.4");

}  // namespace

bool kv_cache_abi_check() noexcept {
    // Re-runs the negotiation arithmetic with no device involved: 12,472 MiB at 256K all-hot has to
    // fit the 14.5 GiB budget, and 256K has to spill to the cold tier once the weights fill VRAM.
    KvPlanRequest request;
    request.free_vram_bytes = 16ull << 30;
    request.weights_bytes   = 11074ull << 20;
    request.dflash_bytes    = 411ull << 20;
    request.gdn_bytes       = 133ull << 20;
    request.workspace_bytes = 128ull << 20;
    request.capacity_tokens = 262144;
    request.hot_tokens      = 65536;
    request.cold_allowed    = true;
    const KvPlan cold = negotiate_kv_plan(request);
    if (cold.format != KvFormat::Q4_0) return false;
    if (cold.hot_tokens != 65536) return false;
    if (cold.cold_tokens != 262144 - 65536) return false;
    if (cold.host_bytes != 1080ull << 20) return false;

    // The same budget at 64K keeps everything hot.
    KvPlanRequest small = request;
    small.capacity_tokens = 65536;
    const KvPlan hot = negotiate_kv_plan(small);
    if (hot.cold_tokens != 0 || hot.hot_tokens != 65536) return false;
    const std::uint64_t expect = 10ull * 65536ull * kernels::qsa_kv_bytes_per_token(KvFormat::Q4_0) +
                                 kv_indexer_bytes(10, 65536);
    if (hot.vram_bytes != expect) return false;
    return true;
}

}  // namespace qwr::model
