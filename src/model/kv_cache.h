#pragma once

// Q4_0 paged KV cache for the 10 QSA layers of Qwen4-35B-A3B: hot VRAM pages plus an optional cold
// pinned-host-RAM tier, with the plan negotiated from hipMemGetInfo so 64K / 131K / 256K contexts
// all fit under the 14.5 GiB VRAM budget (Q4 blueprint §2.4 and §2.5).
//
// Layout, identical in both tiers and for every supported format:
//   plane (K or V) of one layer = [page][kv_head][64 tokens][row_bytes]
//   Q4_0: row_bytes = 8 * 18 = 144 -> 576 B/token/layer of K+V (the ABI number)
//   BF16: row_bytes = 512         -> 2048 B/token/layer (validation only)
// The page table is the identity (position p -> page p / 64, offset p % 64), so the only difference
// between the tiers is the base pointer:
//   page < cold_pages  -> cold_base + page * page_bytes                 (pinned host RAM)
//   else               -> hot_base  + (page - cold_pages) * page_bytes  (VRAM)
// so the hot window is the last `hot_tokens` positions of the context, exactly as §2.5 specifies,
// with no page migration and no kernel restructure: QSA attention already gathers keys by explicit
// index (Q4 blueprint §5.7 QR5, deliverables 1 and 3).
//
// Allocation happens once, in configure(). Nothing here allocates or synchronizes afterwards, so the
// decode/verify step stays 100% HIP-graph capture safe.
//
// The implementation is header-inline on purpose: this header is consumed by src/model (runtime,
// forward) and by tests/test_qsa.cpp, and src/model/CMakeLists.txt is owned by another builder.
#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "kernels/qsa/qsa.h"
#include "qwr/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwr::model {

using kernels::indexer_state_bytes;
using kernels::qsa_kv_bytes_per_token;
using kernels::qsa_kv_page_bytes;
using kernels::qsa_kv_pages;
using kernels::qsa_kv_row_bytes;
using kernels::QsaKvCache;

// ---------------------------------------------------------------------------------------------
// Plan negotiation (pure arithmetic; no allocation, no HIP calls except the optional free query).
// ---------------------------------------------------------------------------------------------
struct KvPlanRequest {
    // Free VRAM at negotiation time. Zero means "read hipMemGetInfo() inside negotiate_kv_plan".
    std::uint64_t free_vram_bytes = 0;
    // Everything else that must stay resident in VRAM (Q4 blueprint §2.4 rows 1-6).
    std::uint64_t weights_bytes        = 0;
    std::uint64_t dflash_bytes         = 0;
    std::uint64_t gdn_bytes            = 0;
    std::uint64_t workspace_bytes      = 0;
    std::uint64_t module_reserve_bytes = 300ull << 20;    // HIP module + graphs + context
    std::uint64_t desktop_reserve_bytes = 1536ull << 20;  // never fight the desktop

    std::uint32_t capacity_tokens = 131072;
    std::uint32_t layers          = 10;  // dims::kQsaLayers
    KvFormat format               = KvFormat::Q4_0;
    // Requested hot window in tokens (0 = as large as the budget allows, capped at the capacity).
    std::uint32_t hot_tokens      = 65536;
    // A cold tier may hold the leading positions when the hot window cannot cover everything.
    bool cold_allowed             = true;
    // Ignore the all-hot shortcut: honor hot_tokens even when the whole context would fit.
    bool force_cold               = false;
};

// Bytes the indexer block keys and the raw-key ring need in VRAM: they are read densely (once per
// block per round) and stay hot at every context length (§2.5).
[[nodiscard]] constexpr std::uint64_t kv_indexer_bytes(std::uint32_t layers,
                                                       std::uint32_t capacity_tokens) noexcept {
    return static_cast<std::uint64_t>(layers) *
           static_cast<std::uint64_t>(indexer_state_bytes(static_cast<std::int32_t>(capacity_tokens)));
}

[[nodiscard]] inline std::uint64_t kv_plan_vram_bytes(const KvPlan& plan,
                                                      std::uint32_t layers) noexcept {
    const std::uint64_t tokens =
        static_cast<std::uint64_t>(plan.hot_tokens) + static_cast<std::uint64_t>(plan.cold_tokens);
    return static_cast<std::uint64_t>(layers) *
               static_cast<std::uint64_t>(plan.hot_tokens) * qsa_kv_bytes_per_token(plan.format) +
           kv_indexer_bytes(layers, static_cast<std::uint32_t>(tokens));
}

[[nodiscard]] inline std::uint64_t kv_plan_host_bytes(const KvPlan& plan,
                                                      std::uint32_t layers) noexcept {
    return static_cast<std::uint64_t>(layers) *
           static_cast<std::uint64_t>(plan.cold_tokens) * qsa_kv_bytes_per_token(plan.format);
}

// Decides {format, hot_tokens, cold_tokens, vram_bytes, host_bytes}. Downgrades K8V4/K8V8 to Q4_0
// when the requested format does not fit (the source project's rule), spills the leading pages to
// the cold tier when `cold_allowed` and the hot window cannot cover the context, and otherwise
// throws qwr::StartupError with the byte numbers.
[[nodiscard]] inline KvPlan negotiate_kv_plan(const KvPlanRequest& request) {
    std::uint64_t free_vram = request.free_vram_bytes;
    if (free_vram == 0) {
        std::size_t free_bytes = 0;
        std::size_t total      = 0;
        if (hipMemGetInfo(&free_bytes, &total) != hipSuccess) {
            throw StartupError("KV plan: hipMemGetInfo failed");
        }
        free_vram = free_bytes;
    }
    const std::uint64_t fixed = request.weights_bytes + request.dflash_bytes + request.gdn_bytes +
                                request.workspace_bytes + request.module_reserve_bytes +
                                request.desktop_reserve_bytes;
    const std::uint64_t available = free_vram > fixed ? free_vram - fixed : 0;
    const std::uint32_t layers    = std::max<std::uint32_t>(request.layers, 1);
    const std::uint64_t pages     = qsa_kv_pages(static_cast<std::int32_t>(request.capacity_tokens));
    const std::uint64_t indexer   = kv_indexer_bytes(layers, request.capacity_tokens);

    const auto attempt = [&](KvFormat format, bool allow_cold) -> std::optional<KvPlan> {
        const std::uint64_t page_layer  = qsa_kv_page_bytes(format);       // one plane, one page
        const std::uint64_t per_page_all = page_layer * 2u * layers;       // K + V, every layer
        const std::uint64_t all_hot      = pages * per_page_all;
        KvPlan plan;
        plan.format = format;
        if (!request.force_cold && indexer + all_hot <= available) {
            plan.hot_tokens  = static_cast<std::int32_t>(pages * qwr::kKvPageTokens);
            plan.cold_tokens = 0;
            plan.vram_bytes  = static_cast<std::size_t>(indexer + all_hot);
            plan.host_bytes  = 0;
            return plan;
        }
        if (!allow_cold) return std::nullopt;
        const std::uint64_t hot_budget = available > indexer ? available - indexer : 0;
        std::uint64_t hot_pages        = per_page_all ? hot_budget / per_page_all : 0;
        if (request.hot_tokens > 0) {
            const std::uint64_t wanted = (request.hot_tokens + qwr::kKvPageTokens - 1) /
                                         qwr::kKvPageTokens;
            hot_pages = std::min(hot_pages, wanted);
        }
        hot_pages = std::min(hot_pages, pages);
        if (hot_pages == 0) return std::nullopt;
        const std::uint64_t cold_pages = pages - hot_pages;
        plan.hot_tokens  = static_cast<std::int32_t>(hot_pages * qwr::kKvPageTokens);
        plan.cold_tokens = static_cast<std::int32_t>(cold_pages * qwr::kKvPageTokens);
        plan.vram_bytes  = static_cast<std::size_t>(indexer + hot_pages * per_page_all);
        plan.host_bytes  = static_cast<std::size_t>(cold_pages * per_page_all);
        return plan;
    };

    // Format policy (Q4 blueprint §2.4): a non-Q4_0 format is only ever used all-hot, so K8V8 at
    // 256K is downgraded to Q4_0 instead of being spread over the cold tier. Q4_0 itself spills.
    std::optional<KvPlan> plan =
        attempt(request.format, request.format == KvFormat::Q4_0 && request.cold_allowed);
    if (!plan && request.format != KvFormat::Q4_0) {
        plan = attempt(KvFormat::Q4_0, request.cold_allowed);
    }
    if (!plan) {
        const std::uint64_t need =
            indexer + pages * qsa_kv_page_bytes(KvFormat::Q4_0) * 2u * layers;
        throw StartupError("KV plan infeasible: Q4_0 needs " + std::to_string(need >> 20) +
                           " MiB of VRAM for " + std::to_string(request.capacity_tokens) +
                           " tokens, only " + std::to_string(available >> 20) + " MiB available");
    }
    return *plan;
}

// ---------------------------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------------------------
struct KvCacheOptions : KvPlanRequest {
    // -1 = auto (all-hot when it fits, otherwise spill the leading pages), 0 = cold tier off,
    // 1 = cold tier on (spill whenever the requested hot window is smaller than the capacity).
    std::int32_t cold_kv = -1;
    // Optional fixed normalized Hadamard rotation of K/V before the Q4_0 quantizer.
    bool hadamard = false;
};

class KvCache {
public:
    KvCache() noexcept = default;
    explicit KvCache(const KvCacheOptions& options) { configure(options); }
    ~KvCache() = default;

    KvCache(const KvCache&)            = delete;
    KvCache& operator=(const KvCache&) = delete;
    KvCache(KvCache&&) noexcept            = default;
    KvCache& operator=(KvCache&&) noexcept = default;

    // Negotiates the plan from hipMemGetInfo (unless options.free_vram_bytes is set), allocates the
    // hot VRAM planes, the optional pinned cold region and the indexer state, and fills plan().
    // Throws qwr::StartupError when the budget is infeasible at Q4_0.
    void configure(const KvCacheOptions& options) {
        release();
        if (options.capacity_tokens == 0) {
            throw std::invalid_argument("KvCache: capacity_tokens must be positive");
        }
        if (options.layers == 0) throw std::invalid_argument("KvCache: layers must be positive");
        if (options.format != KvFormat::Q4_0 && options.format != KvFormat::BF16) {
            throw StartupError(
                "KvCache: the ROCm QSA path supports Q4_0 (default) and BF16 (validation) only");
        }

        KvPlanRequest request = options;
        request.layers        = options.layers;
        request.cold_allowed  = options.cold_kv != 0;
        request.force_cold    = options.cold_kv > 0;
        if (request.force_cold && options.hot_tokens == 0) request.hot_tokens = 65536;

        plan_     = negotiate_kv_plan(request);
        layers_   = options.layers;
        hadamard_ = options.hadamard && plan_.format == KvFormat::Q4_0;
        hot_pages_  = plan_.hot_tokens / qwr::kKvPageTokens;
        cold_pages_ = plan_.cold_tokens / qwr::kKvPageTokens;
        capacity_tokens_ = static_cast<std::int32_t>(qsa_kv_pages(
                               static_cast<std::int32_t>(request.capacity_tokens)) *
                           qwr::kKvPageTokens);

        const std::size_t page_bytes      = qsa_kv_page_bytes(plan_.format);
        const std::size_t hot_plane_bytes = static_cast<std::size_t>(hot_pages_) * page_bytes;
        const std::size_t cold_plane_bytes = static_cast<std::size_t>(cold_pages_) * page_bytes;

        if (hot_plane_bytes > 0) {
            k_hot_ = DeviceBuffer(static_cast<std::size_t>(layers_) * hot_plane_bytes);
            v_hot_ = DeviceBuffer(static_cast<std::size_t>(layers_) * hot_plane_bytes);
        }
        if (cold_plane_bytes > 0) {
            cold_ = std::make_unique<HostRegion>(2u * static_cast<std::size_t>(layers_) *
                                                cold_plane_bytes);
            if (!cold_->register_with_hip() || cold_->device_ptr() == nullptr) {
                release();
                throw StartupError("KvCache: cold KV region could not be pinned with hipHostRegister");
            }
        }
        indexer_ = DeviceBuffer(static_cast<std::size_t>(layers_) *
                                static_cast<std::size_t>(indexer_state_bytes(capacity_tokens_)));

        page_owner_.assign(static_cast<std::size_t>(hot_pages_ + cold_pages_), 0);
        for (std::size_t page = 0; page < page_owner_.size(); ++page) {
            page_owner_[page] = page < static_cast<std::size_t>(cold_pages_) ? 0 : 1;
        }

        vram_bytes_ = k_hot_.bytes + v_hot_.bytes + indexer_.bytes;
        host_bytes_ = cold_ ? cold_->size() : 0;
        plan_.vram_bytes = vram_bytes_;
        plan_.host_bytes = host_bytes_;
    }

    void release() noexcept {
        page_owner_.clear();
        cold_.reset();
        indexer_ = DeviceBuffer();
        v_hot_   = DeviceBuffer();
        k_hot_   = DeviceBuffer();
        vram_bytes_ = host_bytes_ = 0;
        hot_pages_ = cold_pages_ = capacity_tokens_ = 0;
        layers_    = 0;
        hadamard_  = false;
        plan_      = KvPlan{};
    }

    [[nodiscard]] const KvPlan& plan() const noexcept { return plan_; }
    [[nodiscard]] KvFormat format() const noexcept { return plan_.format; }
    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }
    [[nodiscard]] bool hadamard() const noexcept { return hadamard_; }
    [[nodiscard]] std::int32_t capacity_tokens() const noexcept { return capacity_tokens_; }
    [[nodiscard]] std::int32_t hot_pages() const noexcept { return hot_pages_; }
    [[nodiscard]] std::int32_t cold_pages() const noexcept { return cold_pages_; }
    [[nodiscard]] std::size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }
    [[nodiscard]] bool cold_enabled() const noexcept { return cold_pages_ > 0; }
    [[nodiscard]] const std::vector<std::int32_t>& page_owner() const noexcept { return page_owner_; }

    [[nodiscard]] const void* hot_k(std::int32_t layer) const {
        return static_cast<const std::byte*>(k_hot_.p) + plane_offset(layer, hot_pages_);
    }
    [[nodiscard]] const void* hot_v(std::int32_t layer) const {
        return static_cast<const std::byte*>(v_hot_.p) + plane_offset(layer, hot_pages_);
    }
    [[nodiscard]] const void* cold_k(std::int32_t layer) const {
        if (!cold_) return nullptr;
        return static_cast<const std::byte*>(cold_->device_ptr()) + plane_offset(layer, cold_pages_);
    }
    [[nodiscard]] const void* cold_v(std::int32_t layer) const {
        if (!cold_) return nullptr;
        return static_cast<const std::byte*>(cold_->device_ptr()) +
               static_cast<std::size_t>(layers_) * cold_plane_bytes() +
               plane_offset(layer, cold_pages_);
    }

    [[nodiscard]] QsaKvCache layer_view(std::int32_t layer) const {
        if (layer < 0 || static_cast<std::uint32_t>(layer) >= layers_) {
            throw std::out_of_range("KvCache::layer_view: layer out of range");
        }
        QsaKvCache view;
        view.format          = plan_.format;
        view.capacity_tokens = capacity_tokens_;
        view.cold_pages      = cold_pages_;
        view.hot_pages       = hot_pages_;
        view.page_bytes      = static_cast<std::int32_t>(qsa_kv_page_bytes(plan_.format));
        view.row_bytes       = qsa_kv_row_bytes(plan_.format);
        view.hadamard        = hadamard_;
        view.k_hot           = hot_k(layer);
        view.v_hot           = hot_v(layer);
        view.k_cold          = cold_k(layer);
        view.v_cold          = cold_v(layer);
        return view;
    }

    [[nodiscard]] void* indexer_ring(std::int32_t layer) const {
        return static_cast<std::byte*>(indexer_.p) + indexer_layer_offset(layer);
    }
    [[nodiscard]] void* indexer_block_keys(std::int32_t layer) const {
        return static_cast<std::byte*>(indexer_ring(layer)) +
               static_cast<std::size_t>(kernels::kIdxRing) * kernels::kIdxDim * sizeof(std::uint16_t);
    }

    enum class PageTier : std::int32_t { Cold = 0, Hot = 1 };

    [[nodiscard]] PageTier page_tier(std::int32_t position) const noexcept {
        const std::int32_t page = position / qwr::kKvPageTokens;
        return page < cold_pages_ ? PageTier::Cold : PageTier::Hot;
    }
    [[nodiscard]] std::int32_t page_index(std::int32_t position) const noexcept {
        const std::int32_t page = position / qwr::kKvPageTokens;
        return page < cold_pages_ ? page : page - cold_pages_;
    }

    // One-line description for the load summary.
    [[nodiscard]] std::string describe() const {
        const std::uint64_t mib = 1ull << 20;
        std::string text = std::string(qwr::kv_cache_storage_name(
                               qwr::kv_storage_from_format(plan_.format))) +
                           " KV: hot " + std::to_string(plan_.hot_tokens) + " tok (" +
                           std::to_string(vram_bytes_ / mib) + " MiB VRAM)";
        if (cold_pages_ > 0) {
            text += ", cold " + std::to_string(plan_.cold_tokens) + " tok (" +
                    std::to_string(host_bytes_ / mib) + " MiB pinned host)";
        }
        text += ", " + std::to_string(static_cast<int>(qsa_kv_bytes_per_token(plan_.format))) +
                " B/token/layer";
        return text;
    }

private:
    [[nodiscard]] std::size_t cold_plane_bytes() const noexcept {
        return static_cast<std::size_t>(cold_pages_) * qsa_kv_page_bytes(plan_.format);
    }
    [[nodiscard]] std::size_t plane_offset(std::int32_t layer, std::int32_t pages) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(pages) *
               qsa_kv_page_bytes(plan_.format);
    }
    [[nodiscard]] std::size_t indexer_layer_offset(std::int32_t layer) const noexcept {
        return static_cast<std::size_t>(layer) *
               static_cast<std::size_t>(indexer_state_bytes(capacity_tokens_));
    }

    KvPlan plan_{};
    std::uint32_t layers_         = 0;
    std::int32_t capacity_tokens_ = 0;
    std::int32_t hot_pages_       = 0;
    std::int32_t cold_pages_      = 0;
    std::size_t vram_bytes_       = 0;
    std::size_t host_bytes_       = 0;
    bool hadamard_                = false;

    DeviceBuffer k_hot_;
    DeviceBuffer v_hot_;
    DeviceBuffer indexer_;
    std::unique_ptr<HostRegion> cold_;  // one region: all K planes then all V planes
    std::vector<std::int32_t> page_owner_;
};

// ABI probe defined in kv_cache.cpp: the layout numbers the engine and the kernels rely on.
[[nodiscard]] bool kv_cache_abi_check() noexcept;

}  // namespace qwr::model
