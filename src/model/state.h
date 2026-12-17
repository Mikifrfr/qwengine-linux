#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state + verify records, the QSA paged
// KV cache (hot VRAM + optional cold pinned-host tier, QR5 `model/kv_cache.h`), the indexer state,
// the PLE conv state, and the DFlash2 sliding-window KV rings.
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"
#include "model/kv_cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwr::model {

inline constexpr int32_t kQsaCaches = dims::kQsaLayers;  // 10 target caches
// QSA cache index: target layers 0..9, MTP layer = 10. The MTP cache is only allocated when the
// optional drafter is loaded, so the default runtime keeps the exact 10-cache layout.
inline constexpr int32_t kMtpCache = kQsaCaches;

struct StateOptions {
    std::int32_t max_context       = 131072;
    KvFormat kv_format             = KvFormat::Q4_0;
    std::uint32_t kv_hot_tokens    = 65536;
    std::int32_t cold_kv           = -1;  // -1 auto, 0 off, 1 forced
    bool hadamard                  = false;
    bool has_dflash                = false;
    bool has_mtp                   = false;
    std::uint64_t weights_bytes    = 0;
    std::uint64_t dflash_bytes     = 0;
    std::uint64_t workspace_bytes  = 0;
};

struct QsaLayerState {
    kernels::QsaKvCache kv;
    hip_bfloat16* ring       = nullptr;  // [16][128]
    hip_bfloat16* block_keys = nullptr;  // [capacity / 4][128]
};

class ModelState {
public:
    explicit ModelState(const StateOptions& options);
    ModelState(const ModelState&)            = delete;
    ModelState& operator=(const ModelState&) = delete;

    void reset(hipStream_t stream);

    [[nodiscard]] std::int32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::int32_t max_blocks() const noexcept { return capacity_ / 4; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t kv_vram_bytes() const noexcept { return kv_.vram_bytes(); }
    [[nodiscard]] std::size_t kv_host_bytes() const noexcept { return kv_.host_bytes(); }
    [[nodiscard]] KvFormat kv_format() const noexcept { return kv_.format(); }
    [[nodiscard]] const KvPlan& kv_plan() const noexcept { return kv_.plan(); }

    [[nodiscard]] const kernels::GdnStatePool& gdn_pool() const noexcept { return gdn_pool_; }
    [[nodiscard]] const kernels::GdnRecords& gdn_records() const noexcept { return gdn_records_; }
    [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
    [[nodiscard]] float* gdn_recurrent(std::int32_t gdn_layer) const;
    [[nodiscard]] hip_bfloat16* gdn_conv(std::int32_t gdn_layer) const;

    [[nodiscard]] const QsaLayerState& qsa(std::int32_t cache) const {
        return qsa_.at(std::size_t(cache));
    }
    // ORDER II FUTURA: writable cache view, so the T = 4 tree promotion (kernels::qsa_commit_tree4)
    // can be handed the layer's view directly.
    [[nodiscard]] kernels::QsaKvCache& qsa_cache(std::int32_t cache) {
        return qsa_.at(std::size_t(cache)).kv;
    }
    [[nodiscard]] hip_bfloat16* ple_conv_state() const noexcept { return ple_state_; }

    [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
    [[nodiscard]] hip_bfloat16* dflash_k_ring(std::int32_t layer) const {
        return dflash_k_.at(std::size_t(layer));
    }
    [[nodiscard]] hip_bfloat16* dflash_v_ring(std::int32_t layer) const {
        return dflash_v_.at(std::size_t(layer));
    }

    struct Region {
        void* data;
        std::size_t bytes;
    };
    [[nodiscard]] std::vector<Region> snapshot_regions() const;

private:
    StateOptions options_;
    std::int32_t capacity_ = 0;
    KvCache kv_;
    DeviceBuffer buffer_;
    unsigned char* base_ = nullptr;
    std::size_t bytes_   = 0;
    kernels::GdnStatePool gdn_pool_{};
    kernels::GdnRecords gdn_records_{};
    kernels::GdnStepControl* gdn_control_ = nullptr;
    std::vector<QsaLayerState> qsa_;
    hip_bfloat16* ple_state_ = nullptr;
    std::array<hip_bfloat16*, kernels::kDflashLayers> dflash_k_{};
    std::array<hip_bfloat16*, kernels::kDflashLayers> dflash_v_{};
    unsigned char* dflash_ring_base_ = nullptr;
    std::size_t dflash_ring_bytes_   = 0;
};

}  // namespace qwr::model
