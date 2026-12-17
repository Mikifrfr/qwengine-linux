#pragma once

// GGUF binding for the DFlash2 drafter (dflash2-Qwen4-35B-A3B-{Q8_0,Q4_K,Q4_0}.gguf).
//
// The checkpoint is uploaded verbatim: the GGUF block layout is the compute format. Only the small
// F32 norm vectors and the four dynamic-convolution base kernels are converted to BF16 on the
// host during load (they are consumed by the drafter's RMSNorm/conv kernels in BF16).
#include "core/arena.h"
#include "io/gguf.h"
#include "kernels/dflash/dflash.h"

#include <array>
#include <cstdint>
#include <filesystem>

namespace qwr::kernels {

struct DFlashConfigEx {
    float rms_norm_eps          = 1e-6f;
    std::int32_t mask_token_id  = 248077;
    std::int32_t sliding_window = kDflashSlidingWindow;
    bool is_causal              = true;
    std::int32_t block_size     = kDflashBlockSize;
    std::int32_t num_layers     = kDflashLayers;
    std::array<std::int32_t, kDflashNumTaps> target_layer_ids{19, 23, 27, 31, 35};
};

class DFlashWeights {
public:
    static DFlashWeights load(const io::GgufFile& file, hipStream_t stream);

    DFlashWeights() = default;
    DFlashWeights(DFlashWeights&&) noexcept            = default;
    DFlashWeights& operator=(DFlashWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return fc_.data != nullptr; }
    [[nodiscard]] const DFlashConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const DFMat& fc() const noexcept { return fc_; }
    [[nodiscard]] const hip_bfloat16* hidden_norm() const noexcept { return hidden_norm_; }
    [[nodiscard]] const hip_bfloat16* norm() const noexcept { return norm_; }
    [[nodiscard]] const DFlashLayerWeights& layer(int i) const {
        return layers_.at(std::size_t(i));
    }
    [[nodiscard]] const DFlashSelectorWeights& selector() const noexcept { return selector_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_read_; }

    [[nodiscard]] std::int32_t tap_slot_for_layer(std::int32_t l) const noexcept {
        for (std::int32_t s = 0; s < kDflashNumTaps; ++s) {
            if (cfg_ex_.target_layer_ids[std::size_t(s)] + 1 == l) return s;
        }
        return -1;
    }

private:
    DFlashConfig cfg_{};
    DFlashConfigEx cfg_ex_{};
    DeviceBuffer device_;
    DeviceBuffer bf16_;
    DFMat fc_{};
    const hip_bfloat16* hidden_norm_ = nullptr;
    const hip_bfloat16* norm_        = nullptr;
    std::array<DFlashLayerWeights, kDflashLayers> layers_{};
    DFlashSelectorWeights selector_{};
    std::uint64_t bytes_      = 0;
    std::uint64_t bytes_read_ = 0;
};

}  // namespace qwr::kernels
