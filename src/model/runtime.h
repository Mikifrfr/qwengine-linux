#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GGUF-bound weights, the
// host-mapped PLE engram, optional DFlash2 drafter, per-sequence state, workspace, and the
// Forward composer. It runs eager prefill chunks; decode/verify graphs are built by StepRunner.
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/gguf.h"
#include "io/ple_store.h"
#include "kernels/dflash/dflash_weights.h"
#include "kernels/qsa/qsa.h"
#include "model/exl3_weights.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/workspace.h"
#include "qwr/types.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwr::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    std::filesystem::path gguf_path;
    std::filesystem::path ple_path;
    std::filesystem::path dflash_path;
    // When set, load `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` from this directory instead of the GGUF
    // weights. `gguf_path` is then used only for PLE metadata (or auto-discovered next to --ple).
    std::filesystem::path exl3_path;
    std::int32_t max_context   = 131072;
    std::int32_t prefill_chunk = 512;
    KvFormat kv                = KvFormat::Q4_0;
    std::uint32_t kv_hot_tokens = 65536;
    std::int32_t cold_kv       = -1;
    bool kv_hadamard           = false;
    std::int32_t logit_rows    = 16;
    int read_threads           = 8;
    bool dflash_use_draft_head = false;
    // Load the optional `mtp.*` drafter (EXL3 checkpoints) and allocate its QSA cache.
    bool mtp                   = false;
};

struct PrefillHooks {
    std::function<void(std::int32_t layer, std::int32_t pos0, std::int32_t T)> after_layer;
    std::function<void(std::int32_t pos0, std::int32_t rows, const float* logits)> on_logits;
    std::function<void(std::int32_t position)> after_chunk;
    std::int32_t stop_after_layer = -1;
};

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const Exl3Weights& exl3_weights() const noexcept { return *exl3_weights_; }
    [[nodiscard]] bool has_exl3() const noexcept { return exl3_weights_ != nullptr; }
    [[nodiscard]] const EmbeddingTable& embedding() const noexcept {
        return exl3_weights_ ? exl3_weights_->embedding() : weights_.embedding();
    }
    [[nodiscard]] const kernels::DFlashWeights& dflash_weights() const noexcept {
        return dflash_weights_;
    }
    using DFlashWeights = kernels::DFlashWeights;
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] bool has_mtp() const noexcept {
        return mtp_loaded_ && exl3_weights_ && exl3_weights_->mtp().present;
    }
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] bool has_ple() const noexcept { return ple_store_ != nullptr; }
    [[nodiscard]] std::uint64_t ple_table_bytes() const noexcept {
        return ple_store_ ? ple_store_->table_bytes() : 0;
    }
    [[nodiscard]] std::uint64_t ple_lookups() const noexcept {
        return ple_store_ ? ple_store_->lookups() : 0;
    }
    [[nodiscard]] bool ple_in_vram() const noexcept { return false; }
    [[nodiscard]] std::size_t ple_vram_bytes() const noexcept { return 0; }
    [[nodiscard]] std::uint8_t* ple_staging_host() const noexcept {
        return static_cast<std::uint8_t*>(ple_buf_.data());
    }
    [[nodiscard]] const std::uint8_t* ple_staging_device() const noexcept {
        return static_cast<const std::uint8_t*>(ple_buf_.device_ptr());
    }
    [[nodiscard]] void* ple_dev_ptr() const noexcept { return ple_dev_.p; }
    [[nodiscard]] std::size_t ple_buf_bytes() const noexcept { return ple_buf_.size(); }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_.size() + (input_staging_ ? input_staging_->size() : 0);
    }

    void reset_sequence();
    // Copies the PLE rows just gathered into ple_staging_host() to the device staging buffer the
    // forward pass reads (T * 16 rows of 72 B).
    void sync_ple_rows(std::int32_t T, hipStream_t s);
    [[nodiscard]] std::int32_t position() const noexcept { return position_; }
    [[nodiscard]] const io::NgramHistory& ngram_history() const noexcept { return history_; }

    void prefill(std::span<const std::int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<std::int32_t> next_token = std::nullopt);
    [[nodiscard]] std::int32_t last_rows() const noexcept { return last_rows_; }
    std::uint32_t next_seq();
    void commit(std::span<const std::int32_t> tokens);

    void reset_dflash_supplement(std::span<const std::int32_t> seed_tokens = {});
    void note_dflash_tokens(std::span<const std::int32_t> tokens);
    void sync_dflash_supplement(hipStream_t s);

    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host) const;
    void restore_from(const void* host, std::int32_t position, const io::NgramHistory& history);
    [[nodiscard]] std::string summary() const;

private:
    void prefill_chunk(const std::int32_t* tokens, std::int32_t T, bool has_next, std::int32_t next,
                       const PrefillHooks* hooks);

    RuntimeOptions options_;
    hipStream_t stream_     = nullptr;
    hipStream_t bg_stream_  = nullptr;
    hipStream_t aux_stream_ = nullptr;
    std::unique_ptr<io::GgufFile> ple_file_;
    std::unique_ptr<io::GgufFile> ple_meta_file_;
    std::unique_ptr<io::GgufFile> dflash_file_;
    io::GgufSet gguf_;
    ModelWeights weights_;
    std::unique_ptr<Exl3Weights> exl3_weights_;
    kernels::DFlashWeights dflash_weights_;
    std::unique_ptr<io::PleStore> ple_store_;
    DeviceBuffer ple_conv_;
    const float* ple_conv_f32_ = nullptr;
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    MappedHostBuffer ple_buf_;
    DeviceBuffer ple_dev_;
    DeviceBuffer ple_exl3_bias_;
    std::unique_ptr<PinnedHostBuffer> input_staging_;
    std::unique_ptr<Forward> forward_;
    io::NgramHistory history_{};
    std::int32_t position_  = 0;
    std::int32_t last_rows_ = 0;
    std::uint32_t seq_      = 0;
    bool mtp_loaded_        = false;

    std::vector<std::uint8_t> dflash_in_draft_vocab_;
    std::vector<std::uint32_t> dflash_supp_stamp_;
    std::uint32_t dflash_supp_epoch_ = 1;
    std::array<std::int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids_{};
    std::int32_t dflash_supp_count_     = 0;
    std::int32_t dflash_supp_write_pos_ = 0;
    bool dflash_supp_dirty_             = true;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
};

}  // namespace qwr::model
