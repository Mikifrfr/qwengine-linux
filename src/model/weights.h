// Device-resident weights of Qwen4-35B-A3B, bound directly from the RDNA3-WMMA-IQ2 GGUF
// (Q4 blueprint 2.2 / 2.3.2). The GGUF blocks ARE the compute format: there is no dequantize or
// requantize pass at load. Every one of the 911 shard-1 tensors is bound to a typed view inside
// one device arena; the PLE engram (11.5 GB) is never uploaded and stays in the host mapping.
#pragma once

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "io/gguf.h"
#include "kernels/linear/linear.h"
#include "model/config.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace qwr::model {

using kernels::GgmlType;
using kernels::QWeight;

inline constexpr std::uint64_t kShard1TensorBytes = 11'612'253'696ull;

inline GgmlType to_ggml(io::GgmlType type) {
    return static_cast<GgmlType>(static_cast<std::uint32_t>(type));
}

struct F32View {
    const float* data  = nullptr;
    std::int32_t count = 0;
};

// Gated residual (hyper-connection) block: the GGUF fuses the low-rank down projection and the
// four stream-inject logits into one 260-row matrix (n = 260, k = 8192).
struct GrWeights {
    F32View hc_norm;        // [8192]
    QWeight down_inject;    // [260, 8192]  rows 0..255 down, 256..259 inject
    QWeight up;             // [8192, 256]
};

struct GdnWeights {
    QWeight qkvz;      // [12288, 2048]
    QWeight ab;        // [64, 2048]
    F32View conv;      // [4, 8192]
    F32View A_log;     // [32]
    F32View dt_bias;   // [32]
    F32View norm;      // [128]
    QWeight out;       // [2048, 4096]
};

struct QsaWeights {
    QWeight q;         // [8192, 2048]
    QWeight k;         // [512, 2048]
    QWeight v;         // [512, 2048]
    QWeight o;         // [2048, 4096]
    F32View q_norm;    // [256]
    F32View k_norm;    // [256]
    QWeight idx_q;     // [512, 2048] BF16
    QWeight idx_k;     // [128, 2048] BF16
    F32View idx_q_norm;  // [128]
    F32View idx_k_norm;  // [128]
};

struct MoeWeights {
    F32View router;       // [2048, 256]
    F32View shared_gate;  // [2048]
    QWeight shared_gate_w;  // [512, 2048]
    QWeight shared_up_w;    // [512, 2048]
    QWeight shared_down_w;  // [2048, 512]
};

// Routed experts: 256 expert-major matrices per projection (ne0 innermost).
struct IqExperts {
    const std::uint8_t* gate   = nullptr;
    const std::uint8_t* up     = nullptr;
    const std::uint8_t* down   = nullptr;
    GgmlType gate_type         = GgmlType::IQ2_XXS;
    GgmlType up_type           = GgmlType::IQ2_XXS;
    GgmlType down_type         = GgmlType::IQ2_XXS;
    std::uint32_t gate_row_bytes    = 0;
    std::uint32_t up_row_bytes      = 0;
    std::uint32_t down_row_bytes    = 0;
    std::uint32_t gate_expert_bytes = 0;
    std::uint32_t up_expert_bytes   = 0;
    std::uint32_t down_expert_bytes = 0;
    std::int32_t gate_k = 0, gate_n = 0;
    std::int32_t down_k = 0, down_n = 0;
};

struct LayerWeights {
    bool qsa = false;
    GrWeights attn_gr;
    GrWeights mlp_gr;
    GdnWeights gdn;
    QsaWeights attn;
    MoeWeights moe;
    IqExperts experts;
};

struct PleWeights {
    QWeight key;         // [8192, 2048] BF16
    QWeight value;       // [2048, 2048] BF16
    F32View norm_key;    // [8192]
    F32View norm_query;  // [8192]
    F32View norm_conv;   // [8192]
    QWeight conv;        // [4, 8192] F16
};

struct MixerWeights {
    F32View hc_norm;  // [8192] final RMSNorm (there is no separate output_norm)
    QWeight down;     // [256, 8192]
    QWeight up;       // [8192, 256]
};

struct MtpWeights {
    bool present = false;
    QWeight eh_proj;   // [2048, 4096] = concat(embed, hidden) -> hidden
    F32View enorm;     // [2048]
    F32View hnorm;     // [8192]
    GrWeights head_gr; // hc_head_{norm,down,up}
    LayerWeights layer;
};

struct EmbeddingTable {
    const void* data        = nullptr;
    GgmlType type           = GgmlType::IQ4_NL;
    std::int32_t rows       = 0;
    std::int32_t cols       = 0;
    std::uint32_t row_bytes = 0;
    bool host_resident      = false;
};

struct WeightsOptions {
    // Kept for source compatibility with the safetensors loader; the GGUF path never widens.
    bool dense_bf16 = false;
    // Optional CPU residency for the two biggest non-expert tensors. Both are allocated with
    // hipHostMalloc (device-visible), so the gather/GEMV kernels read them zero-copy.
    bool host_token_embd = false;
    bool host_mtp        = false;
    int read_threads     = 8;
};

struct WeightsLoadStats {
    double load_seconds      = 0.0;
    std::uint64_t bytes_read = 0;
    std::uint64_t h2d_bytes  = 0;
    std::uint64_t dense_vram = 0;
    std::uint64_t experts_vram = 0;
    std::uint64_t host_bytes = 0;
    std::uint32_t tensors_bound = 0;
};

class ModelWeights {
public:
    static ModelWeights load(const io::GgufSet& gguf, hipStream_t stream,
                             const WeightsOptions& options = {});

    ModelWeights()                                    = default;
    ModelWeights(ModelWeights&&) noexcept             = default;
    ModelWeights& operator=(ModelWeights&&) noexcept  = default;

    [[nodiscard]] const LayerWeights& layer(int i) const { return layers_.at(std::size_t(i)); }
    [[nodiscard]] const MtpWeights& mtp() const noexcept { return mtp_; }
    [[nodiscard]] const MixerWeights& mixer() const noexcept { return mixer_; }
    [[nodiscard]] const PleWeights& ple() const noexcept { return ple_; }
    [[nodiscard]] const QWeight& lm_head() const noexcept { return lm_head_; }
    [[nodiscard]] const EmbeddingTable& embedding() const noexcept { return embedding_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept { return host_bytes_; }
    [[nodiscard]] const WeightsLoadStats& stats() const noexcept { return stats_; }

private:
    ModelConfig config_;
    std::array<LayerWeights, dims::kLayers> layers_{};
    MtpWeights mtp_;
    MixerWeights mixer_;
    PleWeights ple_;
    QWeight lm_head_;
    EmbeddingTable embedding_;

    // One arena for every uploaded tensor; tensors are 32 B aligned and no padding is inserted
    // beyond each tensor's own extent, so the used bytes equal the GGUF extent sum exactly.
    DeviceBuffer arena_;
    std::optional<MappedHostBuffer> host_token_embd_;
    std::optional<MappedHostBuffer> host_mtp_;

    std::uint64_t vram_bytes_ = 0;
    std::uint64_t host_bytes_ = 0;
    WeightsLoadStats stats_;
};

}  // namespace qwr::model
