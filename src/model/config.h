// Typed model configuration read from the GGUF metadata (qwen4exp.*) and validated against
// qwr::dims. The GGUF is the only source of truth: no config.json, no safetensors.
#pragma once

#include "io/gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwr::model {

struct SamplingDefaults {
    float temperature  = 1.0f;
    float top_p        = 0.95f;
    std::int32_t top_k = 20;
};

struct ModelConfig {
    std::string architecture;

    std::int32_t hidden        = 0;
    std::int32_t streams       = 0;  // hyper_connection.count
    std::int32_t layers        = 0;  // decoder layers (40)
    std::int32_t block_count   = 0;  // decoder + MTP layer (41)
    std::int32_t vocab         = 0;
    std::int32_t max_positions = 0;
    float rms_eps              = 0.0f;
    float rope_theta           = 0.0f;

    // Gated residual (hyper-connection) mixing.
    std::int32_t gr_lowrank = 0;

    // Gated DeltaNet.
    std::int32_t gdn_qk_heads   = 0;
    std::int32_t gdn_v_heads    = 0;
    std::int32_t gdn_head_dim   = 0;
    std::int32_t gdn_conv_width = 0;
    std::int32_t gdn_state_size = 0;

    // Sparse attention (QSA).
    std::int32_t qsa_heads          = 0;
    std::int32_t qsa_kv_heads       = 0;
    std::int32_t qsa_head_dim       = 0;
    std::int32_t rotary_dim         = 0;
    std::int32_t indexer_heads      = 0;
    std::int32_t indexer_head_dim   = 0;
    std::int32_t indexer_block      = 0;  // compress ratio
    std::int32_t indexer_top_blocks = 0;  // budget / compress ratio

    // Mixture of experts.
    std::int32_t experts      = 0;
    std::int32_t top_k        = 0;
    std::int32_t expert_inter = 0;
    std::int32_t shared_inter = 0;

    // Per-layer n-gram embedding.
    std::int32_t ple_layer         = 0;  // zero-based decoder layer index
    std::int32_t ple_conv_taps     = 0;
    std::int32_t ple_heads_per_ngram = 0;
    std::int32_t ple_head_dim      = 0;
    std::int32_t ple_eos           = 0;
    std::vector<std::int64_t> ple_head_vocab_sizes;
    std::vector<std::int64_t> ple_head_offsets;
    std::vector<std::int64_t> ple_multipliers;

    // MTP.
    std::int32_t mtp_layers     = 0;
    std::int32_t nextn_predict_layers = 0;

    // Per-block attention kind (41 entries; true = QSA/full attention, false = GDN).
    std::vector<bool> qsa_layer;
    std::vector<std::int32_t> compress_ratio;

    std::vector<std::int32_t> eos_token_ids;
    SamplingDefaults sampling;

    static ModelConfig from_gguf(const io::GgufFile& file);
    // Convenience: uses the first shard (the tensor-free PLE shard carries no metadata).
    static ModelConfig from_gguf(const io::GgufSet& set);
};

}  // namespace qwr::model
