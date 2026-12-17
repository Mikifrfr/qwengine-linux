#include "model/config.h"

#include "core/model_dims.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace qwr::model {
namespace {

using namespace qwr::dims;

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("config: " + what);
}

std::string with_prefix(std::string_view key) { return "qwen4exp." + std::string(key); }

std::int64_t get_i(const io::GgufFile& f, std::string_view key) {
    if (!f.has(with_prefix(key))) fail("missing '" + with_prefix(key) + "'");
    return f.get_i(with_prefix(key), 0);
}

double get_f(const io::GgufFile& f, std::string_view key) {
    if (!f.has(with_prefix(key))) fail("missing '" + with_prefix(key) + "'");
    return f.get_f(with_prefix(key), 0.0);
}

void expect(std::int64_t got, std::int64_t want, const char* what) {
    if (got != want) {
        fail(std::string(what) + " is " + std::to_string(got) + ", qwengine-linux requires " +
             std::to_string(want));
    }
}

void expect_f(double got, double want, const char* what) {
    if (std::fabs(got - want) > 1e-6 * std::fabs(want)) {
        fail(std::string(what) + " is " + std::to_string(got) + ", qwengine-linux requires " +
             std::to_string(want));
    }
}

}  // namespace

ModelConfig ModelConfig::from_gguf(const io::GgufFile& file) {
    ModelConfig cfg;
    cfg.architecture = file.get_str("general.architecture");
    if (cfg.architecture != "qwen4exp") {
        fail("general.architecture must be 'qwen4exp', got '" + cfg.architecture + "'");
    }

    cfg.hidden        = static_cast<std::int32_t>(get_i(file, "embedding_length"));
    cfg.streams       = static_cast<std::int32_t>(get_i(file, "hyper_connection.count"));
    cfg.block_count   = static_cast<std::int32_t>(get_i(file, "block_count"));
    cfg.layers        = cfg.block_count - 1;
    // tokenizer.ggml.tokens is the vocabulary array; its length is the vocabulary size.
    const io::MetaValue* tokens_meta = file.meta("tokenizer.ggml.tokens");
    cfg.vocab = tokens_meta != nullptr ? static_cast<std::int32_t>(tokens_meta->count()) : 0;
    cfg.max_positions = static_cast<std::int32_t>(get_i(file, "context_length"));
    cfg.rms_eps       = static_cast<float>(get_f(file, "attention.layer_norm_rms_epsilon"));
    cfg.rope_theta    = static_cast<float>(get_f(file, "rope.freq_base"));
    cfg.gr_lowrank    = static_cast<std::int32_t>(get_i(file, "hyper_connection.low_rank"));

    expect(cfg.hidden, kHidden, "embedding_length");
    expect(cfg.streams, kStreams, "hyper_connection.count");
    expect(cfg.block_count, kBlockCount, "block_count");
    expect(cfg.vocab, kVocab, "tokenizer.ggml.tokens");
    expect_f(cfg.rms_eps, kRmsEps, "attention.layer_norm_rms_epsilon");
    expect_f(cfg.rope_theta, kRopeTheta, "rope.freq_base");
    expect(cfg.gr_lowrank, kGrLowRank, "hyper_connection.low_rank");
    if (cfg.max_positions <= 0) fail("context_length must be positive");

    const auto recurrent = file.get_iarr(with_prefix("attention.recurrent_layers"));
    if (recurrent.size() != static_cast<std::size_t>(kBlockCount)) {
        fail("attention.recurrent_layers must list 41 blocks");
    }
    expect(get_i(file, "full_attention_interval"), kAttentionInterval, "full_attention_interval");
    for (int i = 0; i < kBlockCount; ++i) {
        cfg.qsa_layer.push_back(recurrent[static_cast<std::size_t>(i)] == 0);
        if (i < kLayers && cfg.qsa_layer[static_cast<std::size_t>(i)] != is_qsa_layer(i)) {
            fail("attention.recurrent_layers[" + std::to_string(i) +
                 "] does not follow the 4-layer pattern");
        }
    }
    cfg.compress_ratio = [&] {
        std::vector<std::int32_t> ratios;
        for (auto v : file.get_iarr(with_prefix("attention.compress_ratios"))) {
            ratios.push_back(static_cast<std::int32_t>(v));
        }
        return ratios;
    }();
    if (cfg.compress_ratio.size() != static_cast<std::size_t>(kBlockCount)) {
        fail("attention.compress_ratios must list 41 blocks");
    }

    cfg.gdn_qk_heads   = static_cast<std::int32_t>(get_i(file, "ssm.group_count"));
    cfg.gdn_v_heads    = static_cast<std::int32_t>(get_i(file, "ssm.time_step_rank"));
    cfg.gdn_head_dim   = static_cast<std::int32_t>(get_i(file, "ssm.state_size"));
    cfg.gdn_conv_width = static_cast<std::int32_t>(get_i(file, "ssm.conv_kernel"));
    cfg.gdn_state_size = static_cast<std::int32_t>(get_i(file, "ssm.state_size"));
    expect(cfg.gdn_qk_heads, kGdnQkHeads, "ssm.group_count");
    expect(cfg.gdn_head_dim, kGdnHeadDim, "ssm.state_size");
    expect(cfg.gdn_conv_width, kGdnConvWidth, "ssm.conv_kernel");
    expect(get_i(file, "ssm.inner_size"), kGdnValueDim, "ssm.inner_size");

    cfg.qsa_heads    = static_cast<std::int32_t>(get_i(file, "attention.head_count"));
    cfg.qsa_kv_heads = static_cast<std::int32_t>(get_i(file, "attention.head_count_kv"));
    cfg.qsa_head_dim = static_cast<std::int32_t>(get_i(file, "attention.key_length"));
    cfg.rotary_dim   = static_cast<std::int32_t>(get_i(file, "rope.dimension_count"));
    expect(cfg.qsa_heads, kQsaHeads, "attention.head_count");
    expect(cfg.qsa_kv_heads, kQsaKvHeads, "attention.head_count_kv");
    expect(cfg.qsa_head_dim, kQsaHeadDim, "attention.key_length");
    expect(get_i(file, "attention.value_length"), kQsaHeadDim, "attention.value_length");
    expect(cfg.rotary_dim, kQsaRotaryDim, "rope.dimension_count");

    cfg.indexer_heads    = static_cast<std::int32_t>(get_i(file, "attention.indexer.head_count"));
    cfg.indexer_head_dim = static_cast<std::int32_t>(get_i(file, "attention.indexer.key_length"));
    expect(cfg.indexer_heads, kIndexerHeads, "attention.indexer.head_count");
    expect(cfg.indexer_head_dim, kIndexerHeadDim, "attention.indexer.key_length");
    cfg.indexer_block      = kIndexerBlock;
    cfg.indexer_top_blocks = static_cast<std::int32_t>(get_i(file, "attention.indexer.top_k")) /
                             cfg.indexer_block;
    expect(cfg.indexer_top_blocks, kIndexerTopBlocks,
           "attention.indexer.top_k / indexer_compress_ratio");

    cfg.experts        = static_cast<std::int32_t>(get_i(file, "expert_count"));
    cfg.top_k          = static_cast<std::int32_t>(get_i(file, "expert_used_count"));
    cfg.expert_inter   = static_cast<std::int32_t>(get_i(file, "expert_feed_forward_length"));
    cfg.shared_inter   = static_cast<std::int32_t>(get_i(file, "expert_shared_feed_forward_length"));
    expect(cfg.experts, kExperts, "expert_count");
    expect(cfg.top_k, kTopK, "expert_used_count");
    expect(cfg.expert_inter, kExpertInter, "expert_feed_forward_length");
    expect(cfg.shared_inter, kSharedInter, "expert_shared_feed_forward_length");

    const auto ple_layers = file.get_iarr(with_prefix("ple.layers"));
    if (ple_layers.size() != 1) fail("exactly one PLE layer is supported");
    // qwen4exp.ple.layers carries the zero-based block index (blk.1.* holds the PLE tensors).
    cfg.ple_layer           = static_cast<std::int32_t>(ple_layers[0]);
    cfg.ple_conv_taps       = static_cast<std::int32_t>(get_i(file, "ple.conv_kernel"));
    cfg.ple_heads_per_ngram   = static_cast<std::int32_t>(get_i(file, "ple.heads_per_ngram"));
    cfg.ple_head_dim          = static_cast<std::int32_t>(get_i(file, "embedding_length_per_layer_input"));
    cfg.ple_eos               = static_cast<std::int32_t>(get_i(file, "ple.eos_token_id"));
    expect(cfg.ple_layer, kPleLayer, "ple.layers - 1");
    expect(cfg.ple_conv_taps, kPleConvTaps, "ple.conv_kernel");
    expect(cfg.ple_heads_per_ngram, 8, "ple.heads_per_ngram");
    expect(cfg.ple_head_dim, kPleHeadDim, "embedding_length_per_layer_input");
    expect(cfg.ple_eos, kEosToken, "ple.eos_token_id");
    expect(get_i(file, "ple.ngram_size"), 3, "ple.ngram_size");

    for (auto v : file.get_iarr(with_prefix("ple.head_vocab_sizes"))) {
        cfg.ple_head_vocab_sizes.push_back(v);
    }
    for (auto v : file.get_iarr(with_prefix("ple.head_offsets"))) {
        cfg.ple_head_offsets.push_back(v);
    }
    for (auto v : file.get_iarr(with_prefix("ple.layer_multipliers"))) {
        cfg.ple_multipliers.push_back(v);
    }
    if (cfg.ple_head_vocab_sizes.size() != static_cast<std::size_t>(kPleHeads) ||
        cfg.ple_head_offsets.size() != static_cast<std::size_t>(kPleHeads) ||
        cfg.ple_multipliers.size() != 3) {
        fail("PLE head tables must carry 16 sizes, 16 offsets and 3 multipliers");
    }

    cfg.mtp_layers            = 1;
    cfg.nextn_predict_layers  = static_cast<std::int32_t>(get_i(file, "nextn_predict_layers"));
    expect(cfg.nextn_predict_layers, 1, "nextn_predict_layers");
    expect(cfg.block_count - cfg.layers, cfg.nextn_predict_layers, "block_count - layers");

    cfg.sampling.temperature = static_cast<float>(file.get_f("general.sampling.temp", 1.0));
    cfg.sampling.top_p       = static_cast<float>(file.get_f("general.sampling.top_p", 0.95));
    cfg.sampling.top_k       = static_cast<std::int32_t>(file.get_i("general.sampling.top_k", 20));
    cfg.eos_token_ids        = {cfg.ple_eos};
    return cfg;
}

ModelConfig ModelConfig::from_gguf(const io::GgufSet& set) {
    for (const auto& shard : set.shards()) {
        if (shard.has("qwen4exp.block_count")) { return from_gguf(shard); }
    }
    if (set.size() == 0) fail("empty GgufSet");
    return from_gguf(set.shard(0));
}

}  // namespace qwr::model
