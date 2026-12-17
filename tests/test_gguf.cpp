// Gate G1 -- exact GGUF parsing of the three real assets (Q4 blueprint Â§0.2 / Â§2.3.1).
//
//   shard 1 : RDNA3-WMMA-IQ2 00001-of-00002   911 tensors, 10.815 GiB
//   shard 2 : UD-IQ2_XXS   00002-of-00002       1 tensor,  per_layer_token_embd (IQ4_NL)
//   dflash2 : dflash2-...-Q8_0                   81 tensors, 0.391 GiB
//
// Every number below was measured with tools/sum_gguf.py against the reference GGUF assets.
#include "io/gguf.h"
#include "io/ple_store.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

void require(bool condition, std::string_view what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
}

template <class A, class B>
void require_eq(const A& got, const B& want, std::string_view what) {
    if (got == want) { return; }
    std::cerr << "FAIL: " << what << ": got " << got << ", expected " << want << '\n';
    ++g_failures;
}

std::filesystem::path models_dir() {
    if (const char* env = std::getenv("QWR_MODELS_DIR"); env != nullptr && *env != '\0') {
        return env;
    }
    if (const char* env = std::getenv("QWENGINE_MODELS_DIR"); env != nullptr && *env != '\0') {
        return env;
    }
    return QWR_MODELS_DIR;
}

struct Paths {
    std::filesystem::path shard1;
    std::filesystem::path shard2;
    std::filesystem::path dflash;
};

bool resolve(Paths& paths) {
    const auto root = models_dir();
    paths.shard1  = root / "RDNA3-WMMA-IQ2" / "Qwen4-35B-A3B-RDNA3-WMMA-IQ2-00001-of-00002.gguf";
    paths.shard2  = root / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf";
    paths.dflash  = root / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf";
    for (const auto* path : {&paths.shard1, &paths.shard2, &paths.dflash}) {
        if (!std::filesystem::exists(*path)) {
            std::cout << "SKIP: " << path->string() << " not present\n";
            return false;
        }
    }
    return true;
}

void test_shard1(const std::filesystem::path& path) {
    std::cout << "[shard1] " << path.filename().string() << '\n';
    const auto file = qwr::io::GgufFile::open(path);

    require_eq(file.version(), 3u, "version");
    require_eq(file.raw_header_end(), 11006534ull, "raw header end");
    require_eq(file.data_offset(), 11006560ull, "data offset (align 32)");
    require_eq(file.data_bytes(), 11612253696ull, "data bytes");
    require_eq(file.file_size(), 11623260256ull, "file size");
    require_eq(file.tensors().size(), std::size_t{911}, "tensor count");
    require_eq(file.metadata().size(), std::size_t{70}, "metadata kv count");
    require_eq(file.split_no(), 0, "split.no");
    require_eq(file.split_count(), 2, "split.count");

    // Type census (tensor count and byte total per ggml type).
    struct Census { std::int64_t count; std::int64_t bytes; };
    const std::map<std::string, Census> expected{
        {"F32", {335, 93199872}},
        {"F16", {1, 65536}},
        {"BF16", {24, 70778880}},
        {"Q4_K", {389, 1313722368}},
        {"Q5_K", {41, 537067520}},
        {"IQ2_XXS", {48, 3321888768}},
        {"IQ2_XS", {40, 3103784960}},
        {"IQ2_S", {24, 2063597568}},
        {"IQ3_XXS", {8, 822083584}},
        {"IQ4_NL", {1, 286064640}},
    };
    std::map<std::string, Census> census;
    for (const auto& t : file.tensors()) { census[qwr::io::type_name(t.type)].count += 1; }
    for (const auto& t : file.tensors()) { census[qwr::io::type_name(t.type)].bytes += static_cast<std::int64_t>(t.bytes); }

    require_eq(census.size(), expected.size(), "distinct ggml types");
    for (const auto& [name, want] : expected) {
        const auto it = census.find(name);
        require(it != census.end(), std::string("type present: ") + name);
        if (it != census.end()) {
            require_eq(it->second.count, want.count, std::string("type count: ") + name);
            require_eq(it->second.bytes, want.bytes, std::string("type bytes: ") + name);
        }
    }

    // Contiguous packing and exact end of file.
    std::uint64_t expected_offset = 0;
    for (const auto& t : file.tensors()) {
        if (t.offset != expected_offset) {
            std::cerr << "FAIL: tensor " << t.name << " offset " << t.offset << ", expected "
                      << expected_offset << '\n';
            ++g_failures;
            break;
        }
        expected_offset += t.bytes;
        // Recompute the byte size from the shape/type as an independent check.
        require_eq(qwr::io::tensor_bytes(t.type, t.ne), t.bytes,
                   std::string("tensor_bytes: ") + t.name);
    }
    require_eq(expected_offset, file.data_bytes(), "sum of tensor bytes");
    require_eq(file.data_offset() + file.data_bytes(), file.file_size(), "data end == EOF");
    require(file.find("blk.0.ffn_gate_inp.weight") != nullptr &&
                file.find("blk.0.ffn_gate_inp.weight")->offset == 0,
            "first tensor offset");
    require(file.find("token_embd.weight") != nullptr &&
                file.find("token_embd.weight")->offset == 11326189056ull,
            "last tensor offset");

    // Spot-check the two tensors the loader binds first/last.
    const auto* output = file.find("output.weight");
    require(output != nullptr, "output.weight exists");
    if (output != nullptr) {
        require(output->type == qwr::io::GgmlType::Q5_K, "output.weight is Q5_K");
        require_eq(output->ne[0], 2048ull, "output.weight ne0");
        require_eq(output->ne[1], 248320ull, "output.weight ne1");
        require_eq(output->bytes, 349634560ull, "output.weight bytes");
        require_eq(output->offset, 10976554496ull, "output.weight offset");
    }
    const auto* embd = file.find("token_embd.weight");
    require(embd != nullptr, "token_embd.weight exists");
    if (embd != nullptr) {
        require(embd->type == qwr::io::GgmlType::IQ4_NL, "token_embd.weight is IQ4_NL");
        require_eq(embd->bytes, 286064640ull, "token_embd.weight bytes");
    }
    const auto* hc = file.find("blk.0.hc_attn_down_inject.weight");
    require(hc != nullptr, "fused 260-row HC tensor exists");
    if (hc != nullptr) {
        require(hc->type == qwr::io::GgmlType::Q4_K, "hc_attn_down_inject is Q4_K");
        require_eq(hc->ne[0], 8192ull, "hc_attn_down_inject ne0");
        require_eq(hc->ne[1], 260ull, "hc_attn_down_inject ne1 (fused down+inject)");
    }
    const auto* exps = file.find("blk.0.ffn_gate_exps.weight");
    require(exps != nullptr, "routed experts exist");
    if (exps != nullptr) {
        require_eq(exps->ndim, 3u, "ffn_gate_exps ndim");
        require_eq(exps->ne[2], 256ull, "ffn_gate_exps experts");
        require(exps->type == qwr::io::GgmlType::IQ2_XXS, "ffn_gate_exps is IQ2_XXS");
    }

    // Metadata the config loader and the PLE store depend on.
    require_eq(file.get_str("general.architecture"), std::string("qwen4exp"), "architecture");
    require_eq(file.get_str("general.name"), std::string("Qwen4-35B-A3B"), "model name");
    require_eq(file.get_i("qwen4exp.block_count", -1), 41, "block_count");
    require_eq(file.get_i("qwen4exp.context_length", -1), 1048576, "context_length");
    require_eq(file.get_i("qwen4exp.embedding_length", -1), 2048, "embedding_length");
    require_eq(file.get_i("qwen4exp.attention.head_count", -1), 16, "head_count");
    require_eq(file.get_i("qwen4exp.attention.head_count_kv", -1), 2, "head_count_kv");
    require_eq(file.get_i("qwen4exp.attention.key_length", -1), 256, "key_length");
    require_eq(file.get_i("qwen4exp.attention.value_length", -1), 256, "value_length");
    require_eq(file.get_i("qwen4exp.attention.indexer.head_count", -1), 4, "indexer heads");
    require_eq(file.get_i("qwen4exp.attention.indexer.key_length", -1), 128, "indexer key");
    require_eq(file.get_i("qwen4exp.attention.indexer.top_k", -1), 2048, "indexer top_k");
    require_eq(file.get_i("qwen4exp.expert_count", -1), 256, "expert_count");
    require_eq(file.get_i("qwen4exp.expert_used_count", -1), 8, "expert_used_count");
    require_eq(file.get_i("qwen4exp.expert_feed_forward_length", -1), 512, "expert ff");
    require_eq(file.get_i("qwen4exp.expert_shared_feed_forward_length", -1), 512, "shared ff");
    require_eq(file.get_i("qwen4exp.nextn_predict_layers", -1), 1, "nextn layers");
    require_eq(file.get_i("qwen4exp.rope.dimension_count", -1), 64, "rope dim");
    require(file.get_f("qwen4exp.rope.freq_base", 0.0) == 10000000.0, "rope freq base");
    require_eq(file.get_i("qwen4exp.hyper_connection.count", -1), 4, "hc streams");
    require_eq(file.get_i("qwen4exp.hyper_connection.low_rank", -1), 256, "hc low rank");
    require_eq(file.get_i("qwen4exp.ple.eos_token_id", -1), 248044, "ple eos");
    require_eq(file.get_i("qwen4exp.ple.ngram_size", -1), 3, "ple ngram size");
    require_eq(file.get_i("qwen4exp.ple.heads_per_ngram", -1), 8, "ple heads per ngram");
    require(std::abs(file.get_f("qwen4exp.attention.layer_norm_rms_epsilon", 0.0) - 1e-6) < 1e-12,
            "rms epsilon");
    require_eq(file.get_i("split.tensors.count", -1), 912, "split.tensors.count");

    const std::vector<std::int64_t> want_offsets{
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    const std::vector<std::int64_t> want_sizes{
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    require(file.get_iarr("qwen4exp.ple.head_offsets") == want_offsets, "ple head_offsets");
    require(file.get_iarr("qwen4exp.ple.head_vocab_sizes") == want_sizes, "ple head_vocab_sizes");
    require(file.get_iarr("qwen4exp.ple.layer_multipliers") ==
                std::vector<std::int64_t>{23703573157769LL, 20109073645365LL, 8052911324071LL},
            "ple layer_multipliers");

    require_eq(file.get_str("tokenizer.ggml.model"), std::string("gpt2"), "tokenizer model");
    require_eq(file.get_i("tokenizer.ggml.eos_token_id", -1), 248046, "tokenizer eos");
    require_eq(file.get_strarr("tokenizer.ggml.tokens").size(), std::size_t{248320}, "token count");
    require_eq(file.get_strarr("tokenizer.ggml.merges").size(), std::size_t{247587}, "merge count");
    require_eq(file.get_iarr("tokenizer.ggml.token_type").size(), std::size_t{248320},
               "token_type count");
    require(file.get_bool("tokenizer.ggml.add_bos_token", true) == false, "add_bos_token");
    require(!file.get_str("tokenizer.chat_template").empty(), "chat template present");

    // Unique names.
    std::map<std::string, int> names;
    for (const auto& t : file.tensors()) { ++names[t.name]; }
    std::size_t duplicates = 0;
    for (const auto& [name, count] : names) {
        if (count != 1) { ++duplicates; std::cerr << "  duplicate tensor " << name << '\n'; }
    }
    require_eq(duplicates, std::size_t{0}, "duplicate tensor names");

    // The whole-file mapping must succeed for a 11.6 GB file (L5).
    require(file.mapped() != nullptr, "MapViewOfFile(shard1)");
    require_eq(file.mapped_bytes(), file.file_size(), "mapped bytes");
}

void test_shard2(const std::filesystem::path& path, const std::filesystem::path& metadata_path) {
    std::cout << "[shard2] " << path.filename().string() << '\n';
    const auto metadata = qwr::io::GgufFile::open(metadata_path);
    const auto file = qwr::io::GgufFile::open(path);
    require_eq(file.version(), 3u, "version");
    require_eq(file.tensors().size(), std::size_t{1}, "tensor count");
    require_eq(file.data_offset(), 192ull, "data offset");
    require_eq(file.data_bytes(), 11520258048ull, "data bytes");
    require_eq(file.file_size(), 11520258240ull, "file size");
    require_eq(file.split_no(), 1, "split.no");

    const auto* tensor = file.find("per_layer_token_embd.weight");
    require(tensor != nullptr, "engram tensor exists");
    if (tensor != nullptr) {
        require(tensor->type == qwr::io::GgmlType::IQ4_NL, "engram is IQ4_NL");
        require_eq(tensor->ndim, 2u, "engram ndim");
        require_eq(tensor->ne[0], 128ull, "engram row values");
        require_eq(tensor->ne[1], 160003584ull, "engram rows");
        require_eq(tensor->offset, 0ull, "engram offset");
        require_eq(tensor->bytes, 11520258048ull, "engram bytes");
    }

    const auto* engram = file.find("per_layer_token_embd.weight");
    require(engram != nullptr, "engram tensor exists for params");
    const auto params = qwr::io::PleParams::from_gguf(metadata, *engram);
    require_eq(params.row_bytes, 72, "engram row bytes");
    require_eq(params.total_rows, 160003584ull, "engram rows (params)");
    require_eq(static_cast<std::int64_t>(params.eos), 248044, "engram eos");
    require_eq(params.multipliers[0], 23703573157769LL, "ple multiplier 0");
    require_eq(params.head_offsets[15] + params.head_sizes[15], 160003086LL,
               "last head end (max row id + 1)");

    // Reference row ids computed from the documented hash (tools/reference_ngram.py).
    const std::array<std::int32_t, 3> tokens{100, 200, 300};
    std::uint64_t ids[3 * qwr::io::kNgramHeads] = {};
    qwr::io::ngram_row_ids(params, tokens.data(), 3, qwr::io::NgramHistory::start(params.eos), ids);
    const std::array<std::uint64_t, 16> want_first{
        5545709, 16755459, 21749681, 38186478, 46929569, 58784278, 66626256, 72945455,
        84194063, 90471018, 108727164, 114620943, 120107982, 131727335, 144452681, 158008348};
    const std::array<std::uint64_t, 16> want_second{
        9161226, 10874921, 21696390, 37363563, 43074319, 54822811, 69356256, 76944837,
        86708186, 94898697, 108087614, 112023112, 126171526, 132447402, 147340122, 152926290};
    const std::array<std::uint64_t, 16> want_third{
        6259723, 12723111, 27439337, 33525505, 49653842, 52559602, 63294307, 72452829,
        80933319, 92836577, 108572479, 110493220, 123061349, 136282525, 146672077, 158510839};
    for (int h = 0; h < 16; ++h) {
        require_eq(ids[h], want_first[static_cast<std::size_t>(h)], "ngram id row 0");
        require_eq(ids[16 + h], want_second[static_cast<std::size_t>(h)], "ngram id row 1");
        require_eq(ids[32 + h], want_third[static_cast<std::size_t>(h)], "ngram id row 2");
        require(ids[h] < params.total_rows, "ngram id in range");
    }

    // End-to-end: map the 11.5 GB file and gather real rows through PleStore.
    require(file.mapped() != nullptr, "MapViewOfFile(shard2)");
    qwr::io::PleStore store(file, &metadata);
    require(store.mapped(), "PleStore mapped");
    require_eq(store.table_bytes(), 11520258048ull, "PleStore table bytes");
    std::vector<std::uint8_t> staging(3 * qwr::io::kNgramHeads * qwr::io::kNgramRowBytes);
    const std::int32_t gather_tokens[3] = {100, 200, 300};
    store.gather_tokens(gather_tokens, 3, qwr::io::NgramHistory::start(params.eos),
                        staging.data());
    std::size_t nonzero = 0;
    for (std::uint8_t byte : staging) { nonzero += byte != 0 ? 1 : 0; }
    require(nonzero > 0, "gathered engram rows are non-zero");
    require_eq(store.lookups(), 48ull, "ple lookup counter");
}

void test_dflash(const std::filesystem::path& path) {
    std::cout << "[dflash2] " << path.filename().string() << '\n';
    const auto file = qwr::io::GgufFile::open(path);
    require_eq(file.tensors().size(), std::size_t{81}, "tensor count");
    require_eq(file.data_offset(), 10951712ull, "data offset");
    require_eq(file.data_bytes(), 420172800ull, "data bytes");
    require_eq(file.file_size(), 431124512ull, "file size");
    require_eq(file.data_offset() + file.data_bytes(), file.file_size(), "data end == EOF");

    require_eq(file.get_str("general.architecture"), std::string("dflash"), "architecture");
    require_eq(file.get_i("dflash.block_count", -1), 5, "block_count");
    require_eq(file.get_i("dflash.block_size", -1), 8, "block size");
    require_eq(file.get_i("dflash.embedding_length", -1), 2048, "embedding length");
    require_eq(file.get_i("dflash.feed_forward_length", -1), 6144, "ff length");
    require_eq(file.get_i("dflash.attention.sliding_window", -1), 2048, "sliding window");
    require_eq(file.get_i("dflash.selector_rank", -1), 256, "selector rank");
    require_eq(file.get_i("dflash.selector_top_k", -1), 16, "selector top-k");
    require(file.get_iarr("dflash.target_layers") ==
                std::vector<std::int64_t>{20, 24, 28, 32, 36},
            "target layers");
    const auto* selector = file.find("selector_predecessor.weight");
    require(selector != nullptr, "selector_predecessor exists");
    if (selector != nullptr) {
        require(selector->type == qwr::io::GgmlType::Q8_0, "selector_predecessor is Q8_0");
        require_eq(selector->ne[1], 248320ull, "selector vocab rows");
    }
}

void test_split_directory(const std::filesystem::path& shard1) {
    std::cout << "[GgufSet] " << shard1.parent_path().filename().string() << '\n';
    const auto set = qwr::io::GgufSet::open_dir(shard1.parent_path(), "");
    require_eq(set.size(), std::size_t{1}, "set shard count");
    require_eq(set.all().size(), std::size_t{911}, "set tensor count");
    int shard = -1;
    const auto* output = set.find_with_shard("output.weight", &shard);
    require(output != nullptr, "set finds output.weight");
    require_eq(shard, 0, "set output shard");
    if (output != nullptr) { require(set.data(*output) != nullptr, "set data pointer"); }
    require_eq(set.total_data_bytes(), 11612253696ull, "set total bytes");

    // Unknown tensor must be a clean nullptr.
    require(set.find("nope.weight") == nullptr, "missing tensor returns nullptr");
}

// The SPEED-DIET pair is a genuine 2-file split (911 + 1 tensors) and exercises Q2_K/Q4_0. It is
// optional on this box but a valuable check of multi-shard ordering and data().
void test_split_pair_if_present(const std::filesystem::path& models) {
    const auto dir = models / "SPEED-DIET-Q4";
    if (!std::filesystem::exists(dir / "Qwen4-35B-A3B-SPEED-DIET-Q4-00002-of-00002.gguf")) {
        std::cout << "[split pair] skipped (SPEED-DIET-Q4 not present)\n";
        return;
    }
    std::cout << "[split pair] SPEED-DIET-Q4\n";
    const auto set = qwr::io::GgufSet::open_dir(dir, "");
    require_eq(set.size(), std::size_t{2}, "pair shard count");
    require_eq(set.shard(0).split_no(), 0, "pair shard 0 split.no");
    require_eq(set.shard(1).split_no(), 1, "pair shard 1 split.no");
    require_eq(set.all().size(), std::size_t{912}, "pair tensor count");
    require_eq(set.total_data_bytes(), 22815972864ull, "pair total data bytes");

    const auto* engram = set.find("per_layer_token_embd.weight");
    require(engram != nullptr, "pair finds engram");
    if (engram != nullptr) {
        require_eq(engram->shard, 1, "pair engram shard index");
        require(set.data(*engram) != nullptr, "pair engram data pointer");
    }
    const auto* q2k = set.find("blk.40.ffn_gate_exps.weight");
    require(q2k != nullptr, "pair finds Q2_K experts");
    if (q2k != nullptr) {
        require(q2k->type == qwr::io::GgmlType::Q2_K, "pair experts are Q2_K");
        require_eq(qwr::io::type_traits(qwr::io::GgmlType::Q2_K).bytes, 84u, "Q2_K block bytes");
        require_eq(qwr::io::type_traits(qwr::io::GgmlType::Q4_0).block, 32u, "Q4_0 block");
    }
}

} // namespace

int main() {
    std::cout << "[test_gguf] models=" << models_dir().string() << '\n';
    Paths paths;
    if (!resolve(paths)) {
        std::cout << "SKIP: model assets not present (TEST PASSES VACUOUSLY; run on the box with "
                     "models/qwen4_true)\n";
        return 0;
    }
    try {
        test_shard1(paths.shard1);
        test_shard2(paths.shard2, paths.shard1);
        test_dflash(paths.dflash);
        test_split_directory(paths.shard1);
        test_split_pair_if_present(models_dir());
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << "FAIL: " << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
