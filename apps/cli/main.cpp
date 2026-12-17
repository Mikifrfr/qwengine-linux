// qwengine-linux CLI: version and GGUF asset self-test helper.
//
// Gate G0: `qwengine-linux --version` must run before any kernel or engine exists.
// Gate G1: `qwengine-linux --selftest-gguf` parses the three real assets and asserts the exact
//          tensor counts and byte sums from Q4 blueprint §0.2.
//
// QR6 replaces the generation path (and adds --prompt/--stats) once runtime.cpp/engine.cpp land;
// the option surface here is deliberately forward-compatible.
#include "io/gguf.h"
#include "io/ple_store.h"
#include "qwr/version.h"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::int64_t kShard1Tensors   = 911;
constexpr std::int64_t kShard1DataBytes = 11612253696LL;
constexpr std::int64_t kShard1DataOff   = 11006560;
constexpr std::int64_t kOutputBytes     = 349634560;
constexpr std::int64_t kTokenEmbdBytes  = 286064640;
constexpr std::int64_t kPleRows         = 160003584;
constexpr std::int64_t kPleBytes        = 11520258048LL;
constexpr std::int64_t kDflashTensors   = 81;

struct Paths {
    std::filesystem::path shard1;
    std::filesystem::path ple;
    std::filesystem::path dflash;
};

Paths default_paths(const std::filesystem::path& models) {
    return Paths{
        .shard1 = models / "RDNA3-WMMA-IQ2" / "Qwen4-35B-A3B-RDNA3-WMMA-IQ2-00001-of-00002.gguf",
        .ple    = models / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
        .dflash = models / "dflash2" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf",
    };
}

void print_usage(const char* argv0) {
    std::cout << "usage: " << argv0 << " [--version] [--selftest-gguf] [--models DIR]"
              << " [--gguf FILE] [--ple FILE] [--dflash FILE]\n"
              << "\nWave 1 stub: the GGUF loader, tokenizer and HTTP protocol are live; the HIP\n"
              << "engine arrives with QR2..QR6.\n"
              << "  --version          print version and exit\n"
              << "  --selftest-gguf    parse shard 1, the PLE engram and dflash2, verify byte sums\n"
              << "  --models DIR       model root (default " << QWR_MODELS_DIR << ")\n";
}

bool expect(const char* what, std::int64_t got, std::int64_t want) {
    if (got == want) { return true; }
    std::cerr << "FAIL: " << what << " = " << got << ", expected " << want << '\n';
    return false;
}

int selftest_gguf(const Paths& paths) {
    bool ok = true;
    std::cout << "[selftest-gguf]\n";

    for (const auto& [label, path] : {std::pair{"shard1", paths.shard1},
                                      std::pair{"ple", paths.ple},
                                      std::pair{"dflash", paths.dflash}}) {
        if (!std::filesystem::exists(path)) {
            std::cerr << "FAIL: missing " << label << " file: " << path.string() << '\n';
            return 1;
        }
    }

    {
        const auto file = qwr::io::GgufFile::open(paths.shard1);
        std::cout << "shard1: version=" << file.version() << " tensors=" << file.tensors().size()
                  << " data_offset=" << file.data_offset()
                  << " data_bytes=" << file.data_bytes() << " file=" << file.file_size() << '\n';
        ok &= expect("shard1 tensors", static_cast<std::int64_t>(file.tensors().size()),
                     kShard1Tensors);
        ok &= expect("shard1 data offset", static_cast<std::int64_t>(file.data_offset()),
                     kShard1DataOff);
        ok &= expect("shard1 data bytes", static_cast<std::int64_t>(file.data_bytes()),
                     kShard1DataBytes);
        const auto* output = file.find("output.weight");
        const auto* embd   = file.find("token_embd.weight");
        if (output == nullptr || embd == nullptr) {
            std::cerr << "FAIL: output.weight or token_embd.weight missing\n";
            ok = false;
        } else {
            std::cout << "  output.weight     " << qwr::io::type_name(output->type) << " ["
                      << output->ne[0] << ',' << output->ne[1] << "] " << output->bytes << " B\n";
            std::cout << "  token_embd.weight " << qwr::io::type_name(embd->type) << " ["
                      << embd->ne[0] << ',' << embd->ne[1] << "] " << embd->bytes << " B\n";
            ok &= expect("output.weight bytes", static_cast<std::int64_t>(output->bytes),
                         kOutputBytes);
            ok &= expect("token_embd.weight bytes", static_cast<std::int64_t>(embd->bytes),
                         kTokenEmbdBytes);
            ok &= expect("data end == file size",
                         static_cast<std::int64_t>(file.data_offset() + file.data_bytes()),
                         static_cast<std::int64_t>(file.file_size()));
        }
        std::cout << "  architecture=" << file.get_str("general.architecture", "?")
                  << " blocks=" << file.get_i("qwen4exp.block_count", -1)
                  << " experts=" << file.get_i("qwen4exp.expert_count", -1) << '\n';
        ok &= expect("qwen4exp.block_count", file.get_i("qwen4exp.block_count", -1), 41);
        ok &= expect("qwen4exp.expert_count", file.get_i("qwen4exp.expert_count", -1), 256);
    }

    {
        const auto metadata = qwr::io::GgufFile::open(paths.shard1);
        const auto file = qwr::io::GgufFile::open(paths.ple);
        const auto* tensor = file.find("per_layer_token_embd.weight");
        if (tensor == nullptr) {
            std::cerr << "FAIL: per_layer_token_embd.weight missing from the engram shard\n";
            ok = false;
        } else {
            std::cout << "ple: tensors=" << file.tensors().size() << " rows=" << tensor->ne[1]
                      << " bytes=" << tensor->bytes << " data_offset=" << file.data_offset()
                      << '\n';
            ok &= expect("engram tensors", static_cast<std::int64_t>(file.tensors().size()), 1);
            ok &= expect("engram rows", static_cast<std::int64_t>(tensor->ne[1]), kPleRows);
            ok &= expect("engram bytes", static_cast<std::int64_t>(tensor->bytes), kPleBytes);
        }
        const auto params = tensor != nullptr
                                ? qwr::io::PleParams::from_gguf(metadata, *tensor)
                                : qwr::io::PleParams{};
        std::cout << "  ple row_bytes=" << params.row_bytes << " eos=" << params.eos
                  << " head0=[" << params.head_offsets[0] << ',' << params.head_sizes[0] << "]\n";
    }

    {
        const auto file = qwr::io::GgufFile::open(paths.dflash);
        std::cout << "dflash: version=" << file.version() << " tensors=" << file.tensors().size()
                  << " data_offset=" << file.data_offset() << " data_bytes=" << file.data_bytes()
                  << '\n';
        ok &= expect("dflash tensors", static_cast<std::int64_t>(file.tensors().size()),
                     kDflashTensors);
        ok &= expect("dflash block_count", file.get_i("dflash.block_count", -1), 5);
        ok &= expect("dflash selector_rank", file.get_i("dflash.selector_rank", -1), 256);
        ok &= expect("dflash selector_top_k", file.get_i("dflash.selector_top_k", -1), 16);
        ok &= expect("dflash data end == file size",
                     static_cast<std::int64_t>(file.data_offset() + file.data_bytes()),
                     static_cast<std::int64_t>(file.file_size()));
    }

    std::cout << (ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    Paths paths = default_paths(QWR_MODELS_DIR);
    bool want_version = false;
    bool want_selftest = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--version" || arg == "-V") {
            want_version = true;
        } else if (arg == "--selftest-gguf") {
            want_selftest = true;
        } else if (arg == "--models") {
            paths = default_paths(value("--models"));
        } else if (arg == "--gguf") {
            paths.shard1 = value("--gguf");
        } else if (arg == "--ple") {
            paths.ple = value("--ple");
        } else if (arg == "--dflash") {
            paths.dflash = value("--dflash");
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "error: unknown argument: " << arg << '\n';
            print_usage(argv[0]);
            return 1;
        }
    }

    if (want_version) {
        std::cout << QWR_PRODUCT_NAME << ' ' << QWR_VERSION_STRING << " (HIP " << QWR_TARGET_ARCH
                  << ", GGUF, Linux)\n";
        if (!want_selftest) { return 0; }
    }
    if (want_selftest) {
        try {
            return selftest_gguf(paths);
        } catch (const std::exception& error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
    print_usage(argv[0]);
    return 0;
}
