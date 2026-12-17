// Host unit tests for the Qwen4 text frontend (chat template, tokenizer, reasoning/tool-call
// output session) and the shared CLI/engine option parsing.
//
// Ported from ext/qwengine/tests/test_text_and_spec.cpp. The speculation-controller section is
// compiled only once QR6 lands src/engine/speculation.h (tests/CMakeLists sets
// QWR_TEST_SPECULATION when the source exists).
#include "qwr/types.h"
#include "serve/cli_common.h"
#include "text/frontend.h"
#include "text/output_session.h"

#if defined(QWR_TEST_SPECULATION)
#    include "engine/speculation.h"
#endif

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwr;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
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

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions options;
    const char* argv[] = {"--gguf",         "C:/models/shard1.gguf",
                          "--ple",          "C:/models/shard2.gguf",
                          "--ctx",          "8192",
                          "--prefill-chunk", "512",
                          "--kv",           "q4_0",
                          "--cold-kv",      "auto"};
    int i = 0;
    while (i < 12) {
        const std::string_view arg = argv[i++];
        const serve::RequireValue value = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, value, options), "parse_engine_flag");
    }
    serve::validate_engine_options(options);
    require(options.gguf_path == "C:/models/shard1.gguf", "parsed --gguf");
    require(options.ple_path == "C:/models/shard2.gguf", "parsed --ple");
    require(options.prefill_chunk == 512, "parsed --prefill-chunk");
    require(options.max_context == 8192, "parsed --ctx");
    require(options.kv_cache == KvCacheStorage::Q4_0, "parsed --kv q4_0");
    require(options.cold_kv == -1, "parsed --cold-kv auto");
    require(kv_cache_storage_name(KvCacheStorage::Q4_0) == "q4_0", "kv storage name");

    // EngineOptions must reject an empty model source and a bad chunk size.
    bool rejected = false;
    try {
        EngineOptions empty;
        serve::validate_engine_options(empty);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "empty EngineOptions rejected");
    rejected = false;
    try {
        EngineOptions bad;
        bad.gguf_path    = "x.gguf";
        bad.prefill_chunk = 3;
        serve::validate_engine_options(bad);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "odd prefill chunk rejected");

    // Sampling flags.
    SamplingOverrides overrides;
    const char* sample_argv[] = {"--temperature", "0.7", "--top-k", "20", "--seed", "42"};
    i = 0;
    while (i < 6) {
        const std::string_view arg = sample_argv[i++];
        const serve::RequireValue value = [&](const char*) { return sample_argv[i++]; };
        require(serve::parse_sampling_flag(arg, value, overrides), "parse_sampling_flag");
    }
    require(overrides.temperature.has_value() && std::abs(*overrides.temperature - 0.7F) < 1e-6F,
            "sampling temperature");
    require(overrides.top_k == 20, "sampling top_k");
    require(overrides.seed == 42, "sampling seed");

    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_step_abi() {
    static_assert(sizeof(StepIn) % 16 == 0);
    static_assert(sizeof(StepOut) % 16 == 0);
    static_assert(kMaxStepTokens == 16);
    StepIn in;
    in.tokens[0] = 42;
    in.k         = 2;
    in.length    = 3;
    StepOut out;
    out.accepted = 2;
    require(in.tokens[0] == 42 && out.accepted == 2, "step ABI usable");
    require(kv_format_from_storage(KvCacheStorage::Q4_0) == KvFormat::Q4_0, "kv format map");
    require(kv_storage_from_format(KvFormat::K8V8) == KvCacheStorage::K8V8, "kv storage map");
    std::cout << "  step ABI ok\n";
}

void test_qwen4_frontend_if_present() {
    // The GGUF carries the tokenizer, but the ported Frontend consumes a tokenizer.json pack.
    // When no pack is present this section is skipped (the engine loader will publish one).
    const std::filesystem::path tok_dir = models_dir() / "tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (no tokenizer.json in " << tok_dir.string()
                  << ")\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

#if defined(QWR_TEST_SPECULATION)
void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 16);
    static_assert(engine::SpeculationController::kMaxDflashDrafts == 14);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 16, "speculation width within 1..16");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    std::cout << "  speculation_controller ok\n";
}
#endif

} // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    try {
        test_reasoning_effort_and_cli();
        test_step_abi();
#if defined(QWR_TEST_SPECULATION)
        test_speculation_controller();
#endif
        test_qwen4_frontend_if_present();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
