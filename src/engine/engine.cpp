// qwr::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events to the caller's OutputSink on the caller thread.
#include "qwr/engine.h"

#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <hip/hip_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace qwr {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}
std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
// The per-position histogram must cover every model draft position (14 for two DFlash blocks),
// not just the prompt-lookup span, or positions 7..14 are never reported.
constexpr int kMaxPositionStats =
    std::max(kMaxLookupDrafts, engine::SpeculationController::kMaxDflashDrafts);

// The exact stochastic verifier (src/kernels/head/speculative_round.cu, exact mode) and its
// StepRunner dispatch are compiled into every engine build of this tree. Publish that capability
// once at startup; the QWR_SPEC_SAMPLED env gate (SampledSpecConfig::enabled) still decides per
// request whether it may arm. A narrower build can override the probe with set_sampled_verify_probe.
engine::SampledVerifyCapability exact_sampled_verify_probe() {
    return engine::SampledVerifyCapability{
        true, true, engine::SpeculationController::kMaxWidth,
        engine::SpeculationController::kMaxModelDrafts, engine::kSampledSupportDefault};
}

std::string_view trim_ascii(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
        text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
        text.remove_suffix(1);
    return text;
}

bool parse_float_strict(std::string_view text, float& out) {
    const std::string tmp(text);
    char* end = nullptr;
    const float value = std::strtof(tmp.c_str(), &end);
    if (end == tmp.c_str() || *end != '\0' || !std::isfinite(value)) return false;
    out = value;
    return true;
}

bool parse_long_strict(std::string_view text, long& out) {
    const std::string tmp(text);
    char* end = nullptr;
    const long value = std::strtol(tmp.c_str(), &end, 10);
    if (end == tmp.c_str() || *end != '\0') return false;
    out = value;
    return true;
}

// QWR_W18_LOOP_MODES is the process-local allowlist: semicolon-separated immutable mode specs,
// each starting from the baseline constructor values and overriding temp/vocab/topk/pair.
std::vector<model::StepLoopMode> parse_loop_modes(std::string_view text,
                                                  const model::StepLoopMode& base) {
    std::vector<model::StepLoopMode> modes;
    if (trim_ascii(text).empty()) {
        throw StartupError("QWR_W18_LOOP=1 requires a non-empty QWR_W18_LOOP_MODES allowlist");
    }
    std::size_t start = 0;
    for (;;) {
        const std::size_t semi = text.find(';', start);
        const std::string_view segment =
            trim_ascii(text.substr(start, semi == std::string_view::npos ? std::string_view::npos
                                                                         : semi - start));
        if (segment.empty()) {
            if (semi == std::string_view::npos && start == text.size()) break;
            throw StartupError("QWR_W18_LOOP_MODES contains an empty mode entry");
        }
        if (modes.size() >= model::StepRunner::kMaxLoopModes) {
            throw StartupError("QWR_W18_LOOP_MODES allows at most " +
                               std::to_string(model::StepRunner::kMaxLoopModes) + " modes");
        }
        model::StepLoopMode mode = base;
        bool seen_temp = false, seen_vocab = false, seen_topk = false, seen_pair = false;
        std::size_t pos = 0;
        for (;;) {
            const std::size_t comma = segment.find(',', pos);
            const std::string_view token = trim_ascii(
                segment.substr(pos, comma == std::string_view::npos ? std::string_view::npos
                                                                    : comma - pos));
            if (token.empty()) {
                throw StartupError("QWR_W18_LOOP_MODES has an empty key=value token");
            }
            const std::size_t eq = token.find('=');
            if (eq == std::string_view::npos || eq == 0 || eq + 1 >= token.size()) {
                throw StartupError(std::string("QWR_W18_LOOP_MODES token must be key=value: ") +
                                   std::string(token));
            }
            const std::string_view key = trim_ascii(token.substr(0, eq));
            const std::string_view val = trim_ascii(token.substr(eq + 1));
            if (key == "temp") {
                if (seen_temp) throw StartupError("QWR_W18_LOOP_MODES duplicate temp");
                float v = 0.0f;
                if (!parse_float_strict(val, v))
                    throw StartupError("QWR_W18_LOOP_MODES invalid temp: " + std::string(val));
                mode.draft_temp = v;
                seen_temp = true;
            } else if (key == "vocab") {
                if (seen_vocab) throw StartupError("QWR_W18_LOOP_MODES duplicate vocab");
                long v = 0;
                if (!parse_long_strict(val, v) || v < 0 || v > std::numeric_limits<int>::max())
                    throw StartupError("QWR_W18_LOOP_MODES invalid vocab: " + std::string(val));
                mode.draft_vocab = static_cast<std::int32_t>(v);
                seen_vocab = true;
            } else if (key == "topk") {
                if (seen_topk) throw StartupError("QWR_W18_LOOP_MODES duplicate topk");
                long v = 0;
                if (!parse_long_strict(val, v) || v < 1 || v > 20)
                    throw StartupError("QWR_W18_LOOP_MODES invalid topk: " + std::string(val));
                mode.draft_topk = static_cast<std::int32_t>(v);
                seen_topk = true;
            } else if (key == "pair") {
                if (seen_pair) throw StartupError("QWR_W18_LOOP_MODES duplicate pair");
                if (val != "0" && val != "1")
                    throw StartupError("QWR_W18_LOOP_MODES pair must be 0 or 1");
                mode.pair_root = val == "1";
                seen_pair = true;
            } else {
                throw StartupError("QWR_W18_LOOP_MODES unknown key: " + std::string(key));
            }
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }
        modes.push_back(mode);
        if (semi == std::string_view::npos) break;
        start = semi + 1;
    }
    return modes;
}

std::filesystem::path validate_loop_control_path(const char* raw) {
    if (raw == nullptr || *raw == '\0') {
        throw StartupError("QWR_W18_LOOP=1 requires QWR_W18_LOOP_FILE");
    }
    const std::filesystem::path path(raw);
    const std::string text = path.string();
    // Private local file only: absolute, no UNC/network or Windows device path prefix.
    if (!path.is_absolute() || text.rfind("\\\\", 0) == 0 || text.rfind("//", 0) == 0) {
        throw StartupError("QWR_W18_LOOP_FILE must be an absolute local file path");
    }
    return path;
}

std::optional<int> read_loop_control_mode(const std::filesystem::path& path, int mode_count,
                                          std::string& error) {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(path, ec);
    if (ec) {
        error = "cannot stat control file: " + ec.message();
        return std::nullopt;
    }
    if (st.type() == std::filesystem::file_type::not_found) {
        error = "control file missing";
        return std::nullopt;
    }
    if (std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) {
        error = "control file is not a regular local file";
        return std::nullopt;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open control file";
        return std::nullopt;
    }
    std::array<char, 65> buf{};
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = in.gcount();
    if (in.bad()) {
        error = "cannot read control file";
        return std::nullopt;
    }
    if (n <= 0) {
        error = "control file is empty";
        return std::nullopt;
    }
    if (n >= static_cast<std::streamsize>(buf.size())) {
        error = "control file is too large";
        return std::nullopt;
    }
    std::string_view text = trim_ascii(std::string_view(buf.data(), std::size_t(n)));
    if (text.rfind("mode", 0) == 0) {
        text = trim_ascii(text.substr(4));
        if (text.empty() || text.front() != '=') {
            error = "control file must contain N or mode=N";
            return std::nullopt;
        }
        text = trim_ascii(text.substr(1));
    }
    if (text.empty()) {
        error = "control file mode is empty";
        return std::nullopt;
    }
    long id = 0;
    for (const char c : text) {
        if (c < '0' || c > '9' || id > 1000000) {
            error = "control file must contain only a decimal mode id";
            return std::nullopt;
        }
        id = id * 10 + (c - '0');
    }
    if (id < 0 || id >= mode_count) {
        error = "control file mode " + std::to_string(id) + " is not in the allowlist";
        return std::nullopt;
    }
    return static_cast<int>(id);
}

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None: return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp: return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash: return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup: return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto: return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const EngineOptions& o) {
    std::filesystem::path dir = o.model_dir;
    if (dir.empty()) dir = o.exl3_path;
    if (dir.empty()) {
        dir = o.gguf_path;
        if (std::filesystem::is_regular_file(dir)) dir = dir.parent_path();
    }
    if (std::filesystem::exists(dir / "tokenizer-compat" / "tokenizer.json")) {
        return dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(dir / "tokenizer" / "tokenizer.json")) return dir / "tokenizer";
    return dir;
}

}  // namespace

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }
    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }
    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }
    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}
const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}
PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    void run(std::promise<void>* ready);
    void start_runtime();
    void apply_loop_control();
    void process(RequestState& request);
    void publish_stats();

    std::thread worker_;
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    text::PromptLookup lookup_;
    std::vector<std::int32_t> seq_;
    // QWR_SPEC_SAMPLED=1 opts DFlash/MTP drafting in at temperature > 0, but only when the exact
    // sampled-verify capability probe reports a compiled+enabled verifier. Off = master.
    engine::SampledSpecConfig sampled_spec_ = engine::SampledSpecConfig::from_env();
    bool sampled_spec_warned_ = false;
    bool dflash_active_       = false;
    bool mtp_active_          = false;
    bool loop_enabled_        = false;
    std::filesystem::path loop_control_path_;
    std::size_t loop_mode_count_ = 1;
    int active_loop_mode_        = 0;
    std::string last_loop_error_;
    engine::SpeculationMode proposal_mode_ = engine::SpeculationMode::Auto;
    int proposal_max_mtp_                  = 0;
    int proposal_max_lookup_               = 0;
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.gguf_path.empty() && options.model_dir.empty() &&
              options.exl3_path.empty()) {
              throw std::invalid_argument("EngineOptions.gguf_path/exl3_path is empty");
          }
          try {
              return text::Frontend::load(resolve_tokenizer_dir(options),
                                          text::FrontendOptions{options.chat_template_path,
                                                                options.max_context});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (hipSetDevice(options.device) != hipSuccess) {
        throw StartupError("cannot select HIP device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    hipMemGetInfo(&free_before, &total);

    const bool want_dflash = options.speculative.backend == SpeculativeBackend::Auto ||
                             options.speculative.backend == SpeculativeBackend::DFlash;
    static const bool mtp_env = [] {
        const char* v = std::getenv("QWR_MTP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (options.speculative.backend == SpeculativeBackend::Mtp && !mtp_env) {
        throw StartupError("MTP drafting is not enabled in this build; set QWR_MTP=1");
    }
    if (mtp_env && options.speculative.backend == SpeculativeBackend::DFlash) {
        throw StartupError("QWR_MTP=1 conflicts with --spec dflash");
    }
    const bool mtp_backend = options.speculative.backend == SpeculativeBackend::Mtp ||
                             options.speculative.backend == SpeculativeBackend::Auto;
    // --spec mtp always opts in; --spec auto only when no DFlash2 drafter is configured. The
    // checkpoint loader validates the actual mtp.* tensors.
    const bool mtp = mtp_env && mtp_backend && !options.exl3_path.empty() &&
                     (options.speculative.backend == SpeculativeBackend::Mtp ||
                      options.dflash_path.empty());
    if (options.speculative.backend == SpeculativeBackend::Mtp && !mtp) {
        throw StartupError("--spec mtp requires QWR_MTP=1 and an EXL3 checkpoint (--exl3)");
    }
    const bool dflash = !mtp && want_dflash && !options.dflash_path.empty();

    model::RuntimeOptions ro;
    ro.gguf_path     = options.gguf_path.empty() ? options.model_dir : options.gguf_path;
    ro.ple_path      = options.ple_path;
    ro.dflash_path   = dflash ? options.dflash_path : std::filesystem::path{};
    ro.exl3_path     = options.exl3_path;
    ro.mtp           = mtp;
    ro.max_context   = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk = static_cast<std::int32_t>(options.prefill_chunk);
    ro.logit_rows    = 16;
    ro.read_threads  = options.read_threads;
    switch (options.kv_cache) {
    case KvCacheStorage::Q4_0: ro.kv = KvFormat::Q4_0; break;
    case KvCacheStorage::K8V8: ro.kv = KvFormat::K8V8; break;
    case KvCacheStorage::K8V4: ro.kv = KvFormat::K8V4; break;
    case KvCacheStorage::BF16: ro.kv = KvFormat::BF16; break;
    }
    ro.kv_hot_tokens = options.kv_hot_tokens;
    ro.cold_kv       = options.cold_kv;

    rt_     = std::make_unique<model::ModelRuntime>(ro);
    runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_hip_graph, mtp,
                                                  /*logit_diagnostics=*/false, dflash);
    {
        const char* loop_env = std::getenv("QWR_W18_LOOP");
        const bool want_loop = loop_env != nullptr && *loop_env != '\0' && std::atoi(loop_env) != 0;
        if (want_loop) {
            loop_control_path_ = validate_loop_control_path(std::getenv("QWR_W18_LOOP_FILE"));
            const char* modes_env = std::getenv("QWR_W18_LOOP_MODES");
            if (modes_env == nullptr) {
                throw StartupError("QWR_W18_LOOP=1 requires QWR_W18_LOOP_MODES");
            }
            const auto modes = parse_loop_modes(modes_env, runner_->current_loop_mode());
            runner_->configure_loop_modes(modes);
            loop_mode_count_ = modes.size();
            active_loop_mode_ = 0;
            loop_enabled_ = true;
            spdlog::info("[w18.loop] enabled modes={} control={}", modes.size(),
                         loop_control_path_.string());
        }
    }
    // Publish the exact sampled-verify capability before the first request is prepared. DFlash
    // keeps its QWR_SPEC_SAMPLED gate; MTP is opted in by QWR_MTP and must verify drafts exactly
    // at temperature > 0 so its emitted marginal stays the target p.
    engine::set_sampled_verify_probe(&exact_sampled_verify_probe);
    dflash_active_ = dflash;
    mtp_active_    = mtp;
    if (mtp) sampled_spec_.enabled = true;
    runner_->warmup_graphs();
    const int source_cap = mtp ? runner_->mtp_k()
                               : dflash ? runner_->dflash_slots()
                                        : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts, source_cap));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    proposal_mode_ = mtp ? engine::SpeculationMode::Mtp
                         : (dflash ? engine::SpeculationMode::DFlash
                                   : to_mode(options.speculative.backend));
    proposal_max_mtp_    = max_mtp;
    proposal_max_lookup_ = max_look;
    controller_ = std::make_unique<engine::SpeculationController>(
        proposal_mode_, proposal_max_mtp_, proposal_max_lookup_);
    sessions_ = std::make_unique<engine::SessionStore>(options.snapshots);

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.gguf_path.empty() ? options.model_dir : options.gguf_path;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   = rt_->weights().vram_bytes() + rt_->dflash_weights().vram_bytes();
    memory.expert_weight_bytes  = 0;
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = 0;    memory.ple_table_bytes      = rt_->ple_table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = options.snapshots;
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();
    for (;;) {
        std::shared_ptr<RequestState> request;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
            request = std::move(queue.front());
            queue.pop_front();
            active  = true;
            current = request;
        }
        try {
            if (loop_enabled_) apply_loop_control();
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        publish_stats();
        std::lock_guard lock(mu);
        active = false;
        current.reset();
    }
    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    runner_.reset();
    rt_.reset();
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? double(local_.mtp_accepted_tokens) / double(local_.mtp_rounds) : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? double(local_.lookup_accepted_tokens) / double(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = sessions_->occupied();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + sessions_->pinned_bytes();
}

void Engine::Impl::apply_loop_control() {
    std::string error;
    const auto selected =
        read_loop_control_mode(loop_control_path_, static_cast<int>(loop_mode_count_), error);
    if (!selected) {
        if (error != last_loop_error_) {
            last_loop_error_ = error;
            spdlog::warn("[w18.loop] keeping mode {}: {}", active_loop_mode_, error);
        }
        return;
    }
    last_loop_error_.clear();
    const int next = *selected;
    const bool slot_changed = runner_->activate_loop_mode(std::size_t(next));
    if (!slot_changed && next == active_loop_mode_) return;
    // Boundary-only state/cache reset: no proposal history, controller telemetry or prefix
    // snapshots cross between immutable modes. Graph capture for the new bank happens here,
    // before process() starts its request/decode timestamps.
    rt_->reset_sequence();
    sessions_->clear();
    seq_.clear();
    lookup_ = text::PromptLookup{};
    controller_ = std::make_unique<engine::SpeculationController>(
        proposal_mode_, proposal_max_mtp_, proposal_max_lookup_);
    runner_->warmup_graphs();
    active_loop_mode_ = next;
    const model::StepLoopMode mode = runner_->current_loop_mode();
    spdlog::info("[w18.loop] active mode={} temp={:.3f} vocab={} topk={} pair={}", next,
                 double(mode.draft_temp), mode.draft_vocab, mode.draft_topk,
                 mode.pair_root ? 1 : 0);
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested = rq.options.execution.requested_output_tokens;
    const auto room               = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective = std::min(requested, room);
    const FinishReason limit_reason = requested <= room ? FinishReason::OutputLimit
                                                        : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    // Exact sampled speculation keeps one SamplingConfig for the drafter and the target pass. With
    // QWR_SPEC_SAMPLED=1 resolve the support width once here (default 20) so both sides truncate
    // identically; the default/off and temp=0 paths leave the request values untouched and do not
    // even query the capability probe.
    engine::SampledVerifyCapability sampled_caps{};
    engine::SampledSpecDecision sampled_support{};
    const bool sampled_spec_request = sampled_spec_.enabled && sampling.temperature > 0.0f &&
                                      (dflash_active_ || mtp_active_);
    if (sampled_spec_request) {
        sampled_caps = engine::sampled_verify_capability();
        sampled_support = engine::evaluate_sampled_spec(sampled_spec_, sampled_caps,
                                                        sampling.temperature, sampling.top_k);
    }
    const bool sampled_spec_active = sampled_support.active;
    if (sampled_spec_active) sampling.top_k = sampled_support.top_k;
    runner_->set_sampling(sampling);
    if (sampled_spec_request && !sampled_spec_active && !sampled_spec_warned_) {
        sampled_spec_warned_ = true;
        spdlog::warn("{} is inert ({}); drafting stays disabled at temperature > 0",
                     mtp_active_ ? "QWR_MTP=1" : "QWR_SPEC_SAMPLED=1",
                     engine::to_string(sampled_support.status));
    }

    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            const std::size_t lcp = engine::common_prefix(seq_, prompt);
            reused                = sessions_->restore_best(*rt_, lcp, prompt.size());
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    try {
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        // An appended turn diverges before the final chat-template suffix.
        // Keep one extra full-chunk boundary near the tail. SessionStore still
        // checks the actual common prefix (including MTP lookahead), and the
        // runtime consumes the same chunk shapes as a cold prefill.
        static const bool tail_cache = [] {
            const char* v = std::getenv("QWR_ASTRA_TAIL");
            return v && std::atoi(v) != 0;
        }();
        const auto chunk = rt_->options().prefill_chunk;
        const bool cache_tail = tail_cache && rq.prompt.allow_prefix_reuse &&
                                rq.options.execution.allow_prefix_reuse &&
                                n >= engine::kSnapshotInterval && chunk > 0 &&
                                engine::kSnapshotInterval % chunk == 0;
        // Leave at least 32 tokens for the closing template and one-token lookahead.
        const auto tail = cache_tail ? ((n - 32) / chunk) * chunk : -1;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && (position % engine::kSnapshotInterval == 0 || position == tail))
                sessions_->take(*rt_);
            if (tail_cache && n >= 32768 && (position % 8192 == 0 || position == n))
                spdlog::info("[astra.prefill] position={} total={} reused={} seconds={:.3f}",
                             position, n, reused, seconds_between(t_prefill, Clock::now()));
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                         &hooks);
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        sessions_->take(*rt_);

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        int mtp_available = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) controller_->record_step(timed.width, timed.seconds, 0.0);
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(0, std::min({kMaxLookupDrafts,
                                                   static_cast<int>(model_remaining) - 1,
                                                   capacity - pos - 1}));
            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(
                    lookup_.propose(seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p);
            if (sampling.temperature > 0.0f) {
                if (sampled_spec_active) {
                    // Width adaptation uses the per-position acceptance observed on earlier
                    // sampled rounds. Only model drafts (DFlash/MTP, both SpecSource::Mtp) have
                    // an exact q; anything else falls back to the plain path.
                    //
                    // QWR_W12_MEGAMTP: the MTP chain already *is* a native K-step multi-token
                    // prediction, and exact sampled verify licenses every one of its columns, so
                    // offer the whole chain. Without this the adaptive probe had to climb from
                    // K = 1 and the serving path never widened past the warmup width.
                    static const bool megamtp = [] {
                        const char* v = std::getenv("QWR_W12_MEGAMTP");
                        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
                    }();
                    const int megamtp_cap =
                        dflash_active_ ? int(runner_->dflash_slots()) : int(runner_->mtp_k());
                    const int megamtp_k =
                        (megamtp && mtp_available > 0)
                            ? std::min({mtp_available, kmax, megamtp_cap})
                            : 0;
                    // A controller probe (choice.probe) is an explicit cost-model experiment,
                    // including the periodic one-draft probe after an AcceptanceBound fallback.
                    // Do not let the telemetry clamp suppress it, otherwise a stale slow-verify
                    // latency model can never be refreshed once drafting stops.
                    const int telemetry_k =
                        megamtp_k > 0 ? -1
                                      : (choice.source == engine::SpecSource::Mtp
                                             ? (choice.probe
                                                    ? -1
                                                    : controller_->sampled_width(choice.k))
                                             : -1);
                    const engine::SpecSource proposed_source =
                        megamtp_k > 0 ? engine::SpecSource::Mtp : choice.source;
                    const int proposed_k = megamtp_k > 0 ? megamtp_k : choice.k;
                    const engine::SampledSpecDecision gated = engine::evaluate_sampled_spec(
                        sampled_spec_, sampled_caps, sampling.temperature, sampling.top_k,
                        proposed_source, proposed_k, telemetry_k);
                    if (gated.draft) {
                        choice.source = gated.source;
                        choice.k      = gated.k;
                        choice.probe  = false;
                    } else {
                        choice = {engine::SpecSource::None, 0, 0.0, false};
                    }
                } else {
                    // Default / unsupported policy: sampled decoding is exact only on the plain
                    // path, so disable drafting when temperature > 0.
                    choice = {engine::SpecSource::None, 0, 0.0, false};
                }
            }
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            // The runner may expand a re-offered TREE4/TREE6/CHAIN4/CHAIN6 tree to its full
            // verified width (e.g. TREE4: 3 columns from a cached tree even when the controller
            // sent a 2-column prefix). Account the actual verified draft columns, not the
            // requested prefix, so timings.draft_n, acceptance telemetry and the cost model match
            // the round that really ran.
            const int offered = r.verified_drafts > 0 ? r.verified_drafts : choice.k;
            const int width   = 1 + offered;
            ++local_.decode_steps;
            local_.committed_decode_tokens += std::uint64_t(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            // Exact sampled-verify telemetry: the accepted prefix and every offered column are
            // counted, so the per-position survival a_i is visible even when width adaptation
            // changes k between rounds. QWR_SPEC_STATS=1 prints it per request.
            if (sampled_spec_active && choice.source == engine::SpecSource::Mtp) {
                controller_->record_sampled_outcome(offered, r.accepted, sampling.top_k,
                                                    r.draft_confidence, r.draft_entropy);
            }
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(offered, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(offered);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(offered);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, offered, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(offered);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(offered);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(offered);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i)
                ++result.speculative.accepted_per_position[std::size_t(i)];

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        sessions_->take(*rt_);
        if (sampled_spec_.stats) {
            const engine::SampledSpecStats& ss = controller_->sampled_stats();
            if (ss.rounds > 0) {
                std::string positions;
                for (int i = 0; i < engine::kSampledMaxDrafts; ++i) {
                    if (ss.offered_per_position[std::size_t(i)] == 0) continue;
                    positions += " a" + std::to_string(i) + "=" +
                                 std::to_string(ss.acceptance(i));
                }
                spdlog::info(
                    "[spec.sampled] rounds={} top_k={} support={} temp={:.3f} tok/rd={:.3f} "
                    "accept={:.3f} q_top1={:.3f} q_H={:.3f}{}",
                    ss.rounds, ss.top_k, ss.support_width, sampling.temperature,
                    ss.tokens_per_round(), ss.acceptance(), ss.last_draft_confidence,
                    ss.last_draft_entropy, positions);
            }
        }
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids       = std::move(generated);
    result.finish_reason             = decision.finish_reason;
    result.matched_stop_string       = session.matched_stop_string();
    result.tool_calls                = session.take_tool_calls();
    result.tool_call_parse           = session.tool_call_parse_diagnostics();
    result.reasoning_tokens          = session.reasoning_tokens();
    result.thinking                  = session.thinking_stats();
    result.timings.total_seconds     = rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}
    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;
    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;
GenerationHandle::operator bool() const noexcept { return impl_ && !impl_->consumed; }
const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}
GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start: sink->start(event.start); break;
                case Event::Kind::Progress: sink->progress(event.progress); break;
                case Event::Kind::Timing: sink->timing(event.timing); break;
                case Event::Kind::Delta: sink->publish(std::move(event.delta)); break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}
PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}
std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}
std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}
ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline    = pending_deadline != std::chrono::steady_clock::time_point{}
                             ? pending_deadline
                             : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}
GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}
const EngineOptions& Engine::options() const { return impl_->options; }
LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}
MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}
RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    stats.active_request   = impl_->active;
    return stats;
}
bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}
void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwr
