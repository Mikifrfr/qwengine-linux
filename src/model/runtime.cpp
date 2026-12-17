#include "model/runtime.h"

#include "core/device.h"
#include "core/log.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace qwr::model {
namespace {
const char* kShard1Marker = "00001-of-";
const char* kShard2Marker = "00002-of-";

bool name_has(const std::filesystem::path& p, const char* marker) {
    return p.filename().string().find(marker) != std::string::npos;
}

// Finds a sibling file whose name contains `marker`.
std::filesystem::path find_sibling(const std::filesystem::path& near, const char* marker) {
    std::error_code ec;
    const auto dir = near.parent_path();
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return {};
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file()) continue;
        const auto name = e.path().filename().string();
        if (name.find(marker) != std::string::npos && name.size() > 5 &&
            name.substr(name.size() - 5) == ".gguf") {
            return e.path();
        }
    }
    return {};
}

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    QWR_HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t props{};
    QWR_HIP_CHECK(hipGetDeviceProperties(&props, 0));
    if (std::string(props.gcnArchName).rfind("gfx1101", 0) != 0) {
        throw StartupError(std::string("expected gfx1101, got ") + props.gcnArchName);
    }
    QWR_HIP_CHECK(hipStreamCreate(&stream_));
    QWR_HIP_CHECK(hipStreamCreate(&bg_stream_));
    QWR_HIP_CHECK(hipStreamCreate(&aux_stream_));

    const bool exl3_mode = !options_.exl3_path.empty();
    if (options_.mtp && !exl3_mode) {
        throw std::invalid_argument("MTP drafting requires an EXL3 checkpoint with mtp.* tensors");
    }
    if (options_.mtp && !options_.dflash_path.empty()) {
        throw std::invalid_argument("MTP and DFlash2 drafters are mutually exclusive");
    }
    // Allocate every small device buffer BEFORE the 10.8/12.9 GiB weight arena. On this WDDM
    // driver an allocation made after the huge one can land in shared system memory even though
    // hipMemGetInfo still reports free VRAM (measured on the workspace: 8.8 vs 505 GB/s).
    if (!options_.dflash_path.empty()) {
        dflash_file_ = std::make_unique<io::GgufFile>(io::GgufFile::open(options_.dflash_path));
        dflash_weights_ = kernels::DFlashWeights::load(*dflash_file_, stream_);
        dflash_in_draft_vocab_.assign(dims::kVocab, 0);
        dflash_supp_stamp_.assign(dims::kVocab, 0);
        dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
            sizeof(std::int32_t) * (kernels::kDflashMaxSupplement + 4));
    }

    WorkspaceOptions wsopt;
    wsopt.max_tokens = options_.prefill_chunk;
    wsopt.logit_rows = options_.logit_rows;
    wsopt.max_blocks = (options_.max_context + 3) / 4;
    wsopt.has_dflash = has_dflash();
    wsopt.has_exl3   = exl3_mode;
    wsopt.has_mtp    = options_.mtp && exl3_mode;
    const std::size_t ws_bytes = WorkspaceBuffer::device_bytes(wsopt);

    StateOptions sopt;
    sopt.max_context     = options_.max_context;
    sopt.kv_format       = (options_.kv == KvFormat::BF16) ? KvFormat::BF16 : KvFormat::Q4_0;
    sopt.kv_hot_tokens   = options_.kv_hot_tokens;
    sopt.cold_kv         = options_.cold_kv;
    sopt.hadamard        = options_.kv_hadamard;
    sopt.has_dflash      = has_dflash();
    sopt.has_mtp         = options_.mtp && exl3_mode;
    sopt.weights_bytes   = 0;
    sopt.dflash_bytes    = 0;
    sopt.workspace_bytes = ws_bytes;
    state_               = std::make_unique<ModelState>(sopt);
    wsopt.max_blocks     = (state_->capacity() + 3) / 4;
    workspace_           = std::make_unique<WorkspaceBuffer>(wsopt);

    const io::GgufFile* ple_meta = nullptr;
    std::filesystem::path gguf_resolved;
    if (!exl3_mode) {
        std::filesystem::path gguf = options_.gguf_path;
        if (gguf.empty()) gguf = options_.model_dir;
        if (std::filesystem::is_directory(gguf)) {
            std::filesystem::path found;
            for (const auto& e : std::filesystem::directory_iterator(gguf)) {
                if (!e.is_regular_file()) continue;
                const auto name = e.path().filename().string();
                if (name.size() < 5 || name.substr(name.size() - 5) != ".gguf") continue;
                if (name.find(kShard2Marker) != std::string::npos) continue;
                found = e.path();
                if (name.find(kShard1Marker) != std::string::npos) break;
            }
            if (found.empty()) throw StartupError("no shard-1 .gguf found in " + gguf.string());
            gguf = found;
        }
        gguf_resolved = gguf;
        gguf_         = io::GgufSet::open(gguf);
        const auto& meta = gguf_.shard(0);
        if (options_.max_context > int32_t(meta.get_i("qwen4exp.context_length", 1048576))) {
            throw StartupError("max_context exceeds the model context length");
        }

        WeightsOptions wo;
        wo.read_threads = options_.read_threads;
        weights_        = ModelWeights::load(gguf_, stream_, wo);
        ple_meta        = &meta;
    } else {
        Exl3WeightsOptions eo;
        eo.read_threads = options_.read_threads;
        eo.include_mtp  = options_.mtp;
        exl3_weights_   = std::make_unique<Exl3Weights>(
            Exl3Weights::load(options_.exl3_path, stream_, eo));
        mtp_loaded_ = exl3_weights_->mtp().present;
        if (options_.mtp && !mtp_loaded_) {
            throw StartupError("MTP requested but the EXL3 checkpoint has no mtp.* tensors");
        }
        const Exl3ModelMeta& m = exl3_weights_->meta();
        if (m.layers != dims::kLayers || m.hidden != dims::kHidden ||
            m.experts != dims::kExperts || m.top_k != dims::kTopK || m.vocab != dims::kVocab) {
            throw StartupError("EXL3 checkpoint geometry does not match the compiled model dims");
        }
        spdlog::info("EXL3 arena {:.2f} GiB from {}",
                     double(exl3_weights_->arena_bytes()) / double(1ull << 30),
                     options_.exl3_path.string());
    }

    // PLE engram:
    //   GGUF mode: sibling 00002-of- engram shard (or --ple), metadata from shard 1.
    //   EXL3 mode: `ngram_embedding.safetensors` next to the checkpoint (or --ple *.safetensors);
    //              a legacy --ple 00002-of-*.gguf still selects the GGUF IQ4_NL engram.
    std::filesystem::path ple = options_.ple_path;
    if (!exl3_mode) {
        if (ple.empty() && !gguf_resolved.empty()) {
            ple = find_sibling(gguf_resolved, kShard2Marker);
        }
        if (!ple.empty()) {
            ple_file_ = std::make_unique<io::GgufFile>(io::GgufFile::open(ple));
            ple_store_ = std::make_unique<io::PleStore>(*ple_file_, ple_meta, -1);
            ple_store_->start_background_prewarm();
        }
    } else {
        std::filesystem::path ngram_file;
        if (!ple.empty()) {
            if (ple.extension() == ".safetensors") {
                ngram_file = ple;
            } else if (std::filesystem::is_directory(ple)) {
                const auto candidate = ple / "ngram_embedding.safetensors";
                if (std::filesystem::exists(candidate)) ngram_file = candidate;
            }
        } else if (!options_.exl3_path.empty()) {
            const auto candidate = options_.exl3_path / "ngram_embedding.safetensors";
            if (std::filesystem::exists(candidate)) ngram_file = candidate;
        }
        if (!ngram_file.empty()) {
            ple_store_ = std::make_unique<io::PleStore>(ngram_file, -1);
            const std::size_t bias_bytes =
                std::size_t(dims::kPleHeads) * std::size_t(dims::kPleHeadDim) * sizeof(std::uint16_t);
            ple_exl3_bias_ = DeviceBuffer(bias_bytes);
            QWR_HIP_CHECK(hipMemcpy(ple_exl3_bias_.p, ple_store_->exl3_head_bias(), bias_bytes,
                                    hipMemcpyHostToDevice));
            ple_store_->start_background_prewarm();
        } else if (!ple.empty()) {
            std::filesystem::path engram = ple;
            if (!name_has(engram, kShard2Marker)) {
                const auto sibling = find_sibling(engram, kShard2Marker);
                if (sibling.empty()) {
                    throw StartupError(
                        "--ple for EXL3 must be the 00002-of- engram shard or a .safetensors n-gram "
                        "table");
                }
                engram = sibling;
            }
            std::filesystem::path meta_path = options_.gguf_path;
            if (meta_path.empty()) meta_path = find_sibling(engram, kShard1Marker);
            if (meta_path.empty() && !options_.model_dir.empty()) {
                meta_path = find_sibling(options_.model_dir / "x.gguf", kShard1Marker);
            }
            if (meta_path.empty() || !std::filesystem::exists(meta_path)) {
                throw StartupError(
                    "EXL3 PLE needs the GGUF shard-1 metadata (pass --gguf <...00001-of-...gguf>)");
            }
            ple_meta_file_ = std::make_unique<io::GgufFile>(io::GgufFile::open(meta_path));
            ple_file_      = std::make_unique<io::GgufFile>(io::GgufFile::open(engram));
            ple_store_     = std::make_unique<io::PleStore>(*ple_file_, ple_meta_file_.get(), -1);
            ple_store_->start_background_prewarm();
        }
    }

    // GGUF ple_conv1d is F16; QR4's ple_mix takes F32 taps. The EXL3 loader already stores F32.
    if (exl3_mode) {
        if (exl3_weights_->ple().present) ple_conv_f32_ = exl3_weights_->ple().conv.data;
    } else {
        const QWeight& pc = weights_.ple().conv;
        if (pc.data != nullptr) {
            if (pc.type == kernels::GgmlType::F16) {
                ple_conv_ = DeviceBuffer(std::size_t(pc.n) * std::size_t(pc.k) * sizeof(float));
                kernels::dflash_f16_to_f32(pc.data, static_cast<float*>(ple_conv_.p),
                                           pc.n * pc.k, stream_);
                ple_conv_f32_ = static_cast<const float*>(ple_conv_.p);
            } else if (pc.type == kernels::GgmlType::F32) {
                ple_conv_f32_ = pc.f32;
            }
        }
    }

    const std::size_t ple_bytes =
        ple_store_ ? std::size_t(options_.prefill_chunk) * dims::kPleHeads *
                         std::size_t(ple_store_->row_bytes())
                   : 0;
    if (ple_bytes) {
        ple_buf_ = MappedHostBuffer(ple_bytes);
        // The gather writes pinned host memory; reading it directly in ple_dequant costs one
        // PCIe transaction per byte (16 scalar loads per 18 B block). Copy it to VRAM once per
        // chunk instead, even if the small buffer lands in shared memory.
        ple_dev_ = DeviceBuffer(ple_bytes + 256);
    }
    input_staging_ = std::make_unique<PinnedHostBuffer>(
        sizeof(std::int32_t) * (2 * std::size_t(options_.prefill_chunk) + 64));

    ForwardContext ctx;
    ctx.weights          = exl3_mode ? nullptr : &weights_;
    ctx.exl3             = exl3_mode ? exl3_weights_.get() : nullptr;
    ctx.state            = state_.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_dev_.p ? static_cast<const std::uint8_t*>(ple_dev_.p)
                                      : ple_staging_device();
    ctx.ple_weight_scale = ple_store_ ? ple_store_->weight_scale() : 1.0f;
    ctx.ple_exl3_bias    = ple_exl3_bias_.p;
    ctx.ple_conv_f32     = ple_conv_f32_;
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash() ? &dflash_weights_ : nullptr;
    forward_             = std::make_unique<Forward>(ctx);

    reset_sequence();
    std::size_t vram_free = 0, vram_total = 0;
    (void)hipMemGetInfo(&vram_free, &vram_total);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {} (VRAM free {:.2f} / {:.2f} GiB)", secs, summary(),
                 double(vram_free) / double(1ull << 30), double(vram_total) / double(1ull << 30));
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) { (void)hipStreamSynchronize(bg_stream_); (void)hipStreamDestroy(bg_stream_); }
        if (aux_stream_) { (void)hipStreamSynchronize(aux_stream_); (void)hipStreamDestroy(aux_stream_); }
        (void)hipStreamDestroy(stream_);
    }
}

void ModelRuntime::sync_ple_rows(std::int32_t T, hipStream_t s) {
    if (!ple_store_ || !ple_dev_.p || !ple_staging_host() || T <= 0) return;
    const std::size_t bytes =
        std::min(ple_buf_.size(), std::size_t(T) * dims::kPleHeads *
                                     std::size_t(ple_store_->row_bytes()));
    QWR_HIP_CHECK(hipMemcpyAsync(ple_dev_.p, ple_staging_host(), bytes, hipMemcpyHostToDevice, s));
}

void ModelRuntime::reset_sequence() {
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    state_->reset(stream_);
    history_   = io::NgramHistory::start(dims::kEosToken);
    position_  = 0;
    last_rows_ = 0;
    reset_dflash_supplement();
}

void ModelRuntime::reset_dflash_supplement(std::span<const std::int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const std::int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const std::uint32_t ep = dflash_supp_epoch_;
    for (const std::int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const std::int32_t old = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old)] = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)] = tok;
            dflash_supp_write_pos_ =
                (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(hipStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<std::int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(std::int32_t) * std::size_t(dflash_supp_count_));
        QWR_HIP_CHECK(hipMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                     sizeof(std::int32_t) * std::size_t(dflash_supp_count_),
                                     hipMemcpyHostToDevice, s));
    }
    QWR_HIP_CHECK(hipMemcpyAsync(ws().dflash_supp_count, stage, sizeof(std::int32_t),
                                 hipMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

std::uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const std::int32_t> tokens) {
    history_ = history_.advanced(tokens.data(), int(tokens.size()), dims::kEosToken);
    position_ += std::int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const std::int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<std::int32_t> next_token) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    std::size_t done = 0;
    while (done < tokens.size()) {
        std::int32_t T = std::int32_t(
            std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - position_ % 4096);
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const std::int32_t next = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_chunk(const std::int32_t* tokens, std::int32_t T, bool has_next,
                                 std::int32_t next, const PrefillHooks* hooks) {
    Workspace& w     = ws();
    const std::int32_t p0 = position_;
    auto* stage = static_cast<std::int32_t*>(input_staging_->data());
    static const bool wp = std::getenv("QWR_PREFILL_PROFILE") != nullptr;
    using clk = std::chrono::steady_clock;
    const auto wt0 = clk::now();
    auto wms = [&](const char* what, clk::time_point a, clk::time_point b) {
        if (wp) {
            std::printf("[pchunk] %-10s %.2f ms\n", what,
                        std::chrono::duration<double, std::milli>(b - a).count());
        }
    };
    // MTP block timing (QWR_PREFILL_PROFILE): the prefill KV/indexer pass of the drafter layer is
    // the whole MTP-on prefill delta, so print it on its own line.
    clk::time_point wtm0 = clk::time_point{};
    clk::time_point wtm1 = clk::time_point{};
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    const auto wt1 = clk::now();
    std::memcpy(stage, tokens, sizeof(std::int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    std::int32_t* pos = stage + T + 1;
    for (std::int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    QWR_HIP_CHECK(hipMemcpyAsync(w.tokens, stage, sizeof(std::int32_t) * std::size_t(T + 1),
                                 hipMemcpyHostToDevice, stream_));
    QWR_HIP_CHECK(hipMemcpyAsync(w.positions, pos, sizeof(std::int32_t) * std::size_t(T),
                                 hipMemcpyHostToDevice, stream_));
    const auto wt2 = clk::now();
    static const bool c14_ple_async = [] {
        const char* v = std::getenv("QWR_C14_PLE_ASYNC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool async_ple = c14_ple_async && !hooks && ple_store_ && ple_staging_host() && T >= 64;
    std::thread ple_thr;
    struct PleJoinGuard {
        std::thread& t;
        ~PleJoinGuard() {
            if (t.joinable()) t.join();
        }
    } ple_guard{ple_thr};
    if (async_ple) {
        ple_thr = std::thread([this, tokens, T] {
            ple_store_->gather_tokens(tokens, T, history_, ple_staging_host());
        });
    } else if (ple_store_ && ple_staging_host()) {
        ple_store_->gather_tokens(tokens, T, history_, ple_staging_host());
    }
    const auto wt3 = clk::now();
    if (!async_ple) sync_ple_rows(T, stream_);

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = history_.prev1;
    io.ple_prev2     = history_.prev2;

    forward_->embed(io, stream_);
    const auto wt4 = clk::now();
    if (hooks && hooks->after_layer) {
        QWR_HIP_CHECK(hipStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    std::function<void(std::int32_t)> after_layer;
    if (hooks && hooks->after_layer) {
        after_layer = [&](std::int32_t l) {
            QWR_HIP_CHECK(hipStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        };
    } else if (async_ple) {
        after_layer = [&](std::int32_t l) {
            if (l == 0) {
                (void)hipStreamQuery(stream_);
                if (ple_thr.joinable()) ple_thr.join();
                sync_ple_rows(T, stream_);
            }
        };
    }
    if (hooks && hooks->stop_after_layer >= 0) {
        const std::int32_t stop_l = std::min(hooks->stop_after_layer, dims::kLayers - 1);
        for (std::int32_t l = 0; l <= stop_l; ++l) {
            forward_->layer(l, io, stream_, /*capture_dflash=*/false);
            if (after_layer) after_layer(l);
        }
    } else {
        forward_->all_layers(io, stream_, after_layer);
        if (hooks && hooks->on_logits) {
            forward_->final_mixer(weights_.mixer(), w.X, T, w.mix_bf16, stream_);
            for (std::int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
                const std::int32_t rows = std::min(options_.logit_rows, T - r0);
                forward_->lm_head(w.mix_bf16 + std::size_t(r0) * dims::kHidden, rows, w.logits,
                                  stream_);
                QWR_HIP_CHECK(hipStreamSynchronize(stream_));
                hooks->on_logits(p0 + r0, rows, w.logits);
            }
        }
        if (has_mtp()) {
            wtm0 = clk::now();
            // Fill the MTP layer's own QSA KV/indexer state for the prompt. The last chunk only has
            // T-1 usable columns unless the next token is known: the state at position p uses the
            // hidden of p and the embedding of p+1.
            const std::int32_t cols = has_next ? T : T - 1;
            if (cols > 0) {
                StepIo mio       = io;
                mio.T            = cols;
                mio.tokens       = w.tokens + 1;
                mio.last_position = p0 + cols - 1;
                forward_->mtp_layer_prefill(exl3_weights_->mtp(), w.X, mio, stream_);
            }
            wtm1 = clk::now();
        }
        if (has_dflash()) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
        }
    }
    const auto wt5 = clk::now();
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    const auto wt6 = clk::now();
    if (wp) {
        wms("sync", wt0, wt1);
        wms("memcpy", wt1, wt2);
        wms("gather", wt2, wt3);
        wms("embed", wt3, wt4);
        wms("layers", wt4, wt5);
        if (has_mtp()) wms("mtp", wtm0, wtm1);
        wms("drain", wt5, wt6);
        wms("total", wt0, wt6);
    }
    history_ = history_.advanced(tokens, T, dims::kEosToken);
    position_ += T;
    last_rows_ = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}
void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        QWR_HIP_CHECK(hipMemcpyAsync(dst, r.data, r.bytes, hipMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
}
void ModelRuntime::restore_from(const void* host, std::int32_t position,
                                const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) throw std::out_of_range("snapshot pos");
    const auto* src = static_cast<const unsigned char*>(host);
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        QWR_HIP_CHECK(hipMemcpyAsync(r.data, src, r.bytes, hipMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    QWR_HIP_CHECK(hipMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                                 hipMemcpyHostToDevice, stream_));
    QWR_HIP_CHECK(hipStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    if (exl3_weights_) {
        o << "weights(exl3) " << double(exl3_weights_->arena_bytes()) / kGiB << " GiB, ";
    } else {
        o << "weights " << double(weights_.vram_bytes()) / kGiB << " GiB, ";
    }
    o << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_store_ ? "mmap" : "none") << " "
      << (ple_store_ ? double(ple_store_->table_bytes()) / kGiB : 0.0) << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (state_->kv_format() == KvFormat::Q4_0   ? "q4_0"
          : state_->kv_format() == KvFormat::K8V4 ? "k8v4"
          : state_->kv_format() == KvFormat::K8V8 ? "k8v8"
                                                  : "bf16");
    if (has_dflash()) o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    if (has_mtp()) o << ", mtp";
    return o.str();
}

}  // namespace qwr::model
