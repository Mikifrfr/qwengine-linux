#include "model/forward.h"

#include "core/d18_stack.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dflash_weights.h"
#include "kernels/exl3/exl3.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/moe/moe.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/exl3_weights.h"
#include "model/state.h"
#include "model/step_kernels.h"
#include "model/workspace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace qwr::kernels {
// Defined in kernels/exl3/exl3_linear.cu. QWR_W12_MOON_SHORTHEAD lives in step_graph.h/forward.cpp,
// and exl3.h is outside this change's scope, so the one extra entry point is declared here.
void exl3_linear_cols(const Bf16* x, std::int32_t tokens, const Exl3Weight& w, std::int32_t n_cols,
                      const LinearEpilogueParams& ep, void* workspace, std::size_t workspace_bytes,
                      hipStream_t stream);
}  // namespace qwr::kernels

namespace qwr::model {
namespace k = qwr::kernels;

namespace {
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
k::DFType map_df_type(k::GgmlType t) {
    using T = k::GgmlType;
    switch (t) {
    case T::F32: return k::DFType::F32;
    case T::F16: return k::DFType::F16;
    case T::BF16: return k::DFType::BF16;
    case T::Q4_0: return k::DFType::Q4_0;
    case T::Q8_0: return k::DFType::Q8_0;
    case T::Q4_K: return k::DFType::Q4_K;
    case T::Q5_K: return k::DFType::Q5_K;
    case T::IQ4_NL: return k::DFType::IQ4_NL;
    default: return k::DFType::Q8_0;
    }
}

k::Exl3Weight exl3_view(const Exl3Weight& w) {
    return k::Exl3Weight{w.trellis, w.suh, w.svh, w.k_bits, w.n, w.k, w.mul1, w.half_k};
}
k::Exl3Experts exl3_experts(const Exl3Experts& e) {
    return k::exl3_experts_interleaved(exl3_view(e.gate), exl3_view(e.up), exl3_view(e.down),
                                       dims::kExperts);
}
QWeight f32_weight(const F32View& v, std::int32_t n, std::int32_t k) {
    return QWeight{v.data, k::GgmlType::F32, n, k, std::uint32_t(k) * 4u,
                   reinterpret_cast<const float*>(v.data)};
}
QWeight bf16_weight(const Bf16View& v, std::int32_t n, std::int32_t k) {
    return QWeight{v.data, k::GgmlType::BF16, n, k, std::uint32_t(k) * 2u, nullptr,
                   reinterpret_cast<const Bf16*>(v.data)};
}

// All tokens of this batch are in the dense QSA regime (nb <= kIdxTopBlocks): the selected-block
// list is never read, so the indexer score/select passes can be skipped and indexer_prepare only
// needs to maintain the pooled block keys and raw-key ring.
inline bool qsa_all_dense_pos(std::int32_t max_position) {
    return d18_qsa_enabled() && max_position >= 0 &&
           (max_position + 1) / dims::kIndexerBlock <= dims::kIndexerTopBlocks;
}

// QWR_ROUTER_WIDE: use the wide-request, exact-order router GEMV (F32 or BF16 weights).
// QWR_ROUTER_BF16: store the router as the checkpoint's BF16 bytes and pair it with the wide
// kernel by default. An explicit QWR_ROUTER_WIDE=0 keeps the generic lane-strided kernel (that is
// the bf16-storage-only control from A7). Both unset keeps the historical f32 path byte-identical.
bool router_wide_enabled() {
    static const bool wide = [] {
        const char* v = std::getenv("QWR_ROUTER_WIDE");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("QWR_ROUTER_BF16");
        return b != nullptr && std::atoi(b) != 0;
    }();
    return wide;
}

bool va_resident_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_VA_RESIDENT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
bool va_vram_cut_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_W12_OV2_VRAM_CUT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}
// Pre-created cross-stream events for QWR_VA_RESIDENT PLE setup overlap (never create an event
// inside a captured body). Static like the diagnostic event arrays below; one runner per process.
struct PleOverlapEvents {
    hipEvent_t fork = nullptr;
    hipEvent_t join = nullptr;
    PleOverlapEvents() {
        check(hipEventCreateWithFlags(&fork, hipEventDisableTiming), "ple fork");
        check(hipEventCreateWithFlags(&join, hipEventDisableTiming), "ple join");
    }
};
PleOverlapEvents& ple_overlap_events() {
    static PleOverlapEvents events;
    return events;
}

// QWR_DEBUG_GR=1 prints the RMS of the gated-residual intermediates (kept in the tree because it
// is the fastest way to isolate an EXL3 GR mismatch from an attention/MoE mismatch).
void debug_rms(const char* tag, const void* data, std::size_t count, bool bf16, hipStream_t s) {
    static const bool enabled = std::getenv("QWR_DEBUG_GR") != nullptr;
    if (!enabled || data == nullptr || count == 0) return;
    check(hipStreamSynchronize(s), "debug_rms sync");
    std::vector<float> f(count);
    if (bf16) {
        std::vector<std::uint16_t> h(count);
        check(hipMemcpy(h.data(), data, count * 2, hipMemcpyDeviceToHost), "debug_rms bf16");
        for (std::size_t i = 0; i < count; ++i) f[i] = k::bf16_to_float(k::bf16_from_bits(h[i]));
    } else {
        check(hipMemcpy(f.data(), data, count * 4, hipMemcpyDeviceToHost), "debug_rms f32");
    }
    double sq = 0.0;
    for (float v : f) sq += double(v) * double(v);
    std::printf("[gr %s] rms=%.5f x=%.4f %.4f %.4f %.4f\n", tag,
                std::sqrt(sq / double(count)), f[0], f[1], f[2], f[3]);
}

// Raw device->host dump (BF16 stays raw) for the one-off Python cross-check.
void debug_dump(const char* name, const void* data, std::size_t bytes, hipStream_t s) {
    if (std::getenv("QWR_DEBUG_GR_DUMP") == nullptr || data == nullptr) return;
    check(hipStreamSynchronize(s), "debug_dump sync");
    std::vector<std::uint8_t> h(bytes);
    check(hipMemcpy(h.data(), data, bytes, hipMemcpyDeviceToHost), "debug_dump copy");
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / (std::string("qwr_") + name + ".bin");
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) return;
    std::fwrite(h.data(), 1, h.size(), f);
    std::fclose(f);
    std::printf("[gr dump] %s -> %s (%zu B)\n", name, path.string().c_str(), bytes);
}
}  // namespace

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if ((!ctx_.weights && !ctx_.exl3) || !ctx_.state || !ctx_.ws) {
        throw std::invalid_argument("Forward: weights (GGUF or EXL3), state and workspace are required");
    }
    if (ctx_.bg_stream) {
        check(hipEventCreateWithFlags(&bg_fork_, hipEventDisableTiming), "bg fork");
        check(hipEventCreateWithFlags(&bg_join_, hipEventDisableTiming), "bg join");
    }
    if (va_resident_enabled() && ctx_.aux_stream) (void)ple_overlap_events();
}
Forward::~Forward() {
    if (bg_fork_) (void)hipEventDestroy(bg_fork_);
    if (bg_join_) (void)hipEventDestroy(bg_join_);
}

hipStream_t Forward::fork_background(hipStream_t s) {
    (void)s;
    return nullptr;  // single-stream captured bodies
}
void Forward::join_background(hipStream_t) { bg_pending_ = false; }
hipStream_t Forward::fork_aux(const StepIo&, hipStream_t) { return nullptr; }
void Forward::join_aux(hipStream_t) {}

void Forward::linear(const QWeight& w, const Bf16* x, std::int32_t rows,
                     const k::LinearEpilogueParams& ep, hipStream_t s) {
    if (rows <= 0 || w.data == nullptr) return;
    Workspace& ws = *ctx_.ws;
    const std::size_t need = k::linear_workspace_bytes(w, rows);
    if (need > ws.linear_ws_bytes) throw std::runtime_error("linear: workspace too small");
    k::linear_q(x, rows, w, ep, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::embed(const StepIo& io, hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    const EmbeddingTable& t = embedding_table();
    k::embed_gather(t.data, t.type, t.cols, io.tokens, io.T, ws.X, ws.emb, s);
}

const EmbeddingTable& Forward::embedding_table() const {
    return ctx_.exl3 ? ctx_.exl3->embedding() : ctx_.weights->embedding();
}

void Forward::gr_read(const GrWeights& w, const float* X, std::int32_t T, Bf16* mix_out,
                      hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (T <= k::kGrMaxTokens) {
        k::gr_norm_down(X, T, w.hc_norm.data, w.down_inject.data, dims::kGrDownInjectRows,
                        /*row_groups=*/4, ws.Xn, ws.lo, ws.inj, s);
        k::gr_up_mix(w.up.data, ws.lo, ws.Xn, ws.mix, T, s);
    } else {
        k::gr_norm(X, T, w.hc_norm.data, ws.Xn, s, ws.Xn_bf16);
        linear(w.down_inject, ws.Xn_bf16, T, k::linear_store_f32(ws.gr_down), s);
        k::dflash_gr_split(ws.gr_down, T, dims::kGrDownInjectRows, ws.lo, ws.inj, s);
        k::dflash_f32_to_bf16(ws.lo, ws.lo_bf16, T * dims::kGrLowRankPadded, s);
        linear(w.up, ws.lo_bf16, T, k::linear_store_f32(ws.gr_up), s);
        k::dflash_gr_mix(ws.gr_up, T, ws.Xn, ws.mix, dims::kHidden, s);
    }
    const std::int32_t row = T - 1;
    k::dflash_f32_to_bf16(ws.mix, ws.mix_bf16, T * dims::kHidden, s);
    if (mix_out != ws.mix_bf16) {
        check(hipMemcpyAsync(mix_out, ws.mix_bf16, std::size_t(T) * dims::kHidden * sizeof(Bf16),
                             hipMemcpyDeviceToDevice, s),
              "gr mix copy");
    }
    debug_rms("gguf.XnN", ws.Xn + std::size_t(row) * dims::kStreamHidden, dims::kStreamHidden,
              false, s);
    debug_rms("gguf.loN", ws.lo + std::size_t(row) * dims::kGrLowRank, dims::kGrLowRank, false, s);
    debug_rms("gguf.injN", ws.inj + std::size_t(row) * dims::kStreams, dims::kStreams, false, s);
    debug_rms("gguf.mixN", ws.mix + std::size_t(row) * dims::kHidden, dims::kHidden, false, s);
}

void Forward::final_mixer(const MixerWeights& w, const float* X, std::int32_t rows,
                          Bf16* mix_out, hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (rows <= k::kGrMaxTokens) {
        k::gr_norm_down(X, rows, w.hc_norm.data, w.down.data, dims::kGrLowRankPadded,
                        /*row_groups=*/1, ws.Xn, ws.lo, nullptr, s);
        k::gr_up_mix(w.up.data, ws.lo, ws.Xn, ws.mix, rows, s);
    } else {
        k::gr_norm(X, rows, w.hc_norm.data, ws.Xn, s, ws.Xn_bf16);
        linear(w.down, ws.Xn_bf16, rows, k::linear_store_f32(ws.gr_down), s);
        k::dflash_gr_split(ws.gr_down, rows, dims::kGrLowRankPadded, ws.lo, nullptr, s);
        k::dflash_f32_to_bf16(ws.lo, ws.lo_bf16, rows * dims::kGrLowRankPadded, s);
        linear(w.up, ws.lo_bf16, rows, k::linear_store_f32(ws.gr_up), s);
        k::dflash_gr_mix(ws.gr_up, rows, ws.Xn, ws.mix, dims::kHidden, s);
    }
    k::dflash_f32_to_bf16(ws.mix, mix_out, rows * dims::kHidden, s);
}

void Forward::lm_head(const Bf16* mix, std::int32_t rows, float* logits, hipStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    Workspace& ws = *ctx_.ws;
    if (ctx_.exl3) {
        static const bool kProfile = std::getenv("QWR_PROFILE_HEAD") != nullptr;
        if (kProfile) check(hipStreamSynchronize(s), "profile head start");
        const auto t0 = std::chrono::steady_clock::now();
        exl3_linear(ctx_.exl3->lm_head(), mix, rows, k::linear_store_f32(logits), s);
        if (kProfile) {
            check(hipStreamSynchronize(s), "profile head end");
            const auto t1 = std::chrono::steady_clock::now();
            std::printf("[prof lm_head] rows=%d %.2f ms\n", rows,
                        std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        static bool dumped = false;
        if (!dumped) {
            dumped = true;
            debug_dump("exl3_logits", logits, std::size_t(rows) * dims::kVocab * 4, s);
        }
        return;
    }
    k::lm_head(mix, rows, ctx_.weights->lm_head(), logits, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::lm_head_argmax(const Bf16* mix, std::int32_t rows, k::Exl3HeadChunk* chunks,
                             hipStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) {
        throw std::invalid_argument("lm_head_argmax: too many rows");
    }
    if (mix == nullptr || chunks == nullptr) {
        throw std::invalid_argument("lm_head_argmax: null mix or chunk buffer");
    }
    if (!ctx_.exl3) throw std::logic_error("lm_head_argmax: the EXL3 runtime is not loaded");
    Workspace& ws = *ctx_.ws;
    if (exl3_view(ctx_.exl3->lm_head()).n != dims::kVocab) {
        throw std::logic_error("lm_head_argmax: head width does not match kVocab");
    }
    k::exl3_dense_argmax(mix, rows, exl3_view(ctx_.exl3->lm_head()), chunks, ws.linear_ws,
                         ws.linear_ws_bytes, s);
}

void Forward::lm_head_topk(const Bf16* mix, std::int32_t rows, unsigned long long* tiles,
                           std::int32_t tiles_per_row, hipStream_t s) {
    if (!ctx_.exl3) throw std::logic_error("lm_head_topk: EXL3 target required");
    Workspace& ws    = *ctx_.ws;
    const auto kw    = exl3_view(ctx_.exl3->lm_head());
    const std::size_t need = k::exl3_linear_workspace_bytes(kw, rows);
    if (need > ws.linear_ws_bytes) throw std::runtime_error("lm_head_topk: workspace too small");
    k::LinearEpilogueParams ep{};
    ep.kind    = k::LinearEpilogue::TopKTiles;
    ep.out     = tiles;
    ep.out_ld  = tiles_per_row;
    k::exl3_linear(mix, rows, kw, ep, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::exl3_linear(const Exl3Weight& w, const Bf16* x, std::int32_t rows,
                          const k::LinearEpilogueParams& ep, hipStream_t s) {
    if (rows <= 0 || !w.valid()) return;
    Workspace& ws     = *ctx_.ws;
    const auto kw     = exl3_view(w);
    const std::size_t need = k::exl3_linear_workspace_bytes(kw, rows);
    if (need > ws.linear_ws_bytes) throw std::runtime_error("exl3_linear: workspace too small");
    k::exl3_linear(x, rows, kw, ep, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::final_mixer_auto(const float* X, std::int32_t rows, Bf16* mix_out, hipStream_t s) {
    if (ctx_.exl3) {
        exl3_final_mixer(ctx_.exl3->mixer(), X, rows, mix_out, s);
        return;
    }
    final_mixer(ctx_.weights->mixer(), X, rows, mix_out, s);
}

void Forward::exl3_final_mixer(const Exl3MixerWeights& w, const float* X, std::int32_t rows,
                               Bf16* mix_out, hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (w.dense_f16) {
        static const bool fused = [] {
            const char* v = std::getenv("QWR_GR_FUSED");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        if (fused && rows >= 1 && rows <= 8 && std::getenv("QWR_DEBUG_GR_DUMP") == nullptr &&
            k::gr_dense_f16_fused_mixer(X, rows, w.hc_norm.data, w.down_f16, w.up_f16, ws.Xn,
                                         ws.Xn_bf16, ws.exl3_lo, ws.exl3_lo_bf16, mix_out,
                                         dims::kHidden, s)) {
            return;
        }
    }
    k::gr_norm(X, rows, w.hc_norm.data, ws.Xn, s, ws.Xn_bf16);
    if (w.dense_f16) {
        const k::QWeight wd{w.down_f16, k::GgmlType::F16, dims::kGrLowRank, dims::kStreamHidden,
                            static_cast<std::uint32_t>(dims::kStreamHidden) * 2u};
        linear(wd, ws.Xn_bf16, rows, k::linear_store_f32(ws.exl3_lo), s);
    } else {
        linear(bf16_weight(w.down, dims::kGrLowRank, dims::kStreamHidden), ws.Xn_bf16, rows,
               k::linear_store_f32(ws.exl3_lo), s);
    }
    k::gr_split_exl3(ws.exl3_lo, nullptr, rows, ws.exl3_lo, nullptr, s, ws.exl3_lo_bf16);
    if (w.dense_f16) {
        const k::QWeight wu{w.up_f16, k::GgmlType::F16, dims::kStreamHidden, dims::kGrLowRank,
                            static_cast<std::uint32_t>(dims::kGrLowRank) * 2u};
        linear(wu, ws.exl3_lo_bf16, rows, k::linear_store_f32(ws.gr_up), s);
    } else {
        linear(bf16_weight(w.up, dims::kStreamHidden, dims::kGrLowRank), ws.exl3_lo_bf16, rows,
               k::linear_store_f32(ws.gr_up), s);
    }
    static const bool c14_mtp_fast = [] {
        const char* v = std::getenv("QWR_C14_MTP_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (c14_mtp_fast) {
        k::gr_mix_to_bf16(ws.gr_up, ws.Xn, rows, mix_out, s);
    } else {
        k::dflash_gr_mix(ws.gr_up, rows, ws.Xn, ws.mix, dims::kHidden, s);
        k::dflash_f32_to_bf16(ws.mix, mix_out, rows * dims::kHidden, s);
    }
    debug_dump("exl3_finalXn", ws.Xn + std::size_t(rows - 1) * dims::kStreamHidden,
               std::size_t(dims::kStreamHidden) * 4, s);
    debug_dump("exl3_finallo", ws.exl3_lo + std::size_t(rows - 1) * dims::kGrLowRank,
               std::size_t(dims::kGrLowRank) * 4, s);
    debug_dump("exl3_finalup", ws.gr_up + std::size_t(rows - 1) * dims::kStreamHidden,
               std::size_t(dims::kStreamHidden) * 4, s);
    debug_dump("exl3_finalX", X + std::size_t(rows - 1) * dims::kStreamHidden,
               std::size_t(dims::kStreamHidden) * 4, s);
    debug_dump("exl3_finalmix", mix_out + std::size_t(rows - 1) * dims::kHidden,
               std::size_t(dims::kHidden) * 2, s);
}

void Forward::exl3_gr_read(const Exl3GrWeights& w, const float* X, std::int32_t T, Bf16* mix_out,
                           hipStream_t s, const RouterGateFusionRequest* router_gate_fuse,
                           bool* router_gate_fused) {
    Workspace& ws = *ctx_.ws;
    if (router_gate_fused != nullptr) *router_gate_fused = false;
    static const bool prof = std::getenv("QWR_GR_PROFILE") != nullptr;
    static hipEvent_t ev[10] = {};
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], s); };
    const std::int32_t row = T - 1;

    if (w.dense_f16) {
        // QWR_EXL3_V2: the v2 checkpoint stores the GR low-rank pair as dense F16 [out][in]
        // weights. Decode/verify (T <= 8) uses the fused 3-launch sequence:
        //   norm+inject -> down GEMV+SiLU -> up GEMV+GrMix
        mark(0);
        if (T <= 8) {
            static const bool fused = [] {
                const char* v = std::getenv("QWR_GR_FUSED");
                return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
            }();
            bool dense_fused_ok = false;
            if (fused && router_gate_fuse != nullptr && T == 4 &&
                k::gr_dense_f16_fused_router_gate(
                    X, T, w.hc_norm.data, reinterpret_cast<const Bf16*>(w.inject.data),
                    w.down_f16, w.up_f16, ws.Xn, ws.Xn_bf16, ws.exl3_lo, ws.exl3_lo_bf16,
                    ws.exl3_inject, ws.inj, mix_out, dims::kHidden, router_gate_fuse->router_w,
                    router_gate_fuse->shared_gate_w, router_gate_fuse->router_out,
                    router_gate_fuse->gate_out, s)) {
                if (router_gate_fused != nullptr) *router_gate_fused = true;
                dense_fused_ok = true;
            } else if (fused && k::gr_dense_f16_fused(
                                    X, T, w.hc_norm.data,
                                    reinterpret_cast<const Bf16*>(w.inject.data), w.down_f16,
                                    w.up_f16, ws.Xn, ws.Xn_bf16, ws.exl3_lo, ws.exl3_lo_bf16,
                                    ws.exl3_inject, ws.inj, mix_out, dims::kHidden, s)) {
                dense_fused_ok = true;
            }
            if (dense_fused_ok) {
                mark(1);
                if (prof) {
                    (void)hipStreamSynchronize(s);
                    float t = 0.0f;
                    (void)hipEventElapsedTime(&t, ev[0], ev[1]);
                    std::printf("[gr.f16] T=%d fused_f16=%.3f ms\n", T, t);
                }
                return;
            }
            k::gr_norm_inject_dense(X, T, w.hc_norm.data,
                                    reinterpret_cast<const Bf16*>(w.inject.data), ws.Xn,
                                    ws.Xn_bf16, ws.exl3_inject, ws.inj, s);
            mark(1);
            k::linear_f16_gr_down(w.down_f16, ws.Xn_bf16, T, dims::kStreamHidden,
                                  dims::kGrLowRank, ws.exl3_lo, ws.exl3_lo_bf16,
                                  dims::kGrLowRank, s);
            mark(2);
            k::linear_f16_gr_up_mix(w.up_f16, ws.exl3_lo_bf16, ws.Xn, T, dims::kHidden, mix_out,
                                    s);
            mark(3);
            if (prof) {
                (void)hipStreamSynchronize(s);
                float t[3];
                for (int i = 0; i < 3; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
                std::printf("[gr.f16] T=%d norm=%0.2f down=%.2f upmix=%.2f ms\n", T, t[0], t[1],
                            t[2]);
            }
            return;
        }
        k::gr_norm(X, T, w.hc_norm.data, ws.Xn, s, ws.Xn_bf16);
        mark(1);
        const k::QWeight wd{w.down_f16, k::GgmlType::F16, dims::kGrLowRank, dims::kStreamHidden,
                            static_cast<std::uint32_t>(dims::kStreamHidden) * 2u};
        linear(wd, ws.Xn_bf16, T, k::linear_store_f32(ws.exl3_lo), s);
        mark(2);
        k::gr_inject_bf16(reinterpret_cast<const Bf16*>(w.inject.data), ws.Xn_bf16, T,
                          ws.exl3_inject, s);
        k::gr_split_exl3(ws.exl3_lo, ws.exl3_inject, T, ws.exl3_lo, ws.inj, s, ws.exl3_lo_bf16);
        mark(3);
        const k::QWeight wu{w.up_f16, k::GgmlType::F16, dims::kStreamHidden, dims::kGrLowRank,
                            static_cast<std::uint32_t>(dims::kGrLowRank) * 2u};
        linear(wu, ws.exl3_lo_bf16, T, k::linear_store_f32(ws.gr_up), s);
        mark(4);
        k::gr_mix_to_bf16(ws.gr_up, ws.Xn, T, mix_out, s);
        mark(5);
        if (prof) {
            (void)hipStreamSynchronize(s);
            float t[5];
            for (int i = 0; i < 5; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
            std::printf("[gr.f16.pre] T=%d norm=%.2f down=%.2f split=%.2f up=%.2f mix=%.2f ms\n",
                        T, t[0], t[1], t[2], t[3], t[4]);
        }
        return;
    }

    if (T > 8) {
        // Prefill / long verify: exl3_linear owns the WMMA path, so keep the unfused GR sequence.
        mark(0);
        k::gr_norm(X, T, w.hc_norm.data, ws.Xn, s, ws.Xn_bf16);
        exl3_linear(w.down, ws.Xn_bf16, T, k::linear_store_f32(ws.exl3_lo), s);
        k::gr_inject_bf16(reinterpret_cast<const Bf16*>(w.inject.data), ws.Xn_bf16, T,
                          ws.exl3_inject, s);
        k::gr_split_exl3(ws.exl3_lo, ws.exl3_inject, T, ws.exl3_lo, ws.inj, s, ws.exl3_lo_bf16);
        exl3_linear(w.up, ws.exl3_lo_bf16, T, k::linear_store_f32(ws.gr_up), s);
        static const bool c14_gr_prefill = [] {
            const char* v = std::getenv("QWR_C14_GR_PREFILL");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (c14_gr_prefill) {
            k::gr_mix_to_bf16(ws.gr_up, ws.Xn, T, mix_out, s);
        } else {
            k::dflash_gr_mix(ws.gr_up, T, ws.Xn, ws.mix, dims::kHidden, s);
            k::dflash_f32_to_bf16(ws.mix, mix_out, T * dims::kHidden, s);
        }
        mark(1);
        return;
    }

    // Decode / verify (T <= 8): five launches. The GR-only stages are fused around the two EXL3
    // GEMVs, which keep their launch geometry (same slices, same kernels): each fused kernel runs
    // exactly the arithmetic of the launches it replaces, so the result is bit-identical.
    //   1 gr_norm + rot_rows(down)        2 down GEMV
    //   3 out_had(down) + inject + split + rot_rows(up)
    //   4 up GEMV                         5 out_had(up) + GrMix + F32->BF16
    const std::size_t xr_down_b   = k::exl3_dense_xr_bytes(exl3_view(w.down), T);
    const std::size_t part_down_b = k::exl3_dense_part_bytes(exl3_view(w.down), T);
    const std::size_t xr_up_off   = xr_down_b + part_down_b;
    const std::size_t xr_up_b     = k::exl3_dense_xr_bytes(exl3_view(w.up), T);
    const std::size_t part_up_off = xr_up_off + xr_up_b;
    const std::size_t need        = part_up_off + k::exl3_dense_part_bytes(exl3_view(w.up), T);
    if (need > ws.linear_ws_bytes) throw std::runtime_error("exl3_gr_read: workspace too small");
    auto* base      = static_cast<std::uint8_t*>(ws.linear_ws);
    auto* xr_down   = reinterpret_cast<std::uint16_t*>(base);
    auto* part_down = reinterpret_cast<float*>(base + xr_down_b);
    auto* xr_up     = reinterpret_cast<std::uint16_t*>(base + xr_up_off);
    auto* part_up   = reinterpret_cast<float*>(base + part_up_off);
    const std::int32_t slices_down = k::exl3_dense_slices(exl3_view(w.down));
    const std::int32_t slices_up   = k::exl3_dense_slices(exl3_view(w.up));
    const auto kw_down             = exl3_view(w.down);
    const auto kw_up               = exl3_view(w.up);

    mark(0);
    k::gr_norm_rot_exl3(X, T, w.hc_norm.data, ws.Xn, ws.Xn_bf16, kw_down.suh, xr_down, s);
    mark(1);
    k::exl3_dense_gemv(xr_down, T, kw_down, part_down, s);
    mark(2);
    k::gr_split_exl3_rot(part_down, slices_down, kw_down.svh,
                         reinterpret_cast<const Bf16*>(w.inject.data), ws.Xn_bf16, kw_up.suh, T,
                         ws.exl3_lo, ws.exl3_lo_bf16, ws.exl3_inject, ws.inj, xr_up, s);
    mark(3);
    static const bool sup11_gr_upmix = [] {
        const char* v = std::getenv("QWR_SUP11_GR_UPMIX");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const bool sup8_gr_upmix = [] {
        const char* v = std::getenv("QWR_SUP8_GR_UPMIX");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (sup11_gr_upmix && T >= 2 && T <= 6 && slices_up == 1 && kw_up.k == 256 && kw_up.n == 8192 &&
        kw_up.k_bits >= 5) {
        k::exl3_gr_up_mix_sup11(xr_up, T, kw_up, ws.Xn, ws.gr_up, mix_out, s);
        mark(4);
    } else if (sup8_gr_upmix && slices_up == 1 && kw_up.k == 256 && kw_up.n == 8192 &&
               kw_up.k_bits >= 5) {
        k::exl3_gr_up_mix_sup8(xr_up, T, kw_up, ws.Xn, mix_out, s);
        mark(4);
    } else {
        k::exl3_dense_gemv(xr_up, T, kw_up, part_up, s);
        mark(4);
        k::gr_mix_exl3_up(part_up, slices_up, kw_up.svh, ws.Xn, T, ws.gr_up, mix_out, s);
    }
    mark(5);
    if (prof && T > 0) {
        (void)hipStreamSynchronize(s);
        float t[5];
        for (int i = 0; i < 5; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[gr] T=%d normrot=%.2f down=%.2f split=%.2f up=%.2f mix=%.2f ms\n", T, t[0],
                    t[1], t[2], t[3], t[4]);
    }
    debug_rms("exl3.XnN", ws.Xn + std::size_t(row) * dims::kStreamHidden, dims::kStreamHidden,
              false, s);
    debug_rms("exl3.loN", ws.exl3_lo + std::size_t(row) * dims::kGrLowRank, dims::kGrLowRank,
              false, s);
    debug_rms("exl3.injrawN", ws.exl3_inject + std::size_t(row) * dims::kStreams, dims::kStreams,
              false, s);
    debug_rms("exl3.injN", ws.inj + std::size_t(row) * dims::kStreams, dims::kStreams, false, s);
    debug_rms("exl3.upN", ws.gr_up + std::size_t(row) * dims::kStreamHidden, dims::kStreamHidden,
              false, s);
    debug_rms("exl3.mixN", mix_out + std::size_t(row) * dims::kHidden, dims::kHidden, true, s);
}

void Forward::ple(const StepIo& io, hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    if (!ctx_.ple_rows || w.key.data == nullptr) return;
    if (ctx_.ple_exl3_bias != nullptr) {
        k::ple_dequant_exl3(ctx_.ple_rows, io.T, ctx_.ple_exl3_bias, ws.E, s);
    } else {
        k::ple_dequant(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, s);
    }
    linear(w.key, ws.E, io.T, k::linear_store_bf16(ws.K), s);
    linear(w.value, ws.E, io.T, k::linear_store_bf16(ws.V), s);
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data,
                               ctx_.ple_conv_f32};
    const bool tree4 = (io.T == 4 || io.T == 6) && step_tree4_verify();
    k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
               /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s, tree4);
}

void Forward::gdn(std::int32_t l, const StepIo& io, hipStream_t s) {
    Workspace& ws       = *ctx_.ws;
    ModelState& st      = *ctx_.state;
    const GdnWeights& w = ctx_.weights->layer(l).gdn;
    const std::int32_t gi = dims::gdn_index(l);
    const std::int32_t T  = io.T;
    linear(w.qkvz, ws.mix_bf16, T, k::linear_store_bf16(ws.qkvz), s);
    linear(w.ab, ws.mix_bf16, T, k::linear_store_f32(ws.ab), s);
    switch (io.pass) {
    case Pass::Prefill:
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi), st.gdn_conv(gi), ws.conv_out, T,
                            s);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi), st.gdn_recurrent(gi),
                       ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        break;
    case Pass::Decode:
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out,
                           s);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                ws.core, s);
        break;
    case Pass::Verify:
        k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(),
                           st.gdn_records(), T, ws.conv_out, s);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                st.gdn_records(), T, ws.core, s);
        break;
    }
    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, w.norm.data,
                    ws.normed, T, s);
    linear(w.out, ws.normed, T, k::linear_gr_write(ws.X, ws.inj), s);
    {
        static bool dumped = false;
        if (!dumped) {
            dumped = true;
            debug_dump("gguf_qkvz", ws.qkvz, std::size_t(T) * dims::kGdnQkvzRows * 2, s);
            debug_dump("gguf_core", ws.core, std::size_t(T) * dims::kGdnValueDim * 2, s);
            debug_dump("gguf_normed", ws.normed, std::size_t(T) * dims::kGdnValueDim * 2, s);
        }
    }
    debug_rms("gguf.XafterGdnN", ws.X + std::size_t(T - 1) * dims::kStreamHidden,
              dims::kStreamHidden, false, s);
}

void Forward::qsa(const QsaWeights& w, std::int32_t cache, std::int32_t layer_idx, float* X,
                  const StepIo& io, hipStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const std::int32_t T    = io.T;
    const std::int32_t max_blocks = io.pass == Pass::Prefill
                                        ? std::max<std::int32_t>(1, (io.last_position + 1) / 4)
                                        : ctx_.state->max_blocks();
    linear(w.q, ws.mix_bf16, T, k::linear_store_bf16(ws.q_stage), s);
    linear(w.k, ws.mix_bf16, T, k::linear_store_bf16(ws.k), s);
    linear(w.v, ws.mix_bf16, T, k::linear_store_bf16(ws.attn), s);  // v staging
    k::dflash_pack_qkv(ws.q_stage, ws.k, ws.attn, ws.qkv, T, s);
    linear(w.idx_q, ws.mix_bf16, T, k::linear_store_bf16(ws.q_idx), s);
    linear(w.idx_k, ws.mix_bf16, T, k::linear_store_bf16(ws.q), s);  // idx_k staging
    k::dflash_pack_indexer(ws.q_idx, ws.q, ws.idx, T, s);

    if (T == 4 && step_tree4_verify()) {
        // QWR_MTP_TREE4 (packed qkv path): RoPE all four rows (slot 3 at p0+1), let
        // qsa_kv_append(tree4) place slots 0/1/2 at p0/p0+1/p0+2 and slot 3 in the staged row, index
        // the contiguous 3-row prefix, and reuse row 1's rotated query for row 3.
        k::qsa_qk_norm_rope(ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q, ws.k, s);
        k::qsa_kv_append(st.kv, ws.k, ws.qkv + k::kQsaValueCol, k::kQsaQkvLd, io.positions, T, s,
                         true);
        k::indexer_prepare(ws.idx, io.positions, 3, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s);
        step_tree4_mirror_idx_row(ws.q_idx, 1, 3, s);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s);
        k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                         ws.attn_ws_bytes, ws.attn, s, k::kQsaQkvLd, true);
        linear(w.o, ws.attn, T, k::linear_gr_write(X, ws.inj), s);
        (void)layer_idx;
        return;
    }
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T,
                                  ws.q, ws.k, s);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                       st.block_keys, ws.q_idx, s);
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s);
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s);
    linear(w.o, ws.attn, T, k::linear_gr_write(X, ws.inj), s);
    (void)layer_idx;
}

void Forward::moe(const MoeWeights& w, std::int32_t l, float* X, const StepIo& io, hipStream_t s) {
    Workspace& ws   = *ctx_.ws;
    const std::int32_t T = io.T;
    const LayerWeights& L = ctx_.weights->layer(l);
    const auto* xq = reinterpret_cast<const std::uint16_t*>(ws.mix_bf16);
    QWeight router{w.router.data, k::GgmlType::F32, dims::kExperts, dims::kHidden,
                   std::uint32_t(dims::kHidden * sizeof(float)),
                   reinterpret_cast<const float*>(w.router.data)};
    linear(router, ws.mix_bf16, T, k::linear_store_f32(ws.router), s);
    QWeight sgate{w.shared_gate.data, k::GgmlType::F32, 1, dims::kHidden,
                  std::uint32_t(dims::kHidden * sizeof(float)),
                  reinterpret_cast<const float*>(w.shared_gate.data)};
    linear(sgate, ws.mix_bf16, T, k::linear_store_f32(ws.shexp_gate), s);
    linear(w.shared_gate_w, ws.mix_bf16, T, k::linear_store_bf16(ws.shared_h), s);
    linear(w.shared_up_w, ws.mix_bf16, T, k::linear_store_bf16(ws.shared_up), s);
    debug_rms("gguf.shGateN", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
              dims::kSharedInter, true, s);
    {
        static bool dumped = false;
        if (!dumped) {
            dumped = true;
            debug_dump("gguf_shgate", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
                       std::size_t(dims::kSharedInter) * 2, s);
            debug_dump("gguf_mix", ws.mix_bf16 + std::size_t(T - 1) * dims::kHidden,
                       std::size_t(dims::kHidden) * 2, s);
        }
    }
    debug_rms("gguf.shUpN", ws.shared_up + std::size_t(T - 1) * dims::kSharedInter,
              dims::kSharedInter, true, s);
    k::dflash_swiglu(ws.shared_h, ws.shared_up, T, dims::kSharedInter, ws.shared_h, s);
    debug_rms("gguf.shHidN", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
              dims::kSharedInter, true, s);
    linear(w.shared_down_w, ws.shared_h, T, k::linear_store_f32(ws.y_shared), s);

    k::IqExperts ke{};
    ke.gate = L.experts.gate;
    ke.up = L.experts.up;
    ke.down = L.experts.down;
    ke.gate_type = io::GgmlType(static_cast<std::uint32_t>(L.experts.gate_type));
    ke.up_type   = io::GgmlType(static_cast<std::uint32_t>(L.experts.up_type));
    ke.down_type = io::GgmlType(static_cast<std::uint32_t>(L.experts.down_type));
    ke.gate_row_bytes = L.experts.gate_row_bytes;
    ke.up_row_bytes = L.experts.up_row_bytes;
    ke.down_row_bytes = L.experts.down_row_bytes;
    ke.gate_expert_bytes = L.experts.gate_expert_bytes;
    ke.up_expert_bytes = L.experts.up_expert_bytes;
    ke.down_expert_bytes = L.experts.down_expert_bytes;
    if (io.pass == Pass::Prefill) {
        k::moe_prefill(xq, ws.router, dims::kRouterRows, ws.shexp_gate, T, ke, ws.y_shared,
                       ws.inj, X, ws.moe_prefill, true, s);
    } else {
        k::moe_route_decode(ws.router, dims::kRouterRows, ws.shexp_gate, xq, T, ws.moe_decode,
                            true, s);
        k::moe_up_decode(T, ke, ws.moe_decode, true, s);
        k::moe_down_combine_decode(T, ke, ws.y_shared, ws.inj, X, ws.moe_decode, true, s);
    }
    debug_rms("gguf.ySharedN", ws.y_shared + std::size_t(T - 1) * dims::kHidden, dims::kHidden,
              false, s);
    if (std::getenv("QWR_DEBUG_GR") != nullptr) {
        check(hipStreamSynchronize(s), "moe debug sync");
        float w[8] = {};
        check(hipMemcpy(w, ws.moe_decode.wts + std::size_t(T - 1) * dims::kTopK, sizeof(w),
                        hipMemcpyDeviceToHost),
              "moe debug wts");
        std::printf("[gr gguf.wtsN] %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", w[0], w[1],
                    w[2], w[3], w[4], w[5], w[6], w[7]);
    }
    debug_rms("gguf.XafterMoeN", ws.X + std::size_t(T - 1) * dims::kStreamHidden,
              dims::kStreamHidden, false, s);
}

void Forward::exl3_ple(const StepIo& io, hipStream_t s) {
    Workspace& ws = *ctx_.ws;
    const Exl3PleWeights& w = ctx_.exl3->ple();
    if (!ctx_.ple_rows || !w.present) return;
    static const bool prof = std::getenv("QWR_PLE_PROFILE") != nullptr;
    static hipEvent_t ev[5] = {};
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], s); };
    mark(0);
    if (ctx_.ple_exl3_bias != nullptr) {
        k::ple_dequant_exl3(ctx_.ple_rows, io.T, ctx_.ple_exl3_bias, ws.E, s);
    } else {
        k::ple_dequant(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, s);
    }
    mark(1);
    if (w.dense_f16) {
        // QWR_EXL3_V2: v2 stores PLE key/value as dense F16 [out][in] weights.
        const std::int32_t T = io.T;
        const k::QWeight wk{w.key_f16, k::GgmlType::F16, dims::kStreamHidden, dims::kHidden,
                            static_cast<std::uint32_t>(dims::kHidden) * 2u};
        const k::QWeight wv{w.value_f16, k::GgmlType::F16, dims::kHidden, dims::kHidden,
                            static_cast<std::uint32_t>(dims::kHidden) * 2u};
        linear(wk, ws.E, T, k::linear_store_bf16(ws.K), s);
        mark(2);
        linear(wv, ws.E, T, k::linear_store_bf16(ws.V), s);
    } else {
        exl3_linear(w.key, ws.E, io.T, k::linear_store_bf16(ws.K), s);
        mark(2);
        exl3_linear(w.value, ws.E, io.T, k::linear_store_bf16(ws.V), s);
    }
    mark(3);
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data,
                               ctx_.ple_conv_f32};
    const bool tree4 = (io.T == 4 || io.T == 6) && step_tree4_verify();
    k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
               /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s, tree4);
    mark(4);
    if (prof && io.pass == Pass::Prefill) {
        (void)hipStreamSynchronize(s);
        float t[4];
        for (int i = 0; i < 4; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[ple] T=%d dequant=%.2f key=%.2f value=%.2f mix=%.2f ms\n", io.T, t[0], t[1],
                    t[2], t[3]);
    }
}

namespace {

// QWR_W12_MB_ATTN_GDN_T8=1 (default OFF): fused GDN verify prologue (conv + gating + record in one
// launch) for T = 2..8. Fixes the master path when unset or 0.
bool attn_gdn_t8() {
    static const bool on = [] {
        const char* v = std::getenv("QWR_W12_MB_ATTN_GDN_T8");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

void Forward::exl3_gdn(std::int32_t l, const StepIo& io, hipStream_t s) {
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const Exl3GdnWeights& w = ctx_.exl3->layer(l).gdn;
    const std::int32_t gi   = dims::gdn_index(l);
    const std::int32_t T    = io.T;
    static const bool prof = std::getenv("QWR_GDN_PROFILE") != nullptr;
    static hipEvent_t ev[10] = {};
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], s); };
    mark(0);
    static const int c14_gdn_pre_fuse = [] {
        const char* v = std::getenv("QWR_C14_GDN_PRE_FUSE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    static const bool sup8_gdn_qkvz = [] {
        const char* v = std::getenv("QWR_SUP8_GDN_QKVZ");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const bool gdn_qkvz_pair = [] {
        const char* v = std::getenv("QWR_GDN_QKVZ_PAIR");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool qkvz_pair_ok =
        gdn_qkvz_pair && T >= 2 && T <= 6 && io.pass != Pass::Prefill && w.qkv.mul1 &&
        w.z.mul1 && !w.qkv.half_k && !w.z.half_k && w.qkv.k_bits == 5 && w.z.k_bits == 5 &&
        w.qkv.k == dims::kHidden && w.z.k == dims::kHidden &&
        w.qkv.n == dims::kGdnConvChannels && w.z.n == dims::kGdnValueDim;
    if (qkvz_pair_ok) {
        k::exl3_gdn_qkvz_cb2_pair(ws.mix_bf16, T, exl3_view(w.qkv), exl3_view(w.z), w.ab.data,
                                  ws.ab, ws.qkvz, dims::kGdnQkvzRows, ws.linear_ws,
                                  ws.linear_ws_bytes, s);
        mark(1);
        mark(2);
        mark(3);
    } else if (c14_gdn_pre_fuse > 0 && T == 4 && io.pass != Pass::Prefill && w.qkv.k == dims::kHidden &&
        w.z.k == dims::kHidden && w.qkv.k_bits == w.z.k_bits && w.qkv.k_bits >= 5 &&
        w.qkv.n == dims::kGdnConvChannels) {
        k::exl3_gdn_pre_c14(ws.mix_bf16, T, exl3_view(w.qkv), exl3_view(w.z), w.ab.data, ws.qkvz,
                            dims::kGdnQkvzRows, ws.ab, ws.linear_ws, ws.linear_ws_bytes,
                            c14_gdn_pre_fuse >= 2, s);
        mark(1);
        mark(2);
        mark(3);
    } else {
        if (sup8_gdn_qkvz && T >= 2 && T <= 8 && w.qkv.k_bits == w.z.k_bits && w.qkv.k_bits >= 5 &&
            w.qkv.n == dims::kGdnConvChannels) {
            k::exl3_gdn_qkvz_sup8(ws.mix_bf16, T, exl3_view(w.qkv), exl3_view(w.z), ws.qkvz,
                                  dims::kGdnQkvzRows, ws.linear_ws, ws.linear_ws_bytes, s);
            mark(1);
        } else {
            {
                auto ep   = k::linear_store_bf16(ws.qkvz);
                ep.out_ld = dims::kGdnQkvzRows;
                exl3_linear(w.qkv, ws.mix_bf16, T, ep, s);
            }
            mark(1);
            {
                auto ep   = k::linear_store_bf16(ws.qkvz + dims::kGdnConvChannels);
                ep.out_ld = dims::kGdnQkvzRows;
                exl3_linear(w.z, ws.mix_bf16, T, ep, s);
            }
        }
        mark(2);
        linear(f32_weight(w.ab, 2 * dims::kGdnValueHeads, dims::kHidden), ws.mix_bf16, T,
               k::linear_store_f32(ws.ab), s);
        mark(3);
    }
    switch (io.pass) {
    case Pass::Prefill:
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi), st.gdn_conv(gi), ws.conv_out, T,
                            s);
        mark(4);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        mark(5);
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi), st.gdn_recurrent(gi),
                       ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        mark(6);
        break;
    case Pass::Decode:
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out,
                           s);
        mark(4);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        mark(5);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(),
                                ws.core, s);
        mark(6);
        break;
    case Pass::Verify:
        if (attn_gdn_t8() && T >= 2 && T <= 8) {
            // QWR_W12_MB_ATTN_GDN_T8=1: conv + gating + record in one launch; the state tile is
            // loaded once and stepped across all T columns in registers, and conv_out / g / beta
            // never round-trip through VRAM. Every record plane the fold consumes is unchanged.
            // QWR_MTP_TREE4/TREE6: runs chain from slot 0 and forks sibling slots back to post-slot-0.
            const bool tree4 = (io.T == 4 || io.T == 6) && step_tree4_verify();
            k::gdn_verify_fused(ws.qkvz, w.conv.data, ws.ab, w.A_log.data, w.dt_bias.data,
                                st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core,
                                s, tree4);
        } else {
            k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(), gi, st.gdn_control(),
                               st.gdn_records(), T, ws.conv_out, s);
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
            k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi,
                                    st.gdn_control(), st.gdn_records(), T, ws.core, s);
        }
        mark(4);
        break;
    }
    mark(7);
    static const bool sup12_gdn_norm_rot = [] {
        const char* v = std::getenv("QWR_SUP12_GDN_NORM_ROT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (sup12_gdn_norm_rot && io.pass != Pass::Prefill && T >= 1 && T <= 8) {
        const auto kw_out         = exl3_view(w.out);
        const std::size_t xr_b    = k::exl3_dense_xr_bytes(kw_out, T);
        const std::size_t part_b  = k::exl3_dense_part_bytes(kw_out, T);
        if (xr_b + part_b <= ws.linear_ws_bytes) {
            auto* base   = static_cast<std::uint8_t*>(ws.linear_ws);
            auto* xr_out = reinterpret_cast<std::uint16_t*>(base);
            auto* part_o = reinterpret_cast<float*>(base + xr_b);
            k::gdn_out_norm_rot_exl3(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                                     w.norm.data, kw_out.suh, xr_out, T, s);
            mark(8);
            if (k::exl3_dense_gemv_had8_supported(kw_out, T)) {
                k::exl3_dense_gemv_had8(xr_out, T, kw_out, k::linear_gr_write(ws.X, ws.inj), part_o,
                                        s);
            } else {
                k::exl3_dense_gemv(xr_out, T, kw_out, part_o, s);
                k::exl3_dense_out_had(part_o, T, kw_out, k::linear_gr_write(ws.X, ws.inj), s);
            }
        } else {
            k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                            w.norm.data, ws.normed, T, s);
            mark(8);
            exl3_linear(w.out, ws.normed, T, k::linear_gr_write(ws.X, ws.inj), s);
        }
    } else {
        k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, w.norm.data,
                        ws.normed, T, s);
        mark(8);
        exl3_linear(w.out, ws.normed, T, k::linear_gr_write(ws.X, ws.inj), s);
    }
    mark(9);
    if (prof && io.pass == Pass::Decode) {
        (void)hipStreamSynchronize(s);
        float t[9];
        for (int i = 0; i < 9; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[gdn.dec] T=%d qkv=%.3f z=%.3f ab=%.3f conv=%.3f gate=%.3f recur=%.3f "
                    "norm=%.3f out=%.3f ms\n",
                    T, t[0], t[1], t[2], t[3], t[4], t[5], t[7], t[8]);
    }
    if (prof && io.pass == Pass::Verify) {
        (void)hipStreamSynchronize(s);
        float t[9];
        for (int i = 0; i < 9; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[gdn.ver] T=%d qkv=%.3f z=%.3f ab=%.3f prologue=%.3f norm=%.3f out=%.3f "
                    "ms\n",
                    T, t[0], t[1], t[2], t[3], t[7], t[8]);
    }
    if (prof && io.pass == Pass::Prefill) {
        (void)hipStreamSynchronize(s);
        float t[8];
        for (int i = 0; i < 8; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[gdn] T=%d qkv=%.2f z=%.2f ab=%.2f conv=%.2f gate=%.2f recur=%.2f norm=%.2f "
                    "out=%.2f ms\n",
                    T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    }
    {
        static bool dumped = false;
        if (!dumped) {
            dumped = true;
            debug_dump("exl3_qkvz", ws.qkvz, std::size_t(T) * dims::kGdnQkvzRows * 2, s);
            debug_dump("exl3_core", ws.core, std::size_t(T) * dims::kGdnValueDim * 2, s);
            debug_dump("exl3_normed", ws.normed, std::size_t(T) * dims::kGdnValueDim * 2, s);
        }
    }
    debug_rms("exl3.XafterGdnN", ws.X + std::size_t(T - 1) * dims::kStreamHidden,
              dims::kStreamHidden, false, s);
}

void Forward::exl3_qsa(const Exl3QsaWeights& w, std::int32_t cache, float* X, const StepIo& io,
                       hipStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const std::int32_t T    = io.T;
    const std::int32_t max_blocks = io.pass == Pass::Prefill
                                        ? std::max<std::int32_t>(1, (io.last_position + 1) / 4)
                                        : ctx_.state->max_blocks();
    static const bool prof = std::getenv("QWR_QSA_PROFILE") != nullptr;
    static hipEvent_t ev[11] = {};
    static int qsa_prof_done = 0;
    if (prof && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof) (void)hipEventRecord(ev[i], s); };
    auto report = [&]() {
        if (prof && (io.pass == Pass::Decode || io.pass == Pass::Verify)) {
            (void)hipStreamSynchronize(s);
            float t[9];
            for (int i = 0; i < 9; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
            std::printf("[qsa.dec] T=%d q=%.3f k=%.3f v=%.3f idx=%.3f rope=%.3f prep=%.3f topk=%.3f "
                        "attn=%.3f out=%.3f ms\n",
                        T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]);
        }
        if (prof && io.pass == Pass::Prefill) {
            (void)hipStreamSynchronize(s);
            float t[8];
            for (int i = 0; i < 8; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
            std::printf("[qsa] T=%d q=%.2f k=%.2f v=%.2f idx=%.2f rope=%.2f prep=%.2f topk=%.2f "
                        "attn=%.2f ms\n",
                        T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
        }
    };
    mark(0);
    exl3_linear(w.q, ws.mix_bf16, T, k::linear_store_bf16(ws.q_stage), s);
    mark(1);
    static const bool qsa_kv_cb2 = [] {
        const char* v = std::getenv("QWR_QSA_KV_CB2");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool qsa_kvi_fuse = [] {
        const char* v = std::getenv("QWR_SUP7_QSA_KVI_FUSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool kv_cb2_ok =
        qsa_kv_cb2 && T >= 2 && T <= 8 && w.k.mul1 && w.v.mul1 && !w.k.half_k && !w.v.half_k &&
        w.k.k_bits == 5 && w.v.k_bits == 5 && w.k.k == dims::kHidden && w.v.k == dims::kHidden &&
        w.k.n == dims::kQsaKvHeads * dims::kQsaHeadDim &&
        w.v.n == dims::kQsaKvHeads * dims::kQsaHeadDim;
    if (kv_cb2_ok) {
        k::exl3_qsa_kv_cb2_sup(ws.mix_bf16, T, exl3_view(w.k), exl3_view(w.v), ws.k, ws.attn,
                               ws.linear_ws, ws.linear_ws_bytes, s);
        mark(2);
        mark(3);
        exl3_linear(w.idx_qk, ws.mix_bf16, T, k::linear_store_bf16(ws.idx), s);
        mark(4);
    } else if (qsa_kvi_fuse && T >= 2 && T <= 8 && w.k.k_bits >= 5 &&
               w.k.k_bits == w.v.k_bits && w.k.k_bits == w.idx_qk.k_bits &&
               w.k.k == dims::kHidden && w.v.k == dims::kHidden &&
               w.idx_qk.k == dims::kHidden) {
        k::exl3_qsa_kvi_sup7(ws.mix_bf16, T, exl3_view(w.k), exl3_view(w.v), exl3_view(w.idx_qk),
                             ws.k, ws.attn, ws.idx, ws.linear_ws, ws.linear_ws_bytes, s);
        mark(2);
        mark(3);
        mark(4);
    } else {
        exl3_linear(w.k, ws.mix_bf16, T, k::linear_store_bf16(ws.k), s);
        mark(2);
        exl3_linear(w.v, ws.mix_bf16, T, k::linear_store_bf16(ws.attn), s);
        mark(3);
        // HF/EXL3 stores the indexer as [4*128 query | 1*128 key], which is exactly ws.idx's layout.
        exl3_linear(w.idx_qk, ws.mix_bf16, T, k::linear_store_bf16(ws.idx), s);
        mark(4);
    }

    // One pass over the three projection outputs: norm+RoPE the query, norm+RoPE+Q4_0 the keys,
    // Q4_0 the values straight into the paged cache. No packed qkv buffer is materialized; the
    // attention gate is read from ws.q_stage (ld 8192) instead.
    const bool tree4 = (io.T == 4 || io.T == 6) && step_tree4_verify();
    const bool dense_all = T <= 16 && qsa_all_dense_pos(io.last_position);
    if (tree4) {
        // QWR_SUP7_TREE4_FAST=1: pass tree4=true directly to qsa_qk_norm_rope_kv_append_split so
        // staged sibling rows go straight to k_tree/v_tree on the first pass.
        // QWR_W20_QSA6=1 (T == 6): same single-pass tree staging, plus sibling-aliased indexer
        // score/select (rows 4 and 5 reuse row 1, so the two mirror launches are not needed here).
        // QWR_W20_CTX=1 (T == 6): same sibling-aliased indexer score/select with a grouped four-row
        // block-key scan; the mirror launches are also skipped here (rows 4,5 q_idx are unused).
        static const bool tree4_fast = [] {
            const char* v = std::getenv("QWR_SUP7_TREE4_FAST");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool w20_qsa6  = T == 6 && k::w20_qsa6_enabled();
        const bool w20_ctx   = T == 6 && k::w20_ctx_enabled();
        const bool tree_stage = tree4_fast || w20_qsa6;
        const std::int32_t chain_rows = (T == 6) ? 4 : 3;
        const bool stage = T == 4 && k::indexer_tree4_enabled();
        const bool dense_fuse = dense_all && !stage;
        if (dense_fuse) {
            k::qsa_qk_norm_rope_kv_append_split_dense(
                st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k,
                dims::kQsaKvHeads * dims::kQsaHeadDim, ws.attn,
                dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data, io.positions,
                T, ws.q, ws.k, s, tree_stage, ws.idx, w.idx_k_norm.data, st.ring, st.block_keys,
                chain_rows);
        } else {
            k::qsa_qk_norm_rope_kv_append_split(
                st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k,
                dims::kQsaKvHeads * dims::kQsaHeadDim, ws.attn,
                dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data, io.positions,
                T, ws.q, ws.k, s, tree_stage);
        }
        if (!tree_stage) {
            k::qsa_kv_append(st.kv, ws.k, ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim,
                             io.positions, T, s, true);
        }
        mark(5);
        if (!dense_fuse) {
            if (stage) {
                k::indexer_prepare_tree4(ws.idx, io.positions, w.idx_q_norm.data,
                                         w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx, s);
            } else if (dense_all) {
                k::indexer_prepare_dense(ws.idx, io.positions, chain_rows, w.idx_k_norm.data,
                                         st.ring, st.block_keys, s);
            } else if (T == 4 && d18_qsa_enabled()) {
                k::indexer_prepare_tree4_alias(ws.idx, io.positions, w.idx_q_norm.data,
                                               w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx,
                                               s);
            } else {
                k::indexer_prepare(ws.idx, io.positions, chain_rows, w.idx_q_norm.data,
                                   w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx, s);
                if (!w20_qsa6 && !w20_ctx) {
                    step_tree4_mirror_idx_row(ws.q_idx, 1, chain_rows, s);
                    if (T == 6) step_tree4_mirror_idx_row(ws.q_idx, 1, 5, s);
                }
            }
        }
        mark(6);
        if (!dense_all) {
            k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks,
                                  ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s,
                                  stage ? st.ring : nullptr, w20_qsa6, w20_ctx);
        }
        mark(7);
        k::qsa_attention(st.kv, ws.q, ws.q_stage, io.positions, ws.selected, ws.counts, T,
                         ws.attn_ws, ws.attn_ws_bytes, ws.attn, s, dims::kQsaQProjRows, true);
        mark(8);
        if (!(io.pass != Pass::Prefill &&
              k::exl3_dense_linear_had8(ws.attn, T, exl3_view(w.o),
                                        k::linear_gr_write(X, ws.inj), ws.linear_ws,
                                        ws.linear_ws_bytes, s))) {
            exl3_linear(w.o, ws.attn, T, k::linear_gr_write(X, ws.inj), s);
        }
        mark(9);
        report();
        return;
    }
    if (dense_all) {
        k::qsa_qk_norm_rope_kv_append_split_dense(
            st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k, dims::kQsaKvHeads * dims::kQsaHeadDim,
            ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data,
            io.positions, T, ws.q, ws.k, s, false, ws.idx, w.idx_k_norm.data, st.ring,
            st.block_keys, T);
    } else {
        k::qsa_qk_norm_rope_kv_append_split(
            st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k, dims::kQsaKvHeads * dims::kQsaHeadDim,
            ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data,
            io.positions, T, ws.q, ws.k, s);
    }
    mark(5);
    if (!dense_all) {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s);
    }
    mark(6);
    if (!dense_all) {
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s);
    }
    mark(7);
    k::qsa_attention(st.kv, ws.q, ws.q_stage, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, dims::kQsaQProjRows);
    mark(8);
    if (!(io.pass != Pass::Prefill &&
          k::exl3_dense_linear_had8(ws.attn, T, exl3_view(w.o), k::linear_gr_write(X, ws.inj),
                                    ws.linear_ws, ws.linear_ws_bytes, s))) {
        exl3_linear(w.o, ws.attn, T, k::linear_gr_write(X, ws.inj), s);
    }
    mark(9);
    report();
}

void Forward::exl3_moe(const Exl3MoeWeights& w, float* X, const StepIo& io, hipStream_t s,
                       bool router_gate_done) {
    Workspace& ws   = *ctx_.ws;
    const std::int32_t T = io.T;
    static const bool prof = std::getenv("QWR_MOE_DEC_PROFILE") != nullptr;
    static const bool pre_prof = std::getenv("QWR_MOE_PREFILL_PROFILE") != nullptr;
    const bool prof_on = (prof && io.pass != Pass::Prefill) || (pre_prof && io.pass == Pass::Prefill);
    static hipEvent_t ev[9] = {};
    if (prof_on && ev[0] == nullptr) {
        for (auto& e : ev) (void)hipEventCreate(&e);
    }
    auto mark = [&](int i) { if (prof_on) (void)hipEventRecord(ev[i], s); };
    mark(0);
    // QWR_ROUTER_BF16 binds the router as BF16; the T=1 wide kernel keeps the exact per-lane
    // order, so its logits are bit-identical to the f32 path with either weight format.
    // The SUP6 shared expert only reads mix_bf16 and its own weights.
    // Its partial output is first consumed by down_combine. No overlap
    // for other shared paths, which can alias the generic linear scratch.
    static const bool dual = [] {
        const char* v = std::getenv("QWR_ASTRA_DUAL");
        return v && std::atoi(v) == 1 && !std::getenv("QWR_DEBUG_GR");
    }();
    const bool ready = dual && T == 4 && io.pass == Pass::Verify && !prof_on &&
                       ctx_.bg_stream && ctx_.bg_stream != s && bg_fork_ && bg_join_;
    if (ready) check(hipEventRecord(bg_fork_, s), "shared input ready");
    const bool router_bf16 = w.router_bf16.valid();
    const QWeight router_w =
        router_bf16 ? bf16_weight(w.router_bf16, dims::kExperts, dims::kHidden)
                    : f32_weight(w.router, dims::kExperts, dims::kHidden);
    static const bool router_gate_fuse = [] {
        const char* v = std::getenv("QWR_SUP7_ROUTER_GATE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool c14_router_topk_fuse = [] {
        const char* v = std::getenv("QWR_C14_ROUTER_TOPK_FUSE");
        if (v == nullptr || v[0] == '\0' || std::atoi(v) == 0) return false;
        const char* eqk = std::getenv("QWR_MOE_EQ4_K");
        const char* eqm = std::getenv("QWR_MOE_EQ4_MASS");
        return (eqk == nullptr || eqk[0] == '\0') && (eqm == nullptr || eqm[0] == '\0');
    }();
    bool router_wide = false;
    bool gate_fused  = false;
    bool topk_fused  = false;
    if (router_gate_done) {
        // Computed by gr_dense_f16_fused_router_gate in the preceding mlp_gr read.
        router_wide = true;
        gate_fused  = true;
    } else if (router_wide_enabled() && T == 1) {
        router_wide = k::router_gemv_wide(router_w, ws.mix_bf16, ws.router, s);
    } else if (c14_router_topk_fuse && T >= 2 && T <= 6 && io.pass != Pass::Prefill) {
        topk_fused = k::router_gate_topk_batch(router_w, w.shared_gate.data, ws.mix_bf16, T,
                                               ws.router, ws.shexp_gate, ws.exl3_moe.idx,
                                               ws.exl3_moe.wts, ws.exl3_moe.sh_gate, s);
        gate_fused  = topk_fused;
        router_wide = topk_fused;
    } else if (router_gate_fuse && T >= 2 && T <= 6 && io.pass != Pass::Prefill) {
        gate_fused = k::router_gate_batch(router_w, w.shared_gate.data, ws.mix_bf16, T, ws.router,
                                          ws.shexp_gate, s);
        router_wide = gate_fused;
    }
    if (!router_wide) {
        linear(router_w, ws.mix_bf16, T, k::linear_store_f32(ws.router), s);
    }
    mark(1);
    // QWR_SHEXP_BW (default off): one decode row fans the shared-expert gate/up/down GEMVs out
    // over 32/32/8 k slices (the routed T=1 split-K recipe) so the 2.36 MB 6-bit weight stream is
    // covered by ~1k warps instead of a few hundred, with all slice loads issued before the first
    // fdot2. The SwiGLU/down-rotate epilogue runs in the last-arriving gate/up slice and the down
    // out_had is folded into the combine call below. Only the fp32 partial grouping changes.
    static const bool shexp_bw_env = [] {
        const char* v = std::getenv("QWR_SHEXP_BW");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool shexp_bw_tn_env = [] {
        const char* v = std::getenv("QWR_SHEXP_BW_TN");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool shexp_shape_ok =
        ws.exl3_shared_t1.ctr != nullptr &&
        w.shared_gate_w.k_bits == w.shared_up_w.k_bits && w.shared_gate_w.k == dims::kHidden &&
        w.shared_gate_w.n == dims::kSharedInter && w.shared_up_w.k == dims::kHidden &&
        w.shared_up_w.n == dims::kSharedInter && w.shared_down_w.k == dims::kSharedInter &&
        w.shared_down_w.n == dims::kHidden;
    static const bool shexp_sup6_env = [] {
        const char* v = std::getenv("QWR_SUP6_SHARED_FUSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool shexp_sup6 =
        shexp_sup6_env && shexp_shape_ok && w.shared_gate_w.k_bits >= 5 &&
        w.shared_down_w.k_bits >= 5 &&
        (io.pass == Pass::Decode || io.pass == Pass::Verify) && T >= 2 && T <= 8;
    const bool shexp_bw =
        !shexp_sup6 && shexp_shape_ok &&
        ((shexp_bw_env && io.pass == Pass::Decode && T == 1) ||
         (shexp_bw_tn_env && (io.pass == Pass::Decode || io.pass == Pass::Verify) && T >= 1 &&
          T <= 4));
    std::int32_t shared_t1_dn_slices = 0;
    const bool overlap = shexp_sup6 && ready;
    static const bool c14_moe_horiz_env = [] {
        const char* v = std::getenv("QWR_C14_MOE_HORIZ");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const bool w20_moe6_env = [] {
        const char* v = std::getenv("QWR_W20_MOE6");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool moe_horiz =
        c14_moe_horiz_env && shexp_sup6 && !overlap && T == 4 && io.pass == Pass::Verify &&
        w.shared_gate_w.k_bits == 6 && w.shared_up_w.k_bits == 6 && w.shared_down_w.k_bits == 6 &&
        k::exl3_trellis_layout() == k::kExl3TrellisLayoutStrip &&
        w.experts.gate.k_bits <= 4 && w.experts.down.k_bits <= 4;
    // QWR_W20_MOE6=1 (default OFF): exact T=6 horizontal shared+routed verify MoE. Same fused
    // up/down kernels as the T=4 C14 horizontal path with Tokens=6, shared slices kept at the
    // deployed sup6 geometry (8 up / 2 down) so every partial sums in the same fp32 order.
    const bool moe_horiz6 =
        w20_moe6_env && shexp_shape_ok && !overlap && T == 6 && io.pass == Pass::Verify &&
        w.shared_gate_w.k_bits == 6 && w.shared_up_w.k_bits == 6 && w.shared_down_w.k_bits == 6 &&
        k::exl3_trellis_layout() == k::kExl3TrellisLayoutStrip &&
        w.experts.gate.k_bits <= 4 && w.experts.down.k_bits <= 4;
    const k::Exl3Experts ex = exl3_experts(w.experts);
    // QWR_C26_SHARED_VERIFY_FUSE=1 (default OFF): T=4 shared+routed verify horizontal fusion.
    // The shared 5-bit mul1 gate/up rows run inside the routed WMMA verify up launch (inline
    // SwiGLU last-arrival epilogue) and the shared down rows inside the routed down launch; the
    // old 3-launch SUP6 path remains the fallback and bit-parity reference.
    static const bool c26_shared_verify_env = [] {
        const char* v = std::getenv("QWR_C26_SHARED_VERIFY_FUSE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool shv_ok =
        c26_shared_verify_env && shexp_sup6 && !overlap && !moe_horiz && !moe_horiz6 && T == 4 &&
        io.pass == Pass::Verify && ws.shared_h != nullptr &&
        ws.exl3_shared_t1.part_gu != nullptr && ws.exl3_shared_t1.part_down != nullptr &&
        ws.exl3_shared_t1.ctr != nullptr &&
        k::exl3_moe_shared_verify_ok(ex, exl3_view(w.shared_gate_w), exl3_view(w.shared_up_w),
                                     exl3_view(w.shared_down_w));
    k::Exl3SharedVerifyArgs shv{};
    if (shv_ok) {
        shv.gate = exl3_view(w.shared_gate_w);
        shv.up   = exl3_view(w.shared_up_w);
        shv.down = exl3_view(w.shared_down_w);
        shv.ws   = ws.exl3_shared_t1;
        shv.act  = ws.shared_h;
    }
    if (moe_horiz) {
        if (!gate_fused) k::gr_gate_f32(w.shared_gate.data, ws.mix_bf16, T, ws.shexp_gate, s);
        mark(2);
        mark(3);
        mark(4);
        mark(5);
        mark(6);
    } else if (moe_horiz6) {
        if (!gate_fused) k::gr_gate_f32(w.shared_gate.data, ws.mix_bf16, T, ws.shexp_gate, s);
        mark(2);
        mark(3);
        mark(4);
        mark(5);
        mark(6);
    } else if (shexp_sup6) {
        if (!gate_fused) k::gr_gate_f32(w.shared_gate.data, ws.mix_bf16, T, ws.shexp_gate, s);
        mark(2);
        if (shv_ok) {
            shared_t1_dn_slices = 2;
        } else {
            const auto shared_stream = overlap ? ctx_.bg_stream : s;
            if (overlap) check(hipStreamWaitEvent(shared_stream, bg_fork_, 0), "shared wait input");
            shared_t1_dn_slices = k::exl3_shared_sup6_pre(
                reinterpret_cast<const Bf16*>(ws.mix_bf16), T, exl3_view(w.shared_gate_w),
                exl3_view(w.shared_up_w), exl3_view(w.shared_down_w), ws.shared_h,
                ws.exl3_shared_t1, shared_stream);
            if (overlap) check(hipEventRecord(bg_join_, shared_stream), "shared output ready");
        }
        mark(3);
        mark(4);
        mark(5);
        mark(6);
    } else if (shexp_bw) {
        mark(2);
        shared_t1_dn_slices = k::exl3_shared_tn_pre(
            reinterpret_cast<const Bf16*>(ws.mix_bf16), T, w.shared_gate.data,
            exl3_view(w.shared_gate_w), exl3_view(w.shared_up_w), exl3_view(w.shared_down_w),
            reinterpret_cast<std::uint16_t*>(ws.shared_h), ws.exl3_shared_t1, ws.shexp_gate, s);
        // The three launches are not separable from here; keep every marker recorded so the
        // profiler reads valid timestamps (sg = whole fused block, su/swig/sd = 0).
        mark(3);
        mark(4);
        mark(5);
        mark(6);
    } else {
        if (!gate_fused) k::gr_gate_f32(w.shared_gate.data, ws.mix_bf16, T, ws.shexp_gate, s);
        mark(2);
        exl3_linear(w.shared_gate_w, ws.mix_bf16, T, k::linear_store_bf16(ws.shared_h), s);
        mark(3);
        exl3_linear(w.shared_up_w, ws.mix_bf16, T, k::linear_store_bf16(ws.shared_up), s);
        mark(4);
        debug_rms("exl3.shGateN", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
                  dims::kSharedInter, true, s);
        {
            static bool dumped = false;
            if (!dumped) {
                dumped = true;
                debug_dump("exl3_shgate", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
                           std::size_t(dims::kSharedInter) * 2, s);
                debug_dump("exl3_mix", ws.mix_bf16 + std::size_t(T - 1) * dims::kHidden,
                           std::size_t(dims::kHidden) * 2, s);
            }
        }
        debug_rms("exl3.shUpN", ws.shared_up + std::size_t(T - 1) * dims::kSharedInter,
                  dims::kSharedInter, true, s);
        k::dflash_swiglu(ws.shared_h, ws.shared_up, T, dims::kSharedInter, ws.shared_h, s);
        mark(5);
        exl3_linear(w.shared_down_w, ws.shared_h, T, k::linear_store_f32(ws.y_shared), s);
        mark(6);
    }
    if (io.phase_ticks && T == 1) step_tick(io.phase_ticks + 2, s);
    debug_rms("exl3.shHidN", ws.shared_h + std::size_t(T - 1) * dims::kSharedInter,
              dims::kSharedInter, true, s);

    static const bool route_direct = [] {
        const char* v = std::getenv("QWR_MOE_ROUTE_DIRECT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (topk_fused) {
        // Already computed inside router_gate_topk_batch.
    } else if (io.pass == Pass::Prefill) {
        // Prefill keeps the counts histogram/memset (its work list consumes it).
        k::moe_route_prefill(ws.router, dims::kRouterRows, ws.shexp_gate, T, ws.exl3_moe.idx,
                             ws.exl3_moe.wts, ws.exl3_moe.sh_gate, ws.exl3_moe.counts, s);
    } else if (route_direct) {
        k::moe_route_topk(ws.router, dims::kRouterRows, ws.shexp_gate, T, ws.exl3_moe.idx,
                          ws.exl3_moe.wts, ws.exl3_moe.sh_gate, s);
    } else {
        k::moe_route_prefill(ws.router, dims::kRouterRows, ws.shexp_gate, T, ws.exl3_moe.idx,
                             ws.exl3_moe.wts, ws.exl3_moe.sh_gate, ws.exl3_moe.counts, s);
    }
    mark(7);
    if (io.phase_ticks && T == 1) step_tick(io.phase_ticks + 3, s);
    const auto* xq = reinterpret_cast<const Bf16*>(ws.mix_bf16);
    if (io.pass == Pass::Prefill) {
        k::exl3_moe_prefill(xq, T, ex, ws.y_shared, ws.inj, X, ws.exl3_moe, s);
    } else if (moe_horiz) {
        k::exl3_moe_up_decode_horiz(xq, T, ex, exl3_view(w.shared_gate_w),
                                    exl3_view(w.shared_up_w), ws.shared_h, ws.exl3_shared_t1,
                                    ws.exl3_moe, s);
        k::exl3_moe_down_combine_decode_horiz(T, ex, exl3_view(w.shared_down_w), ws.shared_h,
                                              ws.exl3_shared_t1, ws.y_shared, ws.inj, X,
                                              ws.exl3_moe, s);
    } else if (moe_horiz6) {
        k::exl3_moe_up_decode_horiz(xq, T, ex, exl3_view(w.shared_gate_w),
                                    exl3_view(w.shared_up_w), ws.shared_h, ws.exl3_shared_t1,
                                    ws.exl3_moe, s);
        k::exl3_moe_down_combine_decode_horiz(T, ex, exl3_view(w.shared_down_w), ws.shared_h,
                                              ws.exl3_shared_t1, ws.y_shared, ws.inj, X,
                                              ws.exl3_moe, s);
    } else {
        k::exl3_moe_up_decode(xq, T, ex, ws.exl3_moe, s, shv_ok ? &shv : nullptr);
        const bool fold_shared = shexp_bw || shexp_sup6;
        if (overlap) check(hipStreamWaitEvent(s, bg_join_, 0), "combine wait shared");
        k::exl3_moe_down_combine_decode(
            T, ex, ws.y_shared, ws.inj, X, ws.exl3_moe, s,
            fold_shared ? ws.exl3_shared_t1.part_down : nullptr, shared_t1_dn_slices,
            fold_shared ? exl3_view(w.shared_down_w).svh : nullptr, shv_ok ? &shv : nullptr);
    }
    mark(8);
    if (prof_on) {
        (void)hipStreamSynchronize(s);
        float t[8];
        for (int i = 0; i < 8; ++i) (void)hipEventElapsedTime(&t[i], ev[i], ev[i + 1]);
        std::printf("[moe.dec] T=%d router=%.2f sgate=%.2f sg=%.2f su=%.2f swig=%.2f sd=%.2f "
                    "route=%.2f experts=%.2f ms\n",
                    T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    }
    debug_rms("exl3.ySharedN", ws.y_shared + std::size_t(T - 1) * dims::kHidden, dims::kHidden,
              false, s);
    if (std::getenv("QWR_DEBUG_GR") != nullptr) {
        check(hipStreamSynchronize(s), "moe debug sync");
        float w[8] = {};
        check(hipMemcpy(w, ws.exl3_moe.wts + std::size_t(T - 1) * dims::kTopK, sizeof(w),
                        hipMemcpyDeviceToHost),
              "moe debug wts");
        std::printf("[gr exl3.wtsN] %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", w[0], w[1],
                    w[2], w[3], w[4], w[5], w[6], w[7]);
    }
    debug_rms("exl3.XafterMoeN", ws.X + std::size_t(T - 1) * dims::kStreamHidden,
              dims::kStreamHidden, false, s);
}

// QWR_W12_INF_MTPGRAPH: defined in step_kernels.cu and declared in step_graph.h; forward.cpp does
// not include step_graph.h, so the two entry points are re-declared here (same precedent as
// exl3_linear_cols below).
bool mtp_fc_rows_supported(std::int32_t groups, std::int32_t streams);
void mtp_fc_rows(Bf16* out, const Bf16* x, std::int32_t groups, std::int32_t streams, const Bf16* w,
                 std::int32_t n, std::int32_t k, hipStream_t s);

namespace {

// QWR_W12_CITADEL_PREFILL / QWR_W12_CP1_MTP_PREFILL (default OFF; either variable enables it):
// the two MTP merge projections are dense BF16 [2048][2048] matrices applied to T rows
// (fc_embedding, `streams` = 1) resp. T*kStreams rows (fc_hidden, `streams` = 4). They reach
// launch_float's gemv fallback because gemm_float_wmma only covers the StoreF32 epilogue, and
// gemv_float_kernel re-reads the whole 8 MiB matrix once per row: a 512-token prefill chunk paid
// 512 + 4*512 = 2560 sweeps (~20 GiB of weight traffic) inside a single MTP layer, which is the
// measured +93 ms MTP-on prefill penalty (1,635 -> 1,259 tok/s). mtp_fc_rows already keeps one
// accumulator per row `group` so one weight pass feeds every row of a launch, with the same
// lane-strided accumulation order and the same warp_sum tree as gemv_float_kernel, so its output
// is bit-identical per row. Its template caps a launch at kMtpFcMaxGroup = 8 groups, so walk the
// chunk in 8-group slices (the same slice-the-chunk shape dflash_context_materialize already
// uses for its 512-row prefill chunk). Traffic drops from 2560 sweeps to 512/8*2 = 128 sweeps.
constexpr std::int32_t kMtpFcGroupCap = 8;

bool mtp_fc_rows_chunked(Bf16* out, const Bf16* x, std::int32_t tokens, std::int32_t streams,
                         const Bf16* w, std::int32_t n, std::int32_t k, hipStream_t s) {
    if (tokens <= 0 || !mtp_fc_rows_supported(kMtpFcGroupCap, streams)) return false;
    // One token owns `streams` rows of the weight input and of the output.
    const std::size_t rows = static_cast<std::size_t>(streams);
    for (std::int32_t t0 = 0; t0 < tokens; t0 += kMtpFcGroupCap) {
        const std::int32_t g = std::min(kMtpFcGroupCap, tokens - t0);
        const std::size_t row0 = static_cast<std::size_t>(t0) * rows;
        mtp_fc_rows(out + row0 * static_cast<std::size_t>(n),
                    x + row0 * static_cast<std::size_t>(k), g, streams, w, n, k, s);
    }
    return true;
}

}  // namespace

void Forward::mtp_merge(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                        hipStream_t s) {
    Workspace& ws        = *ctx_.ws;
    const std::int32_t T = io.T;
    if (!ctx_.exl3) throw std::logic_error("mtp_merge: the EXL3 runtime is not loaded");
    if (!m.present ||
        (!m.fc_exl3 && (!m.fc_embedding.valid() || !m.fc_hidden.valid())) ||
        (m.fc_exl3 && (!m.fc_embedding_exl3.valid() || !m.fc_hidden_exl3.valid()))) {
        throw std::logic_error("mtp_merge: MTP weights are not loaded");
    }
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_merge: x_src may not alias X_mtp");
    const EmbeddingTable& table = ctx_.exl3->embedding();
    k::embed_gather(table.data, table.type, dims::kHidden, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.enorm.data, ws.emb_n, s);
    // QWR_W12_INF_MTPGRAPH (default OFF): fc_embedding / fc_hidden are one BF16 matrix each applied to
    // T (resp. T*kStreams) consecutive rows, and gemv_float_kernel re-reads the 8 MiB weight body once
    // per row. The fused pass below keeps one weight sweep per matrix with the identical per-row
    // accumulation order and warp tree, so mtp_e/mtp_h stay bit-identical. Unset/0 keeps the
    // historical per-row launches untouched.
    static const bool inf_mtpgraph = [] {
        const char* v = std::getenv("QWR_W12_INF_MTPGRAPH");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool fused = inf_mtpgraph && mtp_fc_rows_supported(T, 1) &&
                       mtp_fc_rows_supported(T, dims::kStreams);
    // QWR_W12_CITADEL_PREFILL / QWR_W12_CP1_MTP_PREFILL (default OFF): a wide prefill chunk keeps
    // one weight sweep per 8 rows instead of one sweep per row. Only T > kMtpFcGroupCap changes:
    // the decode / verify widths (T <= 8) keep their historical launches untouched.
    static const bool citadel_prefill = [] {
        const char* a = std::getenv("QWR_W12_CITADEL_PREFILL");
        const char* b = std::getenv("QWR_W12_CP1_MTP_PREFILL");
        return (a != nullptr && std::atoi(a) != 0) || (b != nullptr && std::atoi(b) != 0);
    }();
    static const bool c14_float_wmma = [] {
        const char* v = std::getenv("QWR_C14_FLOAT_WMMA");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool chunked = citadel_prefill && !(c14_float_wmma && T >= 16) && T > kMtpFcGroupCap &&
                         mtp_fc_rows_supported(kMtpFcGroupCap, 1) &&
                         mtp_fc_rows_supported(kMtpFcGroupCap, dims::kStreams);
    if (m.fc_exl3) {
        exl3_linear(m.fc_embedding_exl3, ws.emb_n, T, k::linear_store_bf16(ws.mtp_e), s);
    } else if (chunked && mtp_fc_rows_chunked(ws.mtp_e, ws.emb_n, T, 1, m.fc_embedding.data,
                                               dims::kHidden, dims::kHidden, s)) {
        // bit-identical fused sweep over the chunk
    } else if (fused) {
        mtp_fc_rows(ws.mtp_e, ws.emb_n, T, 1, m.fc_embedding.data, dims::kHidden, dims::kHidden, s);
    } else {
        linear(bf16_weight(m.fc_embedding, dims::kHidden, dims::kHidden), ws.emb_n, T,
               k::linear_store_bf16(ws.mtp_e), s);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.hnorm.data, ws.hid_n, s);
    if (m.fc_exl3) {
        // fc_hidden is applied per stream row; chunk tokens so the EXL3 row workspace stays within
        // the prefill-sized linear workspace (128 tokens = 512 rows).
        constexpr std::int32_t kChunkTokens = 128;
        for (std::int32_t t0 = 0; t0 < T; t0 += kChunkTokens) {
            const std::int32_t nt   = std::min(kChunkTokens, T - t0);
            const std::size_t off   = static_cast<std::size_t>(t0) * dims::kStreams * dims::kHidden;
            const std::size_t rows  = static_cast<std::size_t>(nt) * dims::kStreams;
            exl3_linear(m.fc_hidden_exl3, ws.hid_n + off, static_cast<std::int32_t>(rows),
                        k::linear_store_bf16(ws.mtp_h + off), s);
        }
    } else if (chunked && mtp_fc_rows_chunked(ws.mtp_h, ws.hid_n, T, dims::kStreams, m.fc_hidden.data,
                                               dims::kHidden, dims::kHidden, s)) {
        // bit-identical fused sweep over the chunk
    } else if (fused) {
        mtp_fc_rows(ws.mtp_h, ws.hid_n, T, dims::kStreams, m.fc_hidden.data, dims::kHidden,
                    dims::kHidden, s);
    } else {
        linear(bf16_weight(m.fc_hidden, dims::kHidden, dims::kHidden), ws.hid_n,
               T * dims::kStreams, k::linear_store_bf16(ws.mtp_h), s);
    }
    k::mtp_merge_streams(ws.mtp_h, ws.mtp_e, T, ws.X_mtp, s);
}

void Forward::mtp_attn_prep(const Exl3MtpWeights& m, const StepIo& io, hipStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const std::int32_t T    = io.T;
    const Exl3QsaWeights& w = m.layer.attn;
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    exl3_gr_read(m.layer.attn_gr, ws.X_mtp, T, ws.mix_bf16, s);
    // The EXL3 QSA path writes query|gate into ws.q_stage with stride kQsaQProjRows (8192).
    exl3_linear(w.q, ws.mix_bf16, T, k::linear_store_bf16(ws.q_stage), s);
    static const bool qsa_kv_cb2 = [] {
        const char* v = std::getenv("QWR_QSA_KV_CB2");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool qsa_kvi_fuse = [] {
        const char* v = std::getenv("QWR_SUP7_QSA_KVI_FUSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool c14_mtp_fast = [] {
        const char* v = std::getenv("QWR_C14_MTP_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool kv_cb2_ok =
        qsa_kv_cb2 && T >= 2 && T <= 8 && w.k.mul1 && w.v.mul1 && !w.k.half_k && !w.v.half_k &&
        w.k.k_bits == 5 && w.v.k_bits == 5 && w.k.k == dims::kHidden && w.v.k == dims::kHidden &&
        w.k.n == dims::kQsaKvHeads * dims::kQsaHeadDim &&
        w.v.n == dims::kQsaKvHeads * dims::kQsaHeadDim;
    if (kv_cb2_ok) {
        k::exl3_qsa_kv_cb2_sup(ws.mix_bf16, T, exl3_view(w.k), exl3_view(w.v), ws.k, ws.attn,
                               ws.linear_ws, ws.linear_ws_bytes, s);
        exl3_linear(w.idx_qk, ws.mix_bf16, T, k::linear_store_bf16(ws.idx), s);
    } else if (qsa_kvi_fuse && ((T >= 2 && T <= 6) || (c14_mtp_fast && T == 1)) &&
               w.k.k_bits >= 5 && w.k.k_bits == w.v.k_bits &&
               w.k.k_bits == w.idx_qk.k_bits && w.k.k == dims::kHidden &&
               w.v.k == dims::kHidden && w.idx_qk.k == dims::kHidden) {
        k::exl3_qsa_kvi_sup7(ws.mix_bf16, T, exl3_view(w.k), exl3_view(w.v), exl3_view(w.idx_qk),
                             ws.k, ws.attn, ws.idx, ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        exl3_linear(w.k, ws.mix_bf16, T, k::linear_store_bf16(ws.k), s);
        exl3_linear(w.v, ws.mix_bf16, T, k::linear_store_bf16(ws.attn), s);
        exl3_linear(w.idx_qk, ws.mix_bf16, T, k::linear_store_bf16(ws.idx), s);
    }
    const bool tree4 = (T == 4 || T == 6) && step_tree4_verify();
    static const bool tree4_fast = [] {
        const char* v = std::getenv("QWR_SUP7_TREE4_FAST");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool tree_stage = tree4 && (tree4_fast || (T == 6 && k::w20_qsa6_enabled()));
    const bool dense_all  = T <= 16 && qsa_all_dense_pos(io.last_position);
    const std::int32_t chain_rows = (T == 6) ? 4 : 3;
    const bool stage = T == 4 && k::indexer_tree4_enabled();
    const bool dense_fuse = dense_all && !(tree4 && stage);
    if (dense_fuse) {
        k::qsa_qk_norm_rope_kv_append_split_dense(
            st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k, dims::kQsaKvHeads * dims::kQsaHeadDim,
            ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data,
            io.positions, T, ws.q, ws.k, s, tree_stage, ws.idx, w.idx_k_norm.data, st.ring,
            st.block_keys, tree4 ? chain_rows : T);
    } else {
        k::qsa_qk_norm_rope_kv_append_split(
            st.kv, ws.q_stage, dims::kQsaQProjRows, ws.k, dims::kQsaKvHeads * dims::kQsaHeadDim,
            ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim, w.q_norm.data, w.k_norm.data,
            io.positions, T, ws.q, ws.k, s, tree_stage);
    }
    if (tree4 && !tree_stage) {
        k::qsa_kv_append(st.kv, ws.k, ws.attn, dims::kQsaKvHeads * dims::kQsaHeadDim, io.positions,
                         T, s, true);
    }
    if (tree4) {
        if (!dense_fuse) {
            if (stage) {
                k::indexer_prepare_tree4(ws.idx, io.positions, w.idx_q_norm.data,
                                         w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx, s);
            } else if (dense_all) {
                k::indexer_prepare_dense(ws.idx, io.positions, chain_rows, w.idx_k_norm.data,
                                         st.ring, st.block_keys, s);
            } else if (T == 4 && d18_qsa_enabled()) {
                k::indexer_prepare_tree4_alias(ws.idx, io.positions, w.idx_q_norm.data,
                                               w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx,
                                               s);
            } else {
                k::indexer_prepare(ws.idx, io.positions, chain_rows, w.idx_q_norm.data,
                                   w.idx_k_norm.data, st.ring, st.block_keys, ws.q_idx, s);
                step_tree4_mirror_idx_row(ws.q_idx, 1, chain_rows, s);
                if (T == 6) step_tree4_mirror_idx_row(ws.q_idx, 1, 5, s);
            }
        }
    } else if (!dense_fuse) {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s);
    }
}

void Forward::mtp_layer_kv_prep(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                                hipStream_t s) {
    mtp_merge(m, x_src, io, s);
    mtp_attn_prep(m, io, s);
}

void Forward::mtp_layer_prefill(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                                hipStream_t s) {
    // Only the MTP QSA cache/indexer state is needed for prefill; attention/O/MLP/MoE are unused.
    mtp_layer_kv_prep(m, x_src, io, s);
}

void Forward::mtp_layer_finish_single(const Exl3MtpWeights& m, float* x_inout, const StepIo& io,
                                      hipStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const Exl3QsaWeights& w = m.layer.attn;
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    const std::int32_t max_blocks = ctx_.state->max_blocks();
    if (!qsa_all_dense_pos(io.last_position)) {
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s);
    }
    k::qsa_attention(st.kv, ws.q, ws.q_stage, io.positions, ws.selected, ws.counts, 1,
                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s, dims::kQsaQProjRows);
    exl3_linear(w.o, ws.attn, 1, k::linear_gr_write(x_inout, ws.inj), s);
    if (io.phase_ticks) step_tick(io.phase_ticks, s);
    exl3_gr_read(m.layer.mlp_gr, x_inout, 1, ws.mix_bf16, s);
    if (io.phase_ticks) step_tick(io.phase_ticks + 1, s);
    exl3_moe(m.layer.moe, x_inout, io, s);
    if (io.phase_ticks) step_tick(io.phase_ticks + 4, s);
}

void Forward::mtp_layer(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                        hipStream_t s) {
    Workspace& ws        = *ctx_.ws;
    const std::int32_t T = io.T;
    mtp_merge(m, x_src, io, s);
    exl3_gr_read(m.layer.attn_gr, ws.X_mtp, T, ws.mix_bf16, s);
    exl3_qsa(m.layer.attn, kMtpCache, ws.X_mtp, io, s);
    exl3_gr_read(m.layer.mlp_gr, ws.X_mtp, T, ws.mix_bf16, s);
    exl3_moe(m.layer.moe, ws.X_mtp, io, s);
}

void Forward::mtp_final_mixer(const Exl3MtpWeights& m, const float* X, std::int32_t rows,
                              Bf16* mix_out, hipStream_t s) {
    exl3_final_mixer(m.mixer, X, rows, mix_out, s);
}

void Forward::exl3_layer(std::int32_t l, const StepIo& io, hipStream_t s, bool capture_dflash) {
    Workspace& ws = *ctx_.ws;
    const Exl3LayerWeights& L = ctx_.exl3->layer(l);
    // QWR_VA_RESIDENT=1: the PLE dequant + dense-F16 key/value projections only read the PLE rows
    // and their dedicated E/K/V buffers (dense F16 linear_q needs no ws.linear_ws), so they are
    // independent of layer 0 and can run on the aux stream while layer 0 executes on `s`. ple_mix
    // still runs at kPleLayer after layer 0's X result and the setup event are both ready. Skip
    // when the VRAM-cut arena aliases E/K/V with layer-0 scratch or on the prefill/profile paths.
    const bool ple_overlap =
        va_resident_enabled() && !va_vram_cut_enabled() && dims::kPleLayer == 1 &&
        ctx_.exl3 != nullptr && ctx_.exl3->ple().present && ctx_.exl3->ple().dense_f16 &&
        ctx_.ple_rows != nullptr && io.pass != Pass::Prefill && io.T >= 1 &&
        io.T <= dims::kMaxStepTokens && ctx_.aux_stream != nullptr && ctx_.aux_stream != s &&
        std::getenv("QWR_PLE_PROFILE") == nullptr;
    if (ple_overlap && l == 0) {
        const Exl3PleWeights& pw = ctx_.exl3->ple();
        auto& ev                  = ple_overlap_events();
        const hipStream_t as      = ctx_.aux_stream;
        check(hipEventRecord(ev.fork, s), "ple fork");
        check(hipStreamWaitEvent(as, ev.fork, 0), "ple wait fork");
        if (ctx_.ple_exl3_bias != nullptr) {
            k::ple_dequant_exl3(ctx_.ple_rows, io.T, ctx_.ple_exl3_bias, ws.E, as);
        } else {
            k::ple_dequant(ctx_.ple_rows, io.T, ctx_.ple_weight_scale, ws.E, as);
        }
        const k::QWeight wk{pw.key_f16, k::GgmlType::F16, dims::kStreamHidden, dims::kHidden,
                            static_cast<std::uint32_t>(dims::kHidden) * 2u};
        const k::QWeight wv{pw.value_f16, k::GgmlType::F16, dims::kHidden, dims::kHidden,
                            static_cast<std::uint32_t>(dims::kHidden) * 2u};
        linear(wk, ws.E, io.T, k::linear_store_bf16(ws.K), as);
        linear(wv, ws.E, io.T, k::linear_store_bf16(ws.V), as);
        check(hipEventRecord(ev.join, as), "ple join");
    }
    static const bool skip_gr   = std::getenv("QWR_SKIP_GR") != nullptr;
    static const bool skip_attn = std::getenv("QWR_SKIP_ATTN") != nullptr;
    static const bool skip_moe  = std::getenv("QWR_SKIP_MOE") != nullptr;
    static const bool kProfile = std::getenv("QWR_PROFILE_LAYER") != nullptr;
    // Zero-sync phase profiler: events are recorded on the stream and only read after the last
    // layer has been enqueued, so WDDM never stalls per layer. QWR_PROFILE_EV=1.
    static const bool kEvProfile = std::getenv("QWR_PROFILE_EV") != nullptr;
    static hipEvent_t ev_profile[256] = {};
    static bool ev_ready              = false;
    if (kEvProfile && !ev_ready) {
        for (auto& e : ev_profile) (void)hipEventCreate(&e);
        ev_ready = true;
    }
    static const bool kEvDec = std::getenv("QWR_PROFILE_EV_DEC") != nullptr;
    const bool ev_allowed =
        kEvProfile && (io.pass == Pass::Prefill ||
                       (kEvDec && (io.pass == Pass::Decode || io.pass == Pass::Verify)));
    bool capturing        = false;
    if (ev_allowed && l == 0) {
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        (void)hipStreamIsCapturing(s, &cs);
        capturing = cs != hipStreamCaptureStatusNone;
    }
    const bool ev_on = ev_allowed && !capturing && l < 42;
    const int evb    = l * 6;
    auto ev_rec     = [&](int i) {
        if (io.phase_ticks) step_tick(io.phase_ticks + evb + i, s);
        if (ev_on) (void)hipEventRecord(ev_profile[evb + i], s);
    };
    static double t_gr = 0.0, t_attn = 0.0, t_moe = 0.0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms  = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    ev_rec(0);
    static const bool dflash_turbo = [] {
        const char* v = std::getenv("QWR_SUP10_DFLASH_TURBO");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const std::int32_t dflash_slot =
        (capture_dflash && ctx_.dflash && ctx_.dflash->loaded())
            ? ctx_.dflash->tap_slot_for_layer(l)
            : -1;
    if (dflash_slot >= 0 && !dflash_turbo) {
        const std::int32_t row_off = std::max<std::int32_t>(0, io.T - ws.dflash_max_ctx_rows);
        k::dflash_capture_tap(ws.X, io.T, row_off, dflash_slot, ws.dflash_feat, s);
    }
    if (l == dims::kPleLayer) {
        if (ple_overlap) {
            check(hipStreamWaitEvent(s, ple_overlap_events().join, 0), "ple wait join");
            const Exl3PleWeights& pw = ctx_.exl3->ple();
            const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data,
                                       ctx_.ple_conv_f32};
            const bool tree4 = (io.T == 4 || io.T == 6) && step_tree4_verify();
            k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
                       /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s,
                       tree4);
        } else {
            exl3_ple(io, s);
        }
    }
    ev_rec(1);
    auto m0 = now();
    if (kProfile) check(hipStreamSynchronize(s), "profile sync");
    if (!skip_gr) exl3_gr_read(L.attn_gr, ws.X, io.T, ws.mix_bf16, s);
    if (dflash_slot >= 0 && dflash_turbo) {
        // QWR_SUP10_DFLASH_TURBO=1: tap the real GR-mixed BF16 hidden state (ws.mix_bf16)
        // instead of the unmixed 4-stream average of ws.X.
        const std::int32_t row_off = std::max<std::int32_t>(0, io.T - ws.dflash_max_ctx_rows);
        k::dflash_capture_tap_bf16(ws.mix_bf16, io.T, row_off, dflash_slot, ws.dflash_feat, s);
    }
    ev_rec(2);
    auto m1 = now();
    if (kProfile) check(hipStreamSynchronize(s), "profile sync");
    if (!skip_attn) {
        if (L.qsa) {
            exl3_qsa(L.attn, dims::qsa_index(l), ws.X, io, s);
        } else {
            exl3_gdn(l, io, s);
        }
    }
    ev_rec(3);
    auto m2 = now();
    if (kProfile) check(hipStreamSynchronize(s), "profile sync");
    bool router_gate_done = false;
    if (!skip_gr) {
        RouterGateFusionRequest rg{};
        const RouterGateFusionRequest* rg_req = nullptr;
        static const bool sup2_float_batch = [] {
            const char* v = std::getenv("QWR_SUP2_FLOAT_BATCH");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        static const bool router_gate_fuse = [] {
            const char* v = std::getenv("QWR_SUP7_ROUTER_GATE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        static const bool c14_router_topk_fuse = [] {
            const char* v = std::getenv("QWR_C14_ROUTER_TOPK_FUSE");
            if (v == nullptr || v[0] == '\0' || std::atoi(v) == 0) return false;
            const char* eqk = std::getenv("QWR_MOE_EQ4_K");
            const char* eqm = std::getenv("QWR_MOE_EQ4_MASS");
            return (eqk == nullptr || eqk[0] == '\0') && (eqm == nullptr || eqm[0] == '\0');
        }();
        static const bool router_gr_fuse = [] {
            const char* v = std::getenv("QWR_ROUTER_GR_FUSE");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        if (router_gr_fuse && !skip_moe && io.T == 4 && io.pass == Pass::Verify &&
            L.mlp_gr.dense_f16 &&
            L.moe.router_bf16.valid() && L.moe.shared_gate.data != nullptr &&
            ws.router != nullptr && ws.shexp_gate != nullptr && sup2_float_batch &&
            !router_gate_fuse && !c14_router_topk_fuse &&
            L.moe.router_bf16.count >= dims::kExperts * dims::kHidden &&
            (reinterpret_cast<std::uintptr_t>(L.moe.router_bf16.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(ws.mix_bf16) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(ws.router) & 15u) == 0) {
            rg.router_w      = L.moe.router_bf16.data;
            rg.shared_gate_w = L.moe.shared_gate.data;
            rg.router_out    = ws.router;
            rg.gate_out      = ws.shexp_gate;
            rg_req           = &rg;
        }
        exl3_gr_read(L.mlp_gr, ws.X, io.T, ws.mix_bf16, s, rg_req,
                     rg_req != nullptr ? &router_gate_done : nullptr);
    }
    ev_rec(4);
    auto m2b = now();
    if (kProfile) check(hipStreamSynchronize(s), "profile sync");
    if (!skip_moe) exl3_moe(L.moe, ws.X, io, s, router_gate_done);
    ev_rec(5);
    auto m3 = now();
    if (ev_on && l + 1 == dims::kLayers) {
        check(hipStreamSynchronize(s), "event profile sync");
        double t[5] = {};
        for (int i = 0; i < dims::kLayers; ++i) {
            for (int p = 0; p < 5; ++p) {
                float d = 0.0f;
                (void)hipEventElapsedTime(&d, ev_profile[i * 6 + p], ev_profile[i * 6 + p + 1]);
                t[p] += d;
            }
        }
        std::printf("[ev T=%d] ple=%.2f gr=%.2f attn=%.2f gr2=%.2f moe=%.2f sum=%.2f ms\n", io.T,
                    t[0], t[1], t[2], t[3], t[4], t[0] + t[1] + t[2] + t[3] + t[4]);
    }
    if (kProfile) {
        check(hipStreamSynchronize(s), "profile sync");
        t_gr += ms(m0, m1) + ms(m2, m2b);
        t_attn += ms(m1, m2);
        t_moe += ms(m2b, m3);
        std::printf("[prof L%02d] gr=%.2f attn=%.2f moe=%.2f\n", l, ms(m0, m1) + ms(m2, m2b),
                    ms(m1, m2), ms(m2b, m3));
        if (l + 1 == dims::kLayers) {
            std::printf("[prof step T=%d] gr=%.2f attn=%.2f moe=%.2f\n", io.T, t_gr, t_attn,
                        t_moe);
            t_gr = t_attn = t_moe = 0.0;
        }
    }
}

void Forward::layer(std::int32_t l, const StepIo& io, hipStream_t s, bool capture_dflash) {
    if (ctx_.exl3) {
        exl3_layer(l, io, s, capture_dflash);
        return;
    }
    Workspace& ws         = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    if (capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
        const std::int32_t slot = ctx_.dflash->tap_slot_for_layer(l);
        if (slot >= 0) {
            const std::int32_t row_off = std::max<std::int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            k::dflash_capture_tap(ws.X, io.T, row_off, slot, ws.dflash_feat, s);
        }
    }
    if (l == dims::kPleLayer) ple(io, s);
    gr_read(L.attn_gr, ws.X, io.T, ws.mix_bf16, s);
    if (L.qsa) {
        qsa(L.attn, dims::qsa_index(l), l, ws.X, io, s);
    } else {
        gdn(l, io, s);
    }
    gr_read(L.mlp_gr, ws.X, io.T, ws.mix_bf16, s);
    moe(L.moe, l, ws.X, io, s);
}

void Forward::all_layers(const StepIo& io, hipStream_t s,
                         const std::function<void(std::int32_t)>& after_layer) {
    for (std::int32_t l = 0; l < dims::kLayers; ++l) {
        layer(l, io, s, /*capture_dflash=*/true);
        if (after_layer) after_layer(l);
    }
}

void Forward::dflash_context_materialize(std::int32_t T, const std::int32_t* pos0_dev,
                                         const std::int32_t* valid_count_dev,
                                         std::int32_t pos0_host, hipStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize: DFlash2 is not loaded");
    }
    static const bool kProfile = std::getenv("QWR_PROFILE_LAYER") != nullptr;
    const auto p0 = std::chrono::steady_clock::now();
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const k::DFlashWeights& df = *ctx_.dflash;
    const k::DFlashConfig& cfg = df.config();
    const std::int32_t Tmat    = std::min(T, ws.dflash_max_ctx_rows);
    const std::int32_t pos_start = pos0_host + (T - Tmat);
    if (Tmat <= 0) return;
    // Materialize in 8-row slices: the drafter GEMV's dp4a fast path covers 2..8 rows and reads
    // each weight block once per slice. A 512-row chunk used to take the generic single-row path
    // and re-read every weight 512 times (measured 6.1 s per 512-token prefill chunk).
    constexpr std::int32_t kSlice = 8;
    for (std::int32_t t0 = 0; t0 < Tmat; t0 += kSlice) {
        const std::int32_t rows = std::min(kSlice, Tmat - t0);
        const hip_bfloat16* feat =
            ws.dflash_feat + std::size_t(t0) * k::kDflashNumTaps * k::kDflashHidden;
        hip_bfloat16* ctx = ws.dflash_ctx + std::size_t(t0) * k::kDflashHidden;
        hip_bfloat16* ctx_kv =
            ws.dflash_ctx_kv + std::size_t(t0) * 2 * k::kDflashKvDim;
        k::dflash_gemv_bf16(df.fc(), feat, rows, ctx, s);
        k::dflash_rmsnorm_bf16(ctx, df.hidden_norm(), rows, cfg.rms_norm_eps, ctx, s);
        for (std::int32_t l = 0; l < k::kDflashLayers; ++l) {
            const auto& L = df.layer(l);
            k::dflash_gemv_bf16_strided(L.k_proj, ctx, rows, ctx_kv, 2 * k::kDflashKvDim, s);
            k::dflash_gemv_bf16_strided(L.v_proj, ctx, rows, ctx_kv + k::kDflashKvDim, 2 * k::kDflashKvDim,
                                        s);
            k::dflash_context_kv_write(ctx_kv, L.k_norm, pos0_dev, valid_count_dev, rows,
                                       pos_start + t0, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                       st.dflash_k_ring(l), st.dflash_v_ring(l), s);
        }
    }
    if (kProfile) {
        check(hipStreamSynchronize(s), "profile dflash ctx");
        const auto p1 = std::chrono::steady_clock::now();
        std::printf("[prof dflash.ctx] T=%d %.2f ms\n", T,
                    std::chrono::duration<double, std::milli>(p1 - p0).count());
    }
}

void Forward::dflash_draft_block(const std::int32_t* anchor_dev, const std::int32_t* pos0_dev,
                                 const std::int32_t* add_count_dev, const std::uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, std::int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, hipStream_t s, bool sampled_wide) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    static const bool kProfile = std::getenv("QWR_PROFILE_LAYER") != nullptr;
    const auto q0 = std::chrono::steady_clock::now();
    Workspace& ws              = *ctx_.ws;
    ModelState& st             = *ctx_.state;
    const k::DFlashWeights& df = *ctx_.dflash;
    const k::DFlashConfig& cfg = df.config();
    static const bool dflash_turbo = [] {
        const char* v = std::getenv("QWR_SUP10_DFLASH_TURBO");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const std::int32_t df_slots_cfg = [] {
        const char* v = std::getenv("QWR_DF_SLOTS");
        if (v == nullptr || v[0] == '\0') return k::kDflashDraftSlots;
        return std::clamp<std::int32_t>(std::atoi(v), 2, k::kDflashDraftSlots);
    }();
    static const std::int32_t df_vocab_cfg = [] {
        const char* v = std::getenv("QWR_DF_DRAFT_VOCAB");
        if (v == nullptr || v[0] == '\0') return 0;
        std::int32_t n = std::clamp<std::int32_t>(std::atoi(v), 128, dims::kVocab);
        n -= n % 128;
        return (n > 0 && n < dims::kVocab) ? n : 0;
    }();
    const std::int32_t S       = dflash_turbo ? df_slots_cfg : k::kDflashDraftSlots;
    const std::int32_t B       = S + 1;
    const EmbeddingTable& et   = embedding_table();
    const k::DFMat table{static_cast<const std::uint8_t*>(et.data), map_df_type(et.type),
                         et.rows, et.cols, et.row_bytes, nullptr, nullptr};

    k::dflash_embed_block_table(table, anchor_dev, cfg.mask_token_id,
                                df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                                ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);
    // Single-launch evaluation: the head cannot absorb the draft layers (it consumes the last
    // layer's norm, and each layer is a 17-kernel serial chain of conv/attention/MLP dependencies).
    // Graph capture already removes the host launch cost, so the remaining lever is memory-level
    // parallelism inside the Q8 dp4a GEMV, which prefetches one weight chunk ahead.
    for (std::int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        k::dflash_gemv_bf16(L.attention_conv.kernel_projection, ws.dflash_n, B,
                            ws.dflash_conv_proj, s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        k::dflash_gemv_bf16(L.q_proj, ws.dflash_conv_in, B, ws.dflash_q, s);
        k::dflash_gemv_bf16(L.k_proj, ws.dflash_conv_in, B, ws.dflash_qk_tmp, s);
        k::dflash_gemv_bf16(L.v_proj, ws.dflash_conv_in, B, ws.dflash_vk_tmp, s);
        k::dflash_qk_norm_rope(ws.dflash_q, ws.dflash_qk_tmp, ws.dflash_vk_tmp, L.q_norm, L.k_norm,
                               ws.dflash_frontier, B, cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k,
                               ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s);
        k::dflash_gemv_bf16(L.o_proj, ws.dflash_attn_out, B, ws.dflash_sub_out, s);
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);
        k::dflash_gemv_bf16(L.mlp_conv.kernel_projection, ws.dflash_n, B, ws.dflash_conv_proj, s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        k::dflash_gemv_bf16(L.gate_proj, ws.dflash_conv_in, B, ws.dflash_mlp_gate, s);
        k::dflash_gemv_bf16(L.up_proj, ws.dflash_conv_in, B, ws.dflash_mlp_up, s);
        k::dflash_swiglu(ws.dflash_mlp_gate, ws.dflash_mlp_up, B, 6144, ws.dflash_mlp_h, s);
        k::dflash_gemv_bf16(L.down_proj, ws.dflash_mlp_h, B, ws.dflash_sub_out, s);
        const bool last = (l + 1 == k::kDflashLayers);
        const hip_bfloat16* next_norm = last ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    const auto qmid = [&] {
        if (kProfile) check(hipStreamSynchronize(s), "profile dflash layers");
        return std::chrono::steady_clock::now();
    }();
    // QWR_SPEC_SAMPLED=1 and temperature > 0 select the calibrated sampled path: keep the native
    // top-32 candidates and let the wide selector emit the plain sampler's top-20 q. Greedy
    // (temperature <= 0) and the default gate-off path stay on the legacy top-16 exact route.
    // `sampling_cfg` points at DEVICE memory (the selector kernels consume it), so the host
    // decision comes in as `sampled_wide`; dereferencing the config here would fault on the host.
    const bool spec_sampled =
        sampled_wide && sampling_cfg != nullptr && k::dflash_spec_sampled_enabled();
    float* wide_vals             = ws.dflash_wide_vals;
    std::int32_t* wide_ids       = ws.dflash_wide_ids;
    if (spec_sampled && (wide_vals == nullptr || wide_ids == nullptr)) {
        throw std::runtime_error("dflash_draft_block: missing wide draft-list scratch");
    }
    // Fuse the 166k-vocabulary head with the exact top-16: the head writes one sorted top-16 per
    // 128-column chunk and the merge produces the same ids/values the dense logits did.
    // QWR_TAIL_FUSE=0 (whole tail) or QWR_DFLASH_HEAD_FUSE=0 restores lm_head + topk16.
    static const bool kFuseHead = [] {
        const char* v = std::getenv("QWR_TAIL_FUSE");
        if (v != nullptr && std::atoi(v) == 0) return false;
        const char* d = std::getenv("QWR_DFLASH_HEAD_FUSE");
        return d == nullptr || std::atoi(d) != 0;
    }();
    bool fused_head = false;
    if (dflash_turbo && df_vocab_cfg > 0 && ctx_.exl3 && S <= 8) {
        auto ep   = k::linear_store_f32(ws.logits);
        ep.out_ld = df_vocab_cfg;
        k::exl3_linear_cols(ws.dflash_n, S, exl3_view(ctx_.exl3->lm_head()), df_vocab_cfg, ep,
                            ws.linear_ws, ws.linear_ws_bytes, s);
        if (spec_sampled) {
            k::dflash_topk32(ws.logits, S, df_vocab_cfg, nullptr, ws.dflash_topk_ws, wide_vals,
                             wide_ids, k::kDflashDraftSupportMax, s);
        } else {
            k::dflash_topk16(ws.logits, S, df_vocab_cfg, nullptr, ws.dflash_topk_ws,
                             ws.dflash_topk_vals, ws.dflash_topk_ids, s);
        }
        fused_head = true;
    } else if (ctx_.exl3 && kFuseHead && S <= 8) {
        const auto& head = ctx_.exl3->lm_head();
        if (head.n == dims::kVocab && (head.n % 128) == 0) {
            const std::int32_t tiles = head.n / 128;
            lm_head_topk(ws.dflash_n, S, ws.dflash_topk_ws, tiles, s);
            if (spec_sampled) {
                k::dflash_topk32_merge(ws.dflash_topk_ws, S, tiles, wide_vals, wide_ids, s);
            } else {
                k::dflash_topk16_merge(ws.dflash_topk_ws, S, tiles, ws.dflash_topk_vals,
                                       ws.dflash_topk_ids, s);
            }
            fused_head = true;
        }
    }
    if (!fused_head) {
        lm_head(ws.dflash_n, S, ws.logits, s);
        if (spec_sampled) {
            k::dflash_topk32(ws.logits, S, dims::kVocab, nullptr, ws.dflash_topk_ws, wide_vals,
                             wide_ids, k::kDflashDraftSupportMax, s);
        } else {
            k::dflash_topk16(ws.logits, S, dims::kVocab, nullptr, ws.dflash_topk_ws,
                             ws.dflash_topk_vals, ws.dflash_topk_ids, s);
        }
    }
    const auto qh = [&] {
        if (kProfile) check(hipStreamSynchronize(s), "profile dflash lm_head");
        return std::chrono::steady_clock::now();
    }();
    k::dflash_gemv(df.selector().hidden_projection, ws.dflash_n, S, ws.dflash_g, s);
    if (spec_sampled) {
        k::dflash_select_candidates_topk(wide_vals, wide_ids, k::kDflashDraftSupportMax,
                                         ws.dflash_g, df.selector().predecessor_codebook,
                                         df.selector().successor_codebook, anchor_dev,
                                         ws.dflash_frontier, seq_dev, sampling_cfg, S, drafts_out,
                                         dists_out, s);
    } else {
        k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                    df.selector().predecessor_codebook,
                                    df.selector().successor_codebook, anchor_dev,
                                    ws.dflash_frontier, seq_dev, sampling_cfg, S, drafts_out,
                                    dists_out, s);
    }
    if (kProfile) {
        check(hipStreamSynchronize(s), "profile dflash draft");
        const auto q1 = std::chrono::steady_clock::now();
        std::printf("[prof dflash.draft] layers=%.2f lm_head=%.2f topk+sel=%.2f ms\n",
                    std::chrono::duration<double, std::milli>(qmid - q0).count(),
                    std::chrono::duration<double, std::milli>(qh - qmid).count(),
                    std::chrono::duration<double, std::milli>(q1 - qh).count());
    }
}

// QWR_W12_MOON_SHORTHEAD: the MTP drafter's private lm_head over the first `n_cols` vocabulary
// rows. The target verifier always keeps the full dims::kVocab head, so truncating the proposal
// distribution q to a 128-multiple prefix is exact speculative sampling (q just stops proposing
// ids the shortlist cannot score; the residual branch still covers the full target support).
void lm_head_shortlist(const Exl3Weight& w, const Bf16* mix, std::int32_t rows, std::int32_t n_cols,
                       float* logits, void* workspace, std::size_t workspace_bytes,
                       hipStream_t s) {
    static const bool prof = std::getenv("QWR_PROFILE_HEAD") != nullptr;
    if (prof) check(hipStreamSynchronize(s), "profile shortlist start");
    const auto t0 = std::chrono::steady_clock::now();
    k::exl3_linear_cols(mix, rows, exl3_view(w), n_cols, k::linear_store_f32(logits), workspace,
                        workspace_bytes, s);
    if (prof) {
        check(hipStreamSynchronize(s), "profile shortlist end");
        const auto t1 = std::chrono::steady_clock::now();
        std::printf("[prof shortlist] rows=%d cols=%d %.2f ms\n", rows, n_cols,
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
}

}  // namespace qwr::model
