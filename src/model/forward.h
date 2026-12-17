#pragma once

// Qwen4-35B-A3B forward composition for qwengine-linux (Q4 blueprint §3.8, §5.7 QR6).
//
// 40 decoder layers, Pass::{Prefill,Decode,Verify}. Every launch goes to the caller's hipStream_t;
// nothing allocates and nothing synchronizes, so decode/verify bodies are hipGraph-capturable.
// Dense projections are QR2 `linear_q` over the GGUF blocks; GR follows QR4 `gr_*` (F32 streams);
// MoE/PLE/QSA call the QR3/QR4/QR5 areas.
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "model/weights.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <functional>

namespace qwr::kernels {
class DFlashWeights;
struct Exl3HeadChunk;
}

namespace qwr::model {

class ModelState;
class Exl3Weights;
struct Exl3Weight;
struct Exl3MixerWeights;
struct Exl3GrWeights;
struct Exl3GdnWeights;
struct Exl3QsaWeights;
struct Exl3MoeWeights;
struct Exl3LayerWeights;
struct Exl3MtpWeights;
struct Workspace;

using kernels::Bf16;
using kernels::QWeight;

enum class Pass : std::uint8_t { Prefill, Decode, Verify };

struct StepIo {
    std::int32_t T                 = 0;
    const std::int32_t* tokens     = nullptr;
    const std::int32_t* positions  = nullptr;
    Pass pass                      = Pass::Prefill;
    std::int32_t last_position     = 0;
    const std::int32_t* ple_history_dev = nullptr;
    std::int32_t ple_prev1         = dims::kEosToken;
    std::int32_t ple_prev2         = dims::kEosToken;
    std::uint64_t* phase_ticks     = nullptr;
};

// Optional T=4 verify fusion: the mlp GR read appends router + shared-expert gate to its persistent
// grid, writing router_out [4][256] and gate_out [4] so exl3_moe skips those two launches.
struct RouterGateFusionRequest {
    const Bf16* router_w      = nullptr;
    const float* shared_gate_w = nullptr;
    float* router_out         = nullptr;
    float* gate_out           = nullptr;
};

struct ForwardContext {
    const ModelWeights* weights    = nullptr;
    const Exl3Weights* exl3        = nullptr;  // when set, every projection uses the EXL3 kernels
    ModelState* state              = nullptr;
    Workspace* ws                  = nullptr;
    const std::uint8_t* ple_rows   = nullptr;
    float ple_weight_scale         = 1.0f;
    const void* ple_exl3_bias      = nullptr;  // device F16 [16][128]; set for exl3_ngram_trellis rows
    const float* ple_conv_f32      = nullptr;  // GGUF F16 ple_conv1d converted once at load
    hipStream_t bg_stream          = nullptr;
    hipStream_t aux_stream         = nullptr;
    const kernels::DFlashWeights* dflash = nullptr;
};

class Forward {
public:
    explicit Forward(const ForwardContext& ctx);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void set_workspace(Workspace& ws) noexcept { ctx_.ws = &ws; }

    void embed(const StepIo& io, hipStream_t s);
    void layer(std::int32_t l, const StepIo& io, hipStream_t s, bool capture_dflash = true);
    void all_layers(const StepIo& io, hipStream_t s,
                    const std::function<void(std::int32_t)>& after_layer = {});
    void final_mixer(const MixerWeights& w, const float* X, std::int32_t rows,
                     Bf16* mix_out, hipStream_t s);
    // Mode-agnostic final mixer (GGUF or EXL3) used by StepRunner.
    void final_mixer_auto(const float* X, std::int32_t rows, Bf16* mix_out, hipStream_t s);
    void lm_head(const Bf16* mix, std::int32_t rows, float* logits, hipStream_t s);
    // EXL3 raw-greedy verify tail: per-(row, 128-column) top-2 keys of the lm_head, no FP32
    // logits matrix. Caller combines them (step_greedy_verify_accept_chunks) or ignores them.
    void lm_head_argmax(const Bf16* mix, std::int32_t rows, kernels::Exl3HeadChunk* chunks,
                        hipStream_t s);
    [[nodiscard]] bool is_exl3() const noexcept { return ctx_.exl3 != nullptr; }

    void dflash_context_materialize(std::int32_t T, const std::int32_t* pos0_dev,
                                    const std::int32_t* valid_count_dev, std::int32_t pos0_host,
                                    hipStream_t s);
    // `sampling_cfg` is DEVICE memory (read by the selector kernels) and must never be dereferenced
    // on the host. `sampled_wide` is the host-side decision to keep the native top-32 candidate
    // list: the caller passes true only when the config's temperature is > 0 and
    // QWR_SPEC_SAMPLED is enabled (the forward code re-checks the gate). Default false keeps the
    // legacy top-16 extraction.
    void dflash_draft_block(const std::int32_t* anchor_dev, const std::int32_t* pos0_dev,
                            const std::int32_t* add_count_dev, const std::uint32_t* seq_dev,
                            const kernels::SamplingConfig* sampling_cfg, std::int32_t* drafts_out,
                            kernels::DraftDistribution* dists_out, hipStream_t s,
                            bool sampled_wide = false);

    // MTP draft layer (EXL3): e = fc_embedding(norm(embed(token))),
    // h = fc_hidden(norm(X_pre_mixer)) per stream, X_mtp = h + e, then one QSA+MoE decoder layer.
    void mtp_layer(const Exl3MtpWeights& m, const float* x_src, const StepIo& io, hipStream_t s);
    // KV/indexer-only front half of mtp_layer for a verify batch (T rows at consecutive positions).
    void mtp_layer_kv_prep(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                           hipStream_t s);
    // Attention+O+MLP for the single selected row stored at row 0 of q/q_stage/q_idx/inj.
    void mtp_layer_finish_single(const Exl3MtpWeights& m, float* x_inout, const StepIo& io,
                                 hipStream_t s);
    // Prefill-only variant: fills the MTP QSA cache and indexer state, no attention/O/MoE.
    void mtp_layer_prefill(const Exl3MtpWeights& m, const float* x_src, const StepIo& io,
                           hipStream_t s);
    void mtp_final_mixer(const Exl3MtpWeights& m, const float* X, std::int32_t rows, Bf16* mix_out,
                         hipStream_t s);

    hipStream_t fork_background(hipStream_t s);
    void join_background(hipStream_t s);
    [[nodiscard]] const ForwardContext& context() const noexcept { return ctx_; }

private:
    void linear(const QWeight& w, const Bf16* x, std::int32_t rows,
                const kernels::LinearEpilogueParams& ep, hipStream_t s);
    void gr_read(const GrWeights& w, const float* X, std::int32_t T, Bf16* mix_out,
                 hipStream_t s);
    void ple(const StepIo& io, hipStream_t s);
    void gdn(std::int32_t l, const StepIo& io, hipStream_t s);
    void qsa(const QsaWeights& w, std::int32_t cache, std::int32_t layer_idx, float* X,
             const StepIo& io, hipStream_t s);
    void moe(const MoeWeights& w, std::int32_t l, float* X, const StepIo& io, hipStream_t s);
    hipStream_t fork_aux(const StepIo& io, hipStream_t s);
    void join_aux(hipStream_t s);

    // EXL3 path (mirrors the GGUF methods above; the two never mix inside one runtime).
    [[nodiscard]] const EmbeddingTable& embedding_table() const;
    void exl3_linear(const Exl3Weight& w, const Bf16* x, std::int32_t rows,
                     const kernels::LinearEpilogueParams& ep, hipStream_t s);
    // Draft-head fast path: the target EXL3 lm_head, emitting only the exact per-128-column top-16
    // lists that dflash_topk16_merge() reduces. `tiles` is [rows][tiles_per_row][topk].
    void lm_head_topk(const Bf16* mix, std::int32_t rows, unsigned long long* tiles,
                      std::int32_t tiles_per_row, hipStream_t s);
    void exl3_gr_read(const Exl3GrWeights& w, const float* X, std::int32_t T, Bf16* mix_out,
                      hipStream_t s,
                      const RouterGateFusionRequest* router_gate_fuse = nullptr,
                      bool* router_gate_fused = nullptr);
    void exl3_ple(const StepIo& io, hipStream_t s);
    void exl3_gdn(std::int32_t l, const StepIo& io, hipStream_t s);
    void exl3_qsa(const Exl3QsaWeights& w, std::int32_t cache, float* X, const StepIo& io,
                  hipStream_t s);
    void exl3_moe(const Exl3MoeWeights& w, float* X, const StepIo& io, hipStream_t s,
                  bool router_gate_done = false);
    void exl3_layer(std::int32_t l, const StepIo& io, hipStream_t s, bool capture_dflash);
    void exl3_final_mixer(const Exl3MixerWeights& w, const float* X, std::int32_t rows,
                          Bf16* mix_out, hipStream_t s);
    void mtp_merge(const Exl3MtpWeights& m, const float* x_src, const StepIo& io, hipStream_t s);
    void mtp_attn_prep(const Exl3MtpWeights& m, const StepIo& io, hipStream_t s);

    ForwardContext ctx_;
    hipEvent_t bg_fork_ = nullptr;
    hipEvent_t bg_join_ = nullptr;
    bool bg_pending_    = false;
};

}  // namespace qwr::model
