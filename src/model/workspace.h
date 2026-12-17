#pragma once

// Activation buffers and kernel scratch for one forward invocation of up to `max_tokens` tokens.
// The GGUF graph keeps the residual/GR activations in F32 (QR4 `gr_*`), the projection outputs in
// BF16 (QR2 `linear_q`), and the MoE input as a BF16 view of the F32 mix.
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/exl3/exl3.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::model {

struct WorkspaceOptions {
    std::int32_t max_tokens = 512;
    std::int32_t logit_rows = 16;
    std::int32_t max_blocks = 32768;
    bool has_dflash         = false;
    bool has_exl3           = false;
    bool has_mtp            = false;
};

struct Workspace {
    WorkspaceOptions options;

    // QWR_W12_OV2_VRAM_CUT=1 aliases scratch buffers whose live ranges never overlap (see
    // model/workspace.cpp): Xn/gr_up/mix, E/K/V, gdn_ws, the GGUF MoE prefill/decode scratch and
    // the MTP drafter scratch share one phase arena; score_ws/attn_ws/logits share one region;
    // sample_ws == accept_ws. c_record and Xn_bf16 stay dedicated. Pointers stay valid; never
    // assume two pointers are disjoint under the flag. The default layout is unchanged.

    std::int32_t* tokens    = nullptr;  // [max_tokens + 1]
    std::int32_t* positions = nullptr;  // [max_tokens]
    std::uint32_t* seq      = nullptr;  // [4]

    // Residual streams and GR (F32 per QR4 gr.h).
    float* X              = nullptr;  // [T][4][2048]
    float* Xn             = nullptr;  // [T][8192]
    hip_bfloat16* Xn_bf16 = nullptr;  // [T][8192] linear_q input
    hip_bfloat16* lo_bf16 = nullptr;  // [T][256] up-projection input
    float* inj            = nullptr;  // [T][4]
    float* lo             = nullptr;  // [T][384] (rows 256..383 unused)
    float* mix            = nullptr;  // [T][2048] F32
    hip_bfloat16* mix_bf16 = nullptr; // [T][2048] MoE/linear input view
    hip_bfloat16* emb     = nullptr;  // [T][2048]
    float* gr_down        = nullptr;  // [T][260] prefill down_inject result
    float* gr_up          = nullptr;  // [T][8192] prefill up result

    // Optional MTP drafter (only allocated when has_mtp).
    hip_bfloat16* emb_n   = nullptr;  // [T][2048] embedding norm -> fc_embedding
    hip_bfloat16* mtp_e   = nullptr;  // [T][2048] fc_embedding output
    hip_bfloat16* hid_n   = nullptr;  // [T][8192] hidden norm -> fc_hidden (T*4 rows)
    hip_bfloat16* mtp_h   = nullptr;  // [T][8192] fc_hidden output
    float* X_mtp          = nullptr;  // [T][8192] fused MTP residual streams

    // GDN scratch (aliases the QSA scratch).
    hip_bfloat16* qkvz     = nullptr;  // [T][12288]
    float* ab              = nullptr;  // [T][64]
    hip_bfloat16* conv_out = nullptr;  // [T][8192]
    float* g               = nullptr;  // [T][32]
    float* beta            = nullptr;  // [T][32]
    hip_bfloat16* core     = nullptr;  // [T][4096]
    hip_bfloat16* normed   = nullptr;  // [T][4096]

    // QSA scratch.
    hip_bfloat16* qkv     = nullptr;  // [T][9216]
    hip_bfloat16* q_stage = nullptr;  // [T][8192]
    hip_bfloat16* q       = nullptr;  // [T][4096]
    hip_bfloat16* k     = nullptr;  // [T][512]
    hip_bfloat16* idx   = nullptr;  // [T][640]
    hip_bfloat16* q_idx = nullptr;  // [T][512]
    std::int32_t* selected = nullptr;  // [T][512]
    std::int32_t* counts   = nullptr;  // [T]
    hip_bfloat16* attn     = nullptr;  // [T][4096]

    // MoE.
    float* router          = nullptr;  // [T][256]
    float* shexp_gate      = nullptr;  // [T]
    hip_bfloat16* shared_h = nullptr;  // [T][512] gate
    hip_bfloat16* shared_up = nullptr; // [T][512] up
    float* y_shared        = nullptr;  // [T][2048]
    kernels::MoeDecodeWorkspace moe_decode{};
    kernels::MoePrefillWorkspace moe_prefill{};

    // PLE.
    hip_bfloat16* E        = nullptr;  // [T][2048]
    hip_bfloat16* K        = nullptr;  // [T][8192]
    hip_bfloat16* V        = nullptr;  // [T][2048]
    hip_bfloat16* c_record = nullptr;  // [T][8192]

    // EXL3 gated-residual scratch (only allocated for an EXL3 runtime).
    float* exl3_lo          = nullptr;  // [T][256] raw down -> silu(y/4)
    hip_bfloat16* exl3_lo_bf16 = nullptr;  // [T][256] up-projection input
    float* exl3_inject      = nullptr;  // [T][4] raw inject logits -> 2*sigmoid(z/4)
    kernels::Exl3MoeWorkspace exl3_moe{};
    kernels::Exl3SharedT1Workspace exl3_shared_t1{};  // QWR_SHEXP_BW scratch

    // Head.
    float* logits = nullptr;  // [logit_rows][248320]
    kernels::Exl3HeadChunk* head_chunks = nullptr;  // [kMaxStepTokens][248320/128]

    // DFlash2 (only when has_dflash).
    std::int32_t dflash_max_ctx_rows = 0;
    hip_bfloat16* dflash_feat     = nullptr;
    hip_bfloat16* dflash_ctx      = nullptr;
    hip_bfloat16* dflash_ctx_kv   = nullptr;
    hip_bfloat16* dflash_x        = nullptr;
    hip_bfloat16* dflash_n        = nullptr;
    hip_bfloat16* dflash_conv_proj = nullptr;
    hip_bfloat16* dflash_conv_in  = nullptr;
    hip_bfloat16* dflash_qkv      = nullptr;
    hip_bfloat16* dflash_q        = nullptr;
    hip_bfloat16* dflash_k        = nullptr;
    hip_bfloat16* dflash_v        = nullptr;
    hip_bfloat16* dflash_attn_out = nullptr;
    hip_bfloat16* dflash_sub_out  = nullptr;
    hip_bfloat16* dflash_mlp_gate = nullptr;
    hip_bfloat16* dflash_mlp_up   = nullptr;
    hip_bfloat16* dflash_mlp_h    = nullptr;
    hip_bfloat16* dflash_qk_tmp   = nullptr;
    hip_bfloat16* dflash_vk_tmp   = nullptr;
    float* dflash_attn_ws           = nullptr;
    unsigned long long* dflash_topk_ws = nullptr;
    float* dflash_topk_vals         = nullptr;
    std::int32_t* dflash_topk_ids   = nullptr;
    // Wide (top-32) candidate list of the calibrated sampled selector. Dedicated scratch: the
    // legacy top-16 extractor writes 16-wide rows even though the allocation above is 32 wide, so
    // the two shapes must never share storage.
    float* dflash_wide_vals         = nullptr;
    std::int32_t* dflash_wide_ids   = nullptr;
    float* dflash_g                 = nullptr;
    std::int32_t* dflash_frontier   = nullptr;
    std::int32_t* dflash_supp_ids   = nullptr;
    std::int32_t* dflash_supp_count = nullptr;
    float* dflash_supp_logits       = nullptr;

    // Kernel scratch.
    void* linear_ws = nullptr;   std::size_t linear_ws_bytes = 0;
    void* gdn_ws = nullptr;      std::size_t gdn_ws_bytes = 0;
    void* ple_ws = nullptr;      std::size_t ple_ws_bytes = 0;
    void* score_ws = nullptr;    std::size_t score_ws_bytes = 0;
    void* attn_ws = nullptr;     std::size_t attn_ws_bytes = 0;
    void* sample_ws = nullptr;   std::size_t sample_ws_bytes = 0;
    void* accept_ws = nullptr;   std::size_t accept_ws_bytes = 0;
};

class WorkspaceBuffer {
public:
    static std::size_t device_bytes(const WorkspaceOptions& options);
    static Workspace view(const WorkspaceOptions& options, void* memory, std::size_t bytes);
    static void initialize(const Workspace& workspace, hipStream_t stream);

    explicit WorkspaceBuffer(const WorkspaceOptions& options);
    WorkspaceBuffer(const WorkspaceBuffer&)            = delete;
    WorkspaceBuffer& operator=(const WorkspaceBuffer&) = delete;

    [[nodiscard]] Workspace& get() noexcept { return ws_; }
    [[nodiscard]] const Workspace& get() const noexcept { return ws_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

private:
    DeviceBuffer buffer_;
    Workspace ws_;
};

}  // namespace qwr::model
