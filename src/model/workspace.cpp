#include "model/workspace.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// QWR_W12_OV2_VRAM_CUT=1: one shared scratch arena for activation buffers whose live ranges never
// overlap (see carve()). Opt-in; the default layout below is byte-for-byte the frozen one.
bool ov2_vram_cut() {
    static const bool on = [] {
        const char* value = std::getenv("QWR_W12_OV2_VRAM_CUT");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return on;
}

struct Carver {
    unsigned char* base = nullptr;
    std::size_t off     = 0;
    template <class T>
    T* take(std::size_t count) {
        const std::size_t at = off;
        off = align_up(off + count * sizeof(T));
        return base ? reinterpret_cast<T*>(base + at) : nullptr;
    }
    void* bytes(std::size_t n) { return take<unsigned char>(n); }
};

Workspace carve(const WorkspaceOptions& o, unsigned char* base, std::size_t* total) {
    if (o.max_tokens < dims::kMaxStepTokens)
        throw std::invalid_argument("workspace max_tokens < kMaxStepTokens (" +
                                    std::to_string(dims::kMaxStepTokens) + ")");
    if (o.logit_rows < dims::kMaxStepTokens)
        throw std::invalid_argument("workspace logit_rows < kMaxStepTokens (" +
                                    std::to_string(dims::kMaxStepTokens) + ")");
    const std::size_t T = std::size_t(o.max_tokens);
    const bool cut      = ov2_vram_cut();
    // EXL3 checkpoints never touch the GGUF-only GR staging (ws.lo/lo_bf16/gr_down) or the packed
    // QSA buffer (they write query|gate straight into ws.q_stage). Under the VRAM cut those are
    // simply not carved. GGUF keeps every buffer.
    const bool gguf = !o.has_exl3;
    Carver c{base};
    Workspace w;
    w.options = o;
    w.tokens    = c.take<std::int32_t>(T + 1);
    w.positions = c.take<std::int32_t>(T);
    w.seq       = c.take<std::uint32_t>(4);

    w.X        = c.take<float>(T * dims::kStreamHidden);
    if (!cut) w.Xn = c.take<float>(T * dims::kStreamHidden);
    w.Xn_bf16  = c.take<hip_bfloat16>(T * dims::kStreamHidden);
    if (!cut || gguf) w.lo_bf16 = c.take<hip_bfloat16>(T * dims::kGrLowRankPadded);
    w.inj      = c.take<float>(T * dims::kStreams);
    if (!cut || gguf) w.lo = c.take<float>(T * 384);
    if (!cut) w.mix = c.take<float>(T * dims::kHidden);
    w.mix_bf16 = c.take<hip_bfloat16>(T * dims::kHidden);
    w.emb      = c.take<hip_bfloat16>(T * dims::kHidden);
    if (!cut || gguf) w.gr_down = c.take<float>(T * dims::kGrDownInjectRows);
    if (!cut) w.gr_up = c.take<float>(T * dims::kStreamHidden);

    // Shared cut arena. Lifetimes on the single step stream: Xn/gr_up/mix and the PLE staging are
    // consumed by the GR/final-mixer/PLE code before the GDN prefill or the GGUF MoE scratch runs;
    // the MTP drafter scratch runs only after the last model layer and its final mixer. The arena
    // therefore holds the largest participating phase instead of their sum. Within the MTP decode
    // phase the merge inputs and X_mtp stay disjoint: mtp_merge_streams reads the former while
    // writing the latter.
    unsigned char* pool        = nullptr;
    std::size_t mtp_small_bytes = 0;
    if (cut) {
        const std::size_t gdn_bytes = kernels::gdn_prefill_workspace_bytes(o.max_tokens);
        const std::size_t ple_bytes =
            T * (2 * std::size_t(dims::kHidden) + std::size_t(dims::kStreamHidden)) *
            sizeof(hip_bfloat16);
        const std::size_t moe_dec = gguf ? kernels::moe_decode_workspace_bytes() : 0;
        const std::size_t moe_pf =
            gguf ? kernels::moe_prefill_workspace_bytes(o.max_tokens) : 0;
        const std::size_t stream_bytes = T * std::size_t(dims::kStreamHidden) * sizeof(float);
        const std::size_t main_scratch =
            2 * align_up(stream_bytes) + align_up(T * std::size_t(dims::kHidden) * sizeof(float));
        mtp_small_bytes =
            o.has_mtp ? T * (2 * std::size_t(dims::kHidden) + 2 * std::size_t(dims::kStreamHidden)) *
                            sizeof(hip_bfloat16)
                      : 0;
        const std::size_t mtp_total =
            o.has_mtp ? mtp_small_bytes + T * std::size_t(dims::kStreamHidden) * sizeof(float) : 0;
        const std::size_t pool_bytes =
            std::max({gdn_bytes, ple_bytes, moe_dec, moe_pf, mtp_total, main_scratch});
        pool = static_cast<unsigned char*>(c.bytes(pool_bytes));

        auto at = [&](std::size_t off) -> unsigned char* { return pool ? pool + off : nullptr; };

        // Xn / gr_up / mix are written and consumed inside one GR (or final-mixer) call; the next
        // layer's GDN prefill may overwrite them, and the MTP drafter runs after the final mixer.
        w.Xn   = reinterpret_cast<float*>(at(0));
        w.gr_up = reinterpret_cast<float*>(at(align_up(stream_bytes)));
        w.mix  = reinterpret_cast<float*>(at(2 * align_up(stream_bytes)));

        w.gdn_ws       = pool;
        w.gdn_ws_bytes = gdn_bytes;
        if (gguf) {
            if (pool) w.moe_decode = kernels::make_moe_decode_workspace(pool);
            if (pool) w.moe_prefill = kernels::make_moe_prefill_workspace(pool, o.max_tokens);
        }

        // PLE dequant staging (E, K, V); consumed inside the single PLE layer, so it may share the
        // arena with the prefill scratch. c_record must survive to the end-of-step verify fold and
        // stays a dedicated buffer.
        const std::size_t emb_bytes =
            T * std::size_t(dims::kHidden) * sizeof(hip_bfloat16);
        const std::size_t hid_bytes =
            T * std::size_t(dims::kStreamHidden) * sizeof(hip_bfloat16);
        w.E = reinterpret_cast<hip_bfloat16*>(at(0));
        w.K = reinterpret_cast<hip_bfloat16*>(at(align_up(emb_bytes)));
        w.V = reinterpret_cast<hip_bfloat16*>(at(align_up(emb_bytes) + align_up(hid_bytes)));

        if (o.has_mtp) {
            // MTP merge inputs stay disjoint from X_mtp: mtp_merge_streams writes X_mtp while it
            // reads mtp_h/mtp_e.
            std::size_t off = 0;
            w.emb_n = reinterpret_cast<hip_bfloat16*>(at(off)); off = align_up(off + emb_bytes);
            w.mtp_e = reinterpret_cast<hip_bfloat16*>(at(off)); off = align_up(off + emb_bytes);
            w.hid_n = reinterpret_cast<hip_bfloat16*>(at(off)); off = align_up(off + hid_bytes);
            w.mtp_h = reinterpret_cast<hip_bfloat16*>(at(off)); off = align_up(off + hid_bytes);
            // X_mtp's storage overlaps gr_up/mix. The rows=1 final-mixer writes land at the head of
            // Xn/gr_up/mix and never cover X_mtp row 0, and the full-row prefill mixer runs before
            // X_mtp is first written.
            w.X_mtp = reinterpret_cast<float*>(at(off));
        }
    } else if (o.has_mtp) {
        w.emb_n = c.take<hip_bfloat16>(T * dims::kHidden);
        w.mtp_e = c.take<hip_bfloat16>(T * dims::kHidden);
        w.hid_n = c.take<hip_bfloat16>(T * dims::kStreamHidden);
        w.mtp_h = c.take<hip_bfloat16>(T * dims::kStreamHidden);
        w.X_mtp = c.take<float>(T * dims::kStreamHidden);
    }

    const std::size_t mixer_base = c.off;
    w.qkvz     = c.take<hip_bfloat16>(T * dims::kGdnQkvzRows);
    w.ab       = c.take<float>(T * dims::kGdnValueHeads * 2);
    w.conv_out = c.take<hip_bfloat16>(T * dims::kGdnConvChannels);
    w.g        = c.take<float>(T * dims::kGdnValueHeads);
    w.beta     = c.take<float>(T * dims::kGdnValueHeads);
    w.core     = c.take<hip_bfloat16>(T * dims::kGdnValueDim);
    w.normed   = c.take<hip_bfloat16>(T * dims::kGdnValueDim);
    const std::size_t gdn_end = c.off;
    c.off = mixer_base;
    if (!cut || gguf) w.qkv = c.take<hip_bfloat16>(T * dims::kQsaQkvRows);
    w.q_stage = c.take<hip_bfloat16>(T * dims::kQsaQProjRows);
    w.q       = c.take<hip_bfloat16>(T * dims::kQsaAttnOut);
    w.k       = c.take<hip_bfloat16>(T * dims::kQsaKvHeads * dims::kQsaHeadDim);
    w.idx     = c.take<hip_bfloat16>(T * dims::kIndexerRows);
    w.q_idx   = c.take<hip_bfloat16>(T * dims::kIndexerHeads * dims::kIndexerHeadDim);
    w.selected = c.take<std::int32_t>(T * dims::kIndexerTopBlocks);
    w.counts  = c.take<std::int32_t>(T);
    w.attn    = c.take<hip_bfloat16>(T * dims::kQsaAttnOut);
    const std::size_t qsa_end = c.off;
    c.off = std::max({c.off, gdn_end, qsa_end});

    auto carve_router = [&] {
        w.router     = c.take<float>(T * dims::kRouterRows);
        w.shexp_gate = c.take<float>(T);
        w.shared_h   = c.take<hip_bfloat16>(T * dims::kSharedInter);
        w.shared_up  = c.take<hip_bfloat16>(T * dims::kSharedInter);
        w.y_shared   = c.take<float>(T * dims::kHidden);
    };
    auto carve_scores = [&] {
        if (cut) {
            // logits, the indexer score matrix and the QSA split/union scratch never hold live data at
            // the same time inside one step (scores -> attention -> lm_head), so they share one region.
            const std::size_t logit_bytes =
                std::size_t(o.logit_rows) * dims::kVocab * sizeof(float);
            const std::size_t score_bytes =
                kernels::indexer_score_workspace_bytes(o.max_tokens, o.max_blocks);
            const std::size_t attn_bytes = kernels::qsa_attention_workspace_bytes(o.max_tokens);
            unsigned char* region = static_cast<unsigned char*>(
                c.bytes(std::max({logit_bytes, score_bytes, attn_bytes})));
            w.logits      = reinterpret_cast<float*>(region);
            w.score_ws    = region;
            w.score_ws_bytes = score_bytes;
            w.attn_ws     = region;
            w.attn_ws_bytes  = attn_bytes;
        } else {
            w.logits = c.take<float>(std::size_t(o.logit_rows) * dims::kVocab);
        }
    };
    // QSA/GDN and the expert FFN are consecutive phases, including in the MTP
    // layer. No QSA row or score survives the attention output projection.
    // Keep residuals, injectors, PLE records, shared counters and linear
    // scratch outside the overlap. DFlash uses a different lifetime model.
    static const bool arena_requested = [] {
        const char* v = std::getenv("QWR_ASTRA_ARENA");
        return v && std::atoi(v) == 1;
    }();
    const bool arena = arena_requested && cut && o.has_exl3 && !o.has_dflash;
    if (arena) {
        carve_scores();
        const std::size_t attn_end = c.off;
        c.off = mixer_base;
        carve_router();
        const auto bytes = kernels::exl3_moe_workspace_bytes(o.max_tokens);
        // The atomic last-arrival counters at the tail of the expert arena
        // must always stay zero between calls. Reserve at least the entire
        // one-token layout beyond attention, even for tiny prefill limits.
        const auto reusable = bytes - kernels::exl3_moe_workspace_bytes(1);
        if (attn_end > c.off + reusable) c.off = attn_end - reusable;
        void* moe = c.bytes(bytes);
        if (base) w.exl3_moe = kernels::make_exl3_moe_workspace(moe, o.max_tokens);
    } else {
        carve_router();
    }
    if (!cut) {
        void* p = c.bytes(kernels::moe_decode_workspace_bytes());
        if (base) w.moe_decode = kernels::make_moe_decode_workspace(p);
    }
    if (!cut) {
        void* p = c.bytes(kernels::moe_prefill_workspace_bytes(o.max_tokens));
        if (base) w.moe_prefill = kernels::make_moe_prefill_workspace(p, o.max_tokens);
    }

    if (!cut) {
        w.E = c.take<hip_bfloat16>(T * dims::kHidden);
        w.K = c.take<hip_bfloat16>(T * dims::kStreamHidden);
        w.V = c.take<hip_bfloat16>(T * dims::kHidden);
    }
    w.c_record = c.take<hip_bfloat16>(T * dims::kStreamHidden);
    if (!arena) carve_scores();

    if (o.has_exl3) {
        w.exl3_lo        = c.take<float>(T * dims::kGrLowRankPadded);
        w.exl3_lo_bf16   = c.take<hip_bfloat16>(T * dims::kGrLowRankPadded);
        w.exl3_inject    = c.take<float>(T * dims::kStreams);
        // Raw-greedy verify tail: one top-2 pair per 128-column lm_head chunk, never FP32 logits.
        w.head_chunks = c.take<kernels::Exl3HeadChunk>(
            std::size_t(dims::kMaxStepTokens) * std::size_t(dims::kVocab / 128));
        // QWR_SHEXP_BW scratch. The block is zero-filled with the rest of the workspace, which is
        // the required counter state (atomicInc wraps back to zero after each pass).
        void* shared_t1 = c.bytes(kernels::exl3_shared_t1_workspace_bytes());
        if (base) w.exl3_shared_t1 = kernels::make_exl3_shared_t1_workspace(shared_t1);
        if (!arena) {
            const std::size_t moe_bytes = kernels::exl3_moe_workspace_bytes(o.max_tokens);
            void* moe_base              = c.bytes(moe_bytes);
            if (base) w.exl3_moe = kernels::make_exl3_moe_workspace(moe_base, o.max_tokens);
        }
    }

    if (o.has_dflash) {
        const std::int32_t ctx = std::min(o.max_tokens, kernels::kDflashRingCapacity);
        w.dflash_max_ctx_rows = ctx;
        w.dflash_feat = c.take<hip_bfloat16>(std::size_t(ctx) * kernels::kDflashNumTaps *
                                             kernels::kDflashHidden);
        w.dflash_ctx    = c.take<hip_bfloat16>(std::size_t(ctx) * kernels::kDflashHidden);
        w.dflash_ctx_kv = c.take<hip_bfloat16>(std::size_t(ctx) * 2 * kernels::kDflashKvDim);
        constexpr std::size_t B = kernels::kDflashBlockSize;
        constexpr std::size_t S = kernels::kDflashDraftSlots;
        w.dflash_x         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_n         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_conv_proj = c.take<hip_bfloat16>(B * 512);
        w.dflash_conv_in   = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_qkv       = c.take<hip_bfloat16>(B * 2560);
        w.dflash_q         = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_k         = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_v         = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_attn_out  = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_sub_out   = c.take<hip_bfloat16>(B * kernels::kDflashHidden);
        w.dflash_mlp_gate  = c.take<hip_bfloat16>(B * 6144);
        w.dflash_mlp_up    = c.take<hip_bfloat16>(B * 6144);
        w.dflash_mlp_h     = c.take<hip_bfloat16>(B * 6144);
        w.dflash_qk_tmp    = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_vk_tmp    = c.take<hip_bfloat16>(B * kernels::kDflashKvDim);
        w.dflash_attn_ws   = static_cast<float*>(c.bytes(kernels::dflash_attn_workspace_bytes()));
        w.dflash_topk_ws   = static_cast<unsigned long long*>(
            c.bytes(kernels::dflash_topk_workspace_bytes()));
        // Wide enough for the opt-in 32-candidate proposal (QWR_DFLASH_DRAFT_TOPK=1); the legacy
        // 16-wide extraction writes the same leading elements.
        w.dflash_topk_vals = c.take<float>(S * kernels::kDflashDraftSupportMax);
        w.dflash_topk_ids  = c.take<std::int32_t>(S * kernels::kDflashDraftSupportMax);
        // The wide selector's list is row-strided by kDflashDraftSupportMax; keep it disjoint from
        // the 16-wide legacy extractor output above.
        w.dflash_wide_vals = c.take<float>(S * kernels::kDflashDraftSupportMax);
        w.dflash_wide_ids  = c.take<std::int32_t>(S * kernels::kDflashDraftSupportMax);
        w.dflash_g         = c.take<float>(S * kernels::kDflashSelectorRank);
        w.dflash_frontier  = c.take<std::int32_t>(4);
        w.dflash_supp_ids  = c.take<std::int32_t>(kernels::kDflashMaxSupplement);
        w.dflash_supp_count = c.take<std::int32_t>(4);
        w.dflash_supp_logits = c.take<float>(S * kernels::kDflashMaxSupplement);
    }

    // linear_q workspace: largest prefill staging is T * n * 4 for the widest projection used
    // with T > 8 (the 12288-row GDN qkvz), plus activation Q8_1; 64 MiB covers every shape. Under
    // QWR_W12_OV2_VRAM_CUT the excess cushion is dropped but T*n*4 (the GDN qkvz fp32 staging,
    // 512*12288*4 = 24 MiB at the 512-token prefill) stays a hard floor, plus the lm_head row
    // staging (logit_rows * vocab * 4) for small prefill chunks. EXL3's true need is lower (bf16
    // staging), but the same floor is kept: never shrink below T*n*4.
    if (cut) {
        w.linear_ws_bytes = std::max(std::size_t(o.max_tokens) * 12288 * sizeof(float),
                                     std::size_t(o.logit_rows) * dims::kVocab * sizeof(float));
    } else {
        w.linear_ws_bytes = std::max<std::size_t>(64ull << 20,
                                                  std::size_t(o.max_tokens) * 12288 * sizeof(float));
    }
    w.linear_ws       = c.bytes(w.linear_ws_bytes);
    if (!cut) {
        w.gdn_ws_bytes = kernels::gdn_prefill_workspace_bytes(o.max_tokens);
        w.gdn_ws       = w.gdn_ws_bytes ? c.bytes(w.gdn_ws_bytes) : nullptr;
    }
    w.ple_ws_bytes    = kernels::ple_mix_workspace_bytes(o.max_tokens);
    w.ple_ws          = w.ple_ws_bytes ? c.bytes(w.ple_ws_bytes) : nullptr;
    if (!cut) {
        w.score_ws_bytes  = kernels::indexer_score_workspace_bytes(o.max_tokens, o.max_blocks);
        w.score_ws        = w.score_ws_bytes ? c.bytes(w.score_ws_bytes) : nullptr;
        w.attn_ws_bytes   = kernels::qsa_attention_workspace_bytes(o.max_tokens);
        w.attn_ws         = w.attn_ws_bytes ? c.bytes(w.attn_ws_bytes) : nullptr;
    }
    if (cut) {
        // sample() and speculative_accept() are separate launches on the step stream and never
        // share a live range; one region serves both.
        const std::size_t sbytes = kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens);
        const std::size_t abytes =
            kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxDrafts);
        unsigned char* region = static_cast<unsigned char*>(c.bytes(std::max(sbytes, abytes)));
        w.sample_ws_bytes = sbytes;
        w.sample_ws       = region;
        w.accept_ws_bytes = abytes;
        w.accept_ws       = region;
    } else {
        w.sample_ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens);
        w.sample_ws       = w.sample_ws_bytes ? c.bytes(w.sample_ws_bytes) : nullptr;
        w.accept_ws_bytes =
            kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxDrafts);
        w.accept_ws       = w.accept_ws_bytes ? c.bytes(w.accept_ws_bytes) : nullptr;
    }

    *total = c.off;
    return w;
}

}  // namespace

std::size_t WorkspaceBuffer::device_bytes(const WorkspaceOptions& options) {
    std::size_t total = 0;
    carve(options, nullptr, &total);
    return total;
}

Workspace WorkspaceBuffer::view(const WorkspaceOptions& options, void* memory, std::size_t bytes) {
    if (!memory || bytes < device_bytes(options)) throw std::invalid_argument("workspace too small");
    std::size_t total = 0;
    return carve(options, static_cast<unsigned char*>(memory), &total);
}

void WorkspaceBuffer::initialize(const Workspace& w, hipStream_t stream) {
    (void)w;
    (void)stream;
}

WorkspaceBuffer::WorkspaceBuffer(const WorkspaceOptions& options) {
    std::size_t total = 0;
    carve(options, nullptr, &total);
    buffer_ = DeviceBuffer(total);
    buffer_.fill(0);
    ws_ = carve(options, static_cast<unsigned char*>(buffer_.p), &total);
}

}  // namespace qwr::model
