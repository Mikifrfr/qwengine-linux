#pragma once

// Decode/verify steps: one hipGraphExec per width T (1..16) and per mode {sampled no-draft,
// raw-greedy, sampled+DFlash} runs input refresh, embedding, the 40 layers, final mixer + lm_head,
// sampling or speculative acceptance, the GDN/PLE folds, the DFlash2 draft block, then stores the
// step outputs into device-mapped host memory.
#include "core/arena.h"
#include "core/graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace qwr::model {

// Graph-content modes: a sampled no-draft step, a raw-greedy step, and a sampled step that keeps
// DFlash drafts and runs the exact stochastic verifier. They must never share a hipGraphExec: the
// three have different kernel sequences (plain sample / greedy accept / sampled accept) and the
// sampled+draft graph also contains the draft block.
enum class StepGraphMode : int { SampledPlain = 0, RawGreedy = 1, SampledDflash = 2 };

[[nodiscard]] constexpr StepGraphMode step_graph_mode(bool raw_greedy, bool sampled_dflash) {
    if (raw_greedy) return StepGraphMode::RawGreedy;
    return sampled_dflash ? StepGraphMode::SampledDflash : StepGraphMode::SampledPlain;
}

// QWR_W18_LOOP=1 (default OFF): an immutable proposal-side mode selected at request boundaries by
// the engine. These fields only choose the draft proposal (temperature, shortlist, top-k support,
// paired-root policy); the target verifier keeps the request SamplingConfig and its exact q
// snapshot. Each mode owns a separate graph bank, so captured kernels/pointers never alias.
struct StepLoopMode {
    float draft_temp = 1.0f;
    std::int32_t draft_vocab = 0;  // 0 = full-vocabulary draft head
    std::int32_t draft_topk = 20;
    bool pair_root = false;
};

struct StepResult {
    std::int32_t licensed[kStepMaxTokens] = {};
    std::int32_t count                    = 0;
    std::int32_t accepted                 = 0;
    std::int32_t mtp_drafts[kStepMaxTokens] = {};
    std::int32_t mtp_count                = 0;
    // Draft columns actually verified by this round (the requested width for a linear chain, a
    // clamped chain prefix, or the full cached width when a TREE4/TREE6/CHAIN round expands).
    // 0 on non-draft rounds (including first_token, which only seeds the next round's drafts).
    std::int32_t verified_drafts          = 0;
    float target_gap[kStepMaxTokens]      = {};
    // Draft-side confidence of the drafts produced by this step (q of the first slot): the top-1
    // probability and the Shannon entropy. Zero when no sampled draft block ran.
    float draft_confidence                = 0.0f;
    float draft_entropy                   = 0.0f;
    double seconds                        = 0.0;
    [[nodiscard]] std::span<const std::int32_t> tokens() const {
        return {licensed, std::size_t(count)};
    }
};

// QWR_W12_MOON_SHORTHEAD: StoreF32 lm_head over a 128-multiple prefix of the vocabulary rows
// (`n_cols` of `w.n`). Only the draft producer may call this: the retained logits are bit-identical
// to the same prefix of the full head, and the target verify keeps the full-vocabulary head.
// Implemented in forward.cpp; the kernel entry point is exl3_linear_cols() in exl3_linear.cu.
void lm_head_shortlist(const Exl3Weight& w, const Bf16* mix, std::int32_t rows, std::int32_t n_cols,
                       float* logits, void* workspace, std::size_t workspace_bytes,
                       hipStream_t s);

// QWR_W12_INF_MTPGRAPH: one-pass MTP merge projection over a shared dense BF16 matrix.
// `fc_embedding` and `fc_hidden` are each a single [kHidden][kHidden] view applied to `groups`
// consecutive rows (T token rows, or T*kStreams residual rows), so the fused kernel walks every
// weight row once instead of once per row. The lane-strided accumulation order, the warp reduction
// tree and the BF16 store are the ones gemv_float_kernel/OutBf16 use, so the outputs are
// bit-identical to the per-row launches this replaces. `streams` is 1 or 4 (the four residual
// streams of one token). Implemented in step_kernels.cu.
[[nodiscard]] bool mtp_fc_rows_supported(std::int32_t groups, std::int32_t streams);
void mtp_fc_rows(Bf16* out, const Bf16* x, std::int32_t groups, std::int32_t streams, const Bf16* w,
                 std::int32_t n, std::int32_t k, hipStream_t s);

class StepRunner {
public:
    StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
               bool dflash = false);
    StepRunner(const StepRunner&)            = delete;
    StepRunner& operator=(const StepRunner&) = delete;

    [[nodiscard]] bool mtp() const noexcept { return mtp_; }
    [[nodiscard]] bool dflash() const noexcept { return dflash_; }
    // Number of MTP drafts produced per round (QWR_MTP_K, clamped to [1, kMtpDrafts]).
    [[nodiscard]] std::int32_t mtp_k() const noexcept { return mtp_k_; }
    [[nodiscard]] std::int32_t dflash_slots() const noexcept { return dflash_slots_; }

    static constexpr std::size_t kMaxLoopModes = 8;
    [[nodiscard]] StepLoopMode current_loop_mode() const noexcept {
        return StepLoopMode{draft_temp_, draft_vocab_, draft_topk_, pair_root_};
    }
    // Stores the process-local allowlist and activates slot 0 before warmup. Every mode is checked
    // once and then immutable. activate_loop_mode() switches proposal fields, clears transient
    // runner/model scratch and returns true when the active slot changed.
    void configure_loop_modes(std::span<const StepLoopMode> modes);
    bool activate_loop_mode(std::size_t slot);

    void set_sampling(const kernels::SamplingConfig& config);
    StepResult first_token(std::int32_t length);
    StepResult step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                    bool mtp_drafts = false);
    void reset_graphs();
    void warmup_graphs();

private:
    void enqueue_step(std::int32_t T, hipStream_t s, bool draft);
    void enqueue_sampled_accept(std::int32_t T, hipStream_t s);
    void enqueue_mtp(std::int32_t T, const float* x_src, hipStream_t s, bool transition_done);
    void draft_and_advance(const std::int32_t* position, std::int32_t slot,
                           kernels::DraftDistribution* dist, hipStream_t s,
                           const float* src_hidden = nullptr, float* dst_hidden = nullptr);
    StepResult finish(double seconds, bool draft);

    ModelRuntime& rt_;
    bool use_graphs_;
    bool mtp_;
    bool dflash_;
    bool logit_diagnostics_;
    bool raw_greedy_ = true;
    bool head_fuse_  = true;  // QWR_HEAD_FUSE=0 disables the fused raw-greedy head/verify tail
    // QWR_SPEC_SAMPLED=1 opts sampled DFlash speculation in; MTP arms the same exact verifier
    // through QWR_MTP alone. sampled_dflash_ is true only when the gate is on and a temperature > 0
    // sampling config is active; every other case keeps the master path byte-for-byte.
    bool sampled_spec_gate_ = false;
    bool sampled_dflash_    = false;
    float temperature_      = 0.0f;
    std::int32_t mtp_k_ = 1;  // QWR_MTP_K drafts per round (1..kMtpDrafts); the verifier uses T=k+1
    // QWR_MTP_TREE4=1 (default OFF, requires QWR_MTP=1 and the fused GDN verify): exact T=4
    // two-branch native MTP tree. Slots [0=root, 1=d0_a, 2=d1_a, 3=d0_b]; d0_a and d0_b are two
    // distinct draws from one MTP distribution (no extra MTP layer) and the verifier accepts against
    // the target's per-column distributions. mtp_k_ becomes 3 so the round verifies at T=4.
    bool tree4_ = false;
    // QWR_MTP_TREE6=1 (default OFF): exact T=6 depth-3 + 3-root-sibling native MTP tree.
    // Slots [0=anchor, 1=d0_a, 2=d1_a, 3=d2_a, 4=d0_b, 5=d0_c]. mtp_k_ becomes 5.
    bool tree6_ = false;
    // QWR_W20_CHAIN4=1 (default OFF): exact T=4 linear depth-3 native MTP chain. Slots
    // [0=anchor@p0, 1=d0@p0+1, 2=d1@p0+2, 3=d2@p0+3] are one causal chain (no fork); mtp_k_ becomes 3.
    // Drafts come from three sequential sampled MTP layers with the widened root shortlist, the
    // forward verify runs the plain linear T=4 kernels (step_tree4_verify stays false), and the
    // generic exact chain verifier consumes drafts[0..2] with all three bridge q snapshots.
    bool chain4_ = false;
    // QWR_W20_CHAIN6=1 (default OFF): exact T=6 linear depth-5 native MTP chain. Slots
    // [0=anchor@p0, 1=d0@p0+1, ..., 5=d4@p0+5] are one causal chain (no sibling fork). It uses the
    // tree-style MTP row transition/select, linear T=6 verify kernels and the generic exact chain
    // verifier with all five bridge q snapshots; mtp_k_ becomes 5.
    bool chain6_ = false;
    // QWR_W20_CHAIN6_SHALLOW=1 / QWR_W20_CHAIN6_TAIL=<n> (default OFF, chain6 only): number of real
    // chained MTP draft layers (slots 0..chain6_tail_-1). SHALLOW=1 sets 3 (real layers for slots
    // 0..2, like tree6), TAIL overrides with [1,5]. Remaining tail slots are drawn i.i.d. from the
    // last real draft distribution q[chain6_tail_-1], and the bridge qpair for those slots is
    // copied to that same distribution, so the exact chain6 verifier stays exact. Default 5 keeps
    // the full 5-layer chain byte-identical.
    std::int32_t chain6_tail_ = 5;
    // QWR_W18_WILDCARD=1 (default OFF): exact leftover-tail sibling proposal for tree4. The sibling
    // is drawn from the flattened tail of q0 excluding d0_a and its q_s snapshot replaces qpair[2].
    bool wildcard_ = false;
    std::int32_t dflash_slots_ = kernels::kDflashDraftSlots;
    // QWR_W12_MOON_SHORTHEAD=1 keeps the target verify on the full dims::kVocab head but runs the
    // draft-only lm_head over the first `draft_vocab_` rows (QWR_DRAFT_VOCAB, default 32768, rounded
    // down to 128). 0 means the master full-vocabulary draft path.
    std::int32_t draft_vocab_ = 0;
    // The alternate graph changes only the next proposal, never the incoming q.
    int bands_ = 0;
    bool wide_head_ = false;
    float tail_mass_ = 0.0f;
    std::int32_t band_columns(int slot) const;
    // QWR_MTP_DRAFT_TEMP (default 1.0): temperature *multiplier* applied to the proposal q only.
    // The draft is drawn from that q and the verifier consumes that same q snapshot, so any draft
    // temperature is exact (the emitted marginal stays the target p); it only changes how often p
    // accepts. < 1 sharpens an over-flat MTP q, raising per-level acceptance for free. 1.0 keeps
    // the master path byte-for-byte (the draft config is then the plain config).
    float draft_temp_ = 1.0f;
    // QWR_MTP_DRAFT_TOPK (default 20 = unchanged): proposal-side support clamp. q keeps only its
    // top-k candidates (renormalized), which trims tail mass that the target p never accepts.
    std::int32_t draft_topk_ = 20;
    // QWR_ASTRA_PAIR=1 baseline, overridable by an immutable StepLoopMode slot.
    bool pair_root_ = false;
    kernels::SamplingConfig* draft_config_dev_ = nullptr;
    bool sampler_fast_ = false;  // QWR_SPEC_T1_SAMPLER=1 / QWR_SAMPLER_FAST=1 (token-identical)
    bool sampled_      = false;  // host-side temperature > 0 of the current SamplingConfig
    int32_t bg_fold_ctas_ = 128;
    // QWR_SUP_FORK=1 (default OFF): the verify-round GDN/PLE folds are data-independent of the MTP
    // K-draft block, so they run on the aux stream while the draft block runs on the step stream.
    // The events are pre-created in the constructor (never inside a captured body: on WDDM a
    // creation during capture defeats graph capture).
    hipEvent_t fold_fork_ = nullptr;
    hipEvent_t fold_join_ = nullptr;
    DeviceBuffer dev_;
    MappedHostBuffer host_;
    DeviceBuffer ticks_;
    MappedHostBuffer trace_;
    DeviceBuffer audit_;
    int audit_cols_[2] = {};
    void audit_copy(const float* logits, int row, int n, hipStream_t s);
    void audit_dump(int T, bool draft);
    int ticks_per_ms_ = 0;
    void tick(int i, hipStream_t s) {
        if (ticks_.p) step_tick(static_cast<std::uint64_t*>(ticks_.p) + i, s);
    }
    StepInDev* in_dev_           = nullptr;
    StepOutDev* out_dev_         = nullptr;
    StepScratch* scratch_        = nullptr;
    StepDraftDists* dists_       = nullptr;
    kernels::SamplingConfig* config_dev_ = nullptr;
    std::int32_t* token_counts_  = nullptr;
    float* x_ar_                 = nullptr;
    StepInDev* in_host_          = nullptr;
    StepOutDev* out_host_        = nullptr;
    const StepInDev* in_mapped_  = nullptr;
    StepOutDev* out_mapped_      = nullptr;
    // Device-side draft confidence/entropy: written inside the (captured) step, copied to these
    // host scalars in finish() after the stream sync.
    float* draft_stats_dev_      = nullptr;
    float* draft_stats_host_     = nullptr;
    float* draft_stats_mapped_   = nullptr;
    bool stats_mapped_           = false;
    bool spin_sync_              = false;
    volatile std::uint32_t* done_seq_host_ = nullptr;
    std::uint32_t* done_seq_mapped_        = nullptr;
    float draft_confidence_      = 0.0f;
    float draft_entropy_         = 0.0f;
    // QWR_W20_ADAPT=1 (default OFF): adaptive MTP verification-width policy for sampled exact
    // speculation (CLI bench and server share it because the policy lives here). The next-round
    // draft count is chosen in finish() from the smoothed draft q top-1 confidence/entropy and the
    // realised accepted/capacity of the round just finished, capped by the construction-time
    // context threshold. QWR_W20_ADAPT_HI/LO/CTX tune the thresholds; QWR_W20_ADAPT_LOG=1 prints
    // one [w20.adapt] stderr line per drafted round. Knobs and the ladder are documented in
    // step_graph.cpp. Default OFF leaves every existing path untouched.
    bool adapt_ = false;
    bool adapt_log_ = false;
    float adapt_hi_ = 0.20f;
    float adapt_lo_ = 0.08f;
    std::int32_t adapt_ctx_ = 2097152;  // explicit QWR_W20_ADAPT_CTX opts into long-ctx width caps
    std::int32_t adapt_wide_cap_ = 1;       // widest adaptive drafts allowed by context
    std::int32_t adapt_k_ = 1;              // drafts to verify in the next adaptive round
    std::int32_t adapt_rounds_ = 0;         // rounds contributing to the confidence/entropy EMA
    std::int32_t adapt_acc_rounds_ = 0;     // rounds contributing to the acceptance EMA
    std::int32_t adapt_last_verified_ = 0;  // drafts actually verified in the round being finished
    std::int32_t adapt_last_cap_ = 0;       // max acceptable drafts of that round's shape
    std::int32_t adapt_last_T_ = 1;         // verify width of the round being finished
    float adapt_conf_ema_ = 0.0f;
    float adapt_ent_ema_ = 0.0f;
    float adapt_acc_ema_ = 0.0f;
    void reset_adapt_state() noexcept;
    void update_adapt_policy(const StepResult& r) noexcept;
    std::array<std::int32_t, kStepMaxTokens> last_mtp_{};
    std::int32_t last_mtp_count_ = 0;
    using StepGraphBanks =
        std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>, 4>;
    std::array<StepGraphBanks, kMaxLoopModes> graphs_{};
    // Whether each captured graph was built in the dense-QSA regime (indexer score/select skipped).
    std::array<std::array<std::array<std::uint8_t, kStepMaxTokens + 1>, 4>, kMaxLoopModes>
        graph_dense_{};
    std::array<StepLoopMode, kMaxLoopModes> loop_modes_{};
    std::size_t loop_mode_count_ = 1;
    std::size_t active_loop_mode_ = 0;
    void apply_loop_mode_fields(std::size_t slot) noexcept;
    void reset_loop_runtime_state() noexcept;
};

}  // namespace qwr::model
