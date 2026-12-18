#include "model/step_graph.h"

#include "core/d18_stack.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwr::model {
namespace k = qwr::kernels;

namespace {
constexpr std::size_t kAlign = 256;
constexpr std::size_t trace_bytes = (16 + 6 * dims::kLayers) * sizeof(std::uint64_t);
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Conservative dense-QSA bound for a step: target positions plus the MTP draft/finish positions.
bool qsa_step_dense(std::int32_t max_position, std::int32_t T) {
    return d18_qsa_enabled() && max_position >= 0 &&
           (max_position + 4 * T + 8 + 1) / dims::kIndexerBlock <= dims::kIndexerTopBlocks;
}

struct DevLayout {
    std::size_t in, out, scratch, dists, config, config_draft, counts, x_ar, stats, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off += sizeof(StepOutDev);
    // Keep the two draft-stat floats immediately after StepOutDev (same relative offset as the
    // mapped host stats tail) so one copy publishes both when the mapped publish path is active.
    l.stats   = off; off = align_up(off + 2 * sizeof(float));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    l.dists   = off; off = align_up(off + sizeof(StepDraftDists));
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    // Separate proposal config: QWR_MTP_DRAFT_TEMP scales only the draft-side temperature, so the
    // target verifier keeps reading the untouched request config in `config`.
    l.config_draft = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.counts  = off; off = align_up(off + sizeof(std::int32_t) * dims::kVocab);
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total   = off;
    return l;
}
constexpr int32_t kDraftPositionOffset = 2;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

// QWR_VA_RESIDENT=1 (default OFF): publish directly from the verified proposal buffer, fold the
// mapped draft stats into the mapped output copy, and overlap the independent PLE setup with layer
// 0 (forward.cpp). Every transformation preserves arithmetic and per-stream launch order.
bool va_resident_enabled() {
    static const bool on = env_flag("QWR_VA_RESIDENT");
    return on;
}
}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt), use_graphs_(use_graphs), mtp_(mtp), dflash_(dflash),
      logit_diagnostics_(logit_diagnostics) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.has_mtp()) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP weights");
    }
    // QWR_W18_WILDCARD=1 (default OFF): opt-in exact leftover-tail sibling proposal for tree4.
    wildcard_ = env_flag("QWR_W18_WILDCARD");
    if (mtp_ && !env_flag("QWR_MTP")) {
        throw std::invalid_argument("StepRunner: MTP drafting requires QWR_MTP=1");
    }
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2");
    }
    if (mtp_) {
        // QWR_MTP_K sets the MTP producer chain width. Default 1 keeps the single-draft path
        // byte-identical; greedy and sampled both chain slots 1..k-1 through the MTP layer and
        // verify with T = k + 1.
        const char* k_env = std::getenv("QWR_MTP_K");
        std::int32_t k    = k_env != nullptr ? std::atoi(k_env) : 1;
        mtp_k_            = std::clamp(k, 1, kMtpDrafts);
        // QWR_W12_MOON_SHORTHEAD=1: draft-only lm_head over a compact vocabulary prefix. The target
        // verify below keeps the full dims::kVocab head, which is what makes exact sampled
        // speculative decoding lossless with a truncated proposal q. Default OFF (0).
        if (env_flag("QWR_W12_MOON_SHORTHEAD") && rt_.forward().is_exl3()) {
            const char* v_env = std::getenv("QWR_DRAFT_VOCAB");
            // Default 32768: the 16384 fallback measurably costs acceptance on multilingual
            // prompts and must not be the implicit default (overridable via QWR_DRAFT_VOCAB).
            std::int32_t v    = v_env != nullptr ? std::atoi(v_env) : 32768;
            v                 = std::clamp<std::int32_t>(v, 128, dims::kVocab);
            v -= v % 128;
            if (v > 0 && v < dims::kVocab) draft_vocab_ = v;
        }
        // QWR_MTP_DRAFT_TEMP (default 1.0): proposal-side temperature multiplier. Clamped to
        // [0.05, 2.0]; 1.0 selects the plain config pointer and is bit-identical to master.
        if (const char* t_env = std::getenv("QWR_MTP_DRAFT_TEMP")) {
            const float t = std::strtof(t_env, nullptr);
            if (t > 0.0f) draft_temp_ = std::clamp(t, 0.05f, 2.0f);
        }
        // QWR_MTP_DRAFT_TOPK (default 20): narrows the proposal support only.
        if (const char* k2_env = std::getenv("QWR_MTP_DRAFT_TOPK")) {
            const std::int32_t tk = std::atoi(k2_env);
            if (tk > 0) draft_topk_ = std::clamp<std::int32_t>(tk, 1, 20);
        }
        pair_root_ = env_flag("QWR_ASTRA_PAIR");
        // QWR_MTP_TREE4=1: exact T=4 two-branch tree (3 drafts per round, verify width 4). It needs
        // the fused, tree-aware GDN verify: the deployed three-launch verify prologue steps the
        // records sequentially, so slot 3 would see slot 1/2's state and the round would not be the
        // tree the verifier assumes. QWR_W12_MB_ATTN_GDN_T8=1 is in the production stack.
        if (env_flag("QWR_W20_CHAIN6")) {
            // QWR_W20_CHAIN6=1 (default OFF): exact T=6 linear depth-5 chain. Five sequential
            // sampled MTP layers produce d0..d4; no sibling columns are forked. The target verify
            // runs linear T=6 kernels and the generic exact chain verifier over drafts[0..4].
            chain6_ = true;
            mtp_k_ = 5;
            // QWR_W20_CHAIN6_SHALLOW=1 (default OFF): chain real MTP layers only for slots 0..2;
            // QWR_W20_CHAIN6_TAIL=<n> overrides the number of real layers in [1,5]. Tail slots draw
            // i.i.d. from the last real draft distribution and export it as their bridge qpair.
            if (env_flag("QWR_W20_CHAIN6_SHALLOW")) chain6_tail_ = 3;
            if (const char* tail_env = std::getenv("QWR_W20_CHAIN6_TAIL")) {
                const std::int32_t t = std::atoi(tail_env);
                if (t > 0) chain6_tail_ = std::clamp<std::int32_t>(t, 1, 5);
            }
        } else if (env_flag("QWR_MTP_TREE6")) {
            if (!env_flag("QWR_W12_MB_ATTN_GDN_T8")) {
                throw std::invalid_argument(
                    "StepRunner: QWR_MTP_TREE6=1 requires QWR_W12_MB_ATTN_GDN_T8=1");
            }
            tree6_ = true;
            mtp_k_ = 5;
        } else if (env_flag("QWR_MTP_TREE4")) {
            if (!env_flag("QWR_W12_MB_ATTN_GDN_T8")) {
                throw std::invalid_argument(
                    "StepRunner: QWR_MTP_TREE4=1 requires QWR_W12_MB_ATTN_GDN_T8=1 (the tree "
                    "verifier needs the fused GDN verify)");
            }
            // PLE conv taps and n-gram gather both honour the tree4 layout: slot 3 (d0_b at p0+1)
            // uses (prev1, anchor, d0_b) for its n-gram hash and logical t=1 for its dilated PLE
            // conv history taps, and step_ple_fold_tree4 commits [c_record[0], c_record[3]] on B.
            tree4_ = true;
            if (const char* v = std::getenv("QWR_ASTRA_BANDS")) {
                const int mode = std::atoi(v);
                if (draft_vocab_ && (mode == 1 || mode == 2)) bands_ = mode;
            }
            mtp_k_ = 3;
        } else if (env_flag("QWR_W20_CHAIN4")) {
            // QWR_W20_CHAIN4=1 (default OFF): exact T=4 linear depth-3 chain. Unlike TREE4/6 there
            // is no sibling fork: the three drafts are produced by three sequential sampled MTP
            // layers, the verify forward stays on the linear T=4 kernels (step_tree4_verify false),
            // and the generic exact sampled chain verifier consumes drafts[0..2] + bridge q[0..2].
            chain4_ = true;
            mtp_k_ = 3;
        }
    }
    // QWR_W20_ADAPT=1 (default OFF): adaptive MTP verification width for sampled exact speculation.
    // Knobs:
    //   QWR_W20_ADAPT_HI  (default 0.60): effective confidence at/above which the widest allowed
    //                      draft count is selected.
    //   QWR_W20_ADAPT_LO  (default 0.35): effective confidence at/above which the middle rung
    //                      (3 drafts, T=4) is selected; below it narrows to 1 draft (T=2).
    //   QWR_W20_ADAPT_CTX (explicit opt-in; sentinel 2M = off): max_context threshold at/above
    //                      which the widest rung is capped to 3 drafts (T=4) instead of mtp_k_
    //                      (TREE6 T=6), because the per-row verify cost grows with context.
    //   QWR_W20_ADAPT_LOG=1: per-round stderr telemetry line (default OFF).
    adapt_ = env_flag("QWR_W20_ADAPT");
    if (const char* v = std::getenv("QWR_W20_ADAPT_HI")) {
        const float f = std::strtof(v, nullptr);
        if (std::isfinite(f)) adapt_hi_ = std::clamp(f, 0.0f, 1.0f);
    }
    if (const char* v = std::getenv("QWR_W20_ADAPT_LO")) {
        const float f = std::strtof(v, nullptr);
        if (std::isfinite(f)) adapt_lo_ = std::clamp(f, 0.0f, 1.0f);
    }
    if (const char* v = std::getenv("QWR_W20_ADAPT_CTX")) {
        const int n = std::atoi(v);
        if (n > 0) adapt_ctx_ = n;
    }
    adapt_log_ = env_flag("QWR_W20_ADAPT_LOG");
    if (adapt_hi_ <= adapt_lo_) adapt_hi_ = std::min(1.0f, adapt_lo_ + 0.05f);
    adapt_wide_cap_ = mtp_k_;
    if (adapt_ && mtp_ && rt_.options().max_context >= adapt_ctx_)
        adapt_wide_cap_ = std::min<std::int32_t>(mtp_k_, 3);
    if (dflash_ && env_flag("QWR_SUP10_DFLASH_TURBO")) {
        if (const char* s_env = std::getenv("QWR_DF_SLOTS")) {
            dflash_slots_ = std::clamp<std::int32_t>(std::atoi(s_env), 2, k::kDflashDraftSlots);
        }
        if (const char* t_env = std::getenv("QWR_MTP_DRAFT_TEMP")) {
            const float t = std::strtof(t_env, nullptr);
            if (t > 0.0f) draft_temp_ = std::clamp(t, 0.05f, 2.0f);
        }
        if (const char* k2_env = std::getenv("QWR_MTP_DRAFT_TOPK")) {
            const std::int32_t tk = std::atoi(k2_env);
            if (tk > 0) draft_topk_ = std::clamp<std::int32_t>(tk, 1, 20);
        }
    }
    const DevLayout l = dev_layout();
    const char* audit = std::getenv("QWR_ASTRA_AUDIT");
    if (audit && std::atoi(audit) != 0 && mtp_ && tree4_)
        audit_ = DeviceBuffer(6ull * dims::kVocab * sizeof(float));
    const char* trace = std::getenv("QWR_ASTRA_CLOCK");
    if (trace && std::atoi(trace) != 0) {
        int device = 0;
        QWR_HIP_CHECK(hipGetDevice(&device));
        QWR_HIP_CHECK(hipDeviceGetAttribute(&ticks_per_ms_, hipDeviceAttributeWallClockRate, device));
        ticks_ = DeviceBuffer(trace_bytes);
        trace_ = MappedHostBuffer(trace_bytes);
    }
    dev_ = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b       = static_cast<unsigned char*>(dev_.p);
    in_dev_       = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_      = reinterpret_cast<StepOutDev*>(b + l.out);
    scratch_      = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_        = reinterpret_cast<StepDraftDists*>(b + l.dists);
    config_dev_   = reinterpret_cast<k::SamplingConfig*>(b + l.config);
    draft_config_dev_ = reinterpret_cast<k::SamplingConfig*>(b + l.config_draft);
    token_counts_ = reinterpret_cast<std::int32_t*>(b + l.counts);
    x_ar_         = reinterpret_cast<float*>(b + l.x_ar);
    // Draft confidence/entropy live in the device arena: the sampled MTP step is graph-captured,
    // so the step body must never touch host memory. finish() copies the two floats after the
    // stream sync, outside the graph.
    draft_stats_dev_ = reinterpret_cast<float*>(b + l.stats);
    stats_mapped_ = va_resident_enabled() || [] {
        const char* v = std::getenv("QWR_W12_SUP1_STEPMAPPED");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    spin_sync_ = [] {
        const char* v = std::getenv("QWR_C14_SPIN_SYNC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const std::size_t host_base = align_up(sizeof(StepInDev)) + sizeof(StepOutDev);
    const std::size_t extra_stats = (stats_mapped_ || spin_sync_) ? std::size_t(32) : std::size_t(0);
    host_         = MappedHostBuffer(host_base + extra_stats);
    in_host_      = static_cast<StepInDev*>(host_.data());
    out_host_     = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.data()) +
                                              align_up(sizeof(StepInDev)));
    in_mapped_    = static_cast<const StepInDev*>(host_.device_ptr());
    out_mapped_   = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(host_.device_ptr()) +
                                                align_up(sizeof(StepInDev)));
    if (stats_mapped_) {
        draft_stats_host_ =
            reinterpret_cast<float*>(static_cast<unsigned char*>(host_.data()) + host_base);
        draft_stats_mapped_ =
            reinterpret_cast<float*>(static_cast<unsigned char*>(host_.device_ptr()) + host_base);
    }
    if (spin_sync_) {
        const std::size_t done_off = host_base + 16;
        done_seq_host_ = reinterpret_cast<volatile std::uint32_t*>(
            static_cast<unsigned char*>(host_.data()) + done_off);
        done_seq_mapped_ = reinterpret_cast<std::uint32_t*>(
            static_cast<unsigned char*>(host_.device_ptr()) + done_off);
        *done_seq_host_ = 0u;
    }
    // DFlash keeps the QWR_SPEC_SAMPLED gate; MTP is already opt-in via QWR_MTP and must verify
    // its drafts exactly at temperature > 0 so the emitted marginal stays the target p.
    sampled_spec_gate_  = (dflash_ && step_spec_sampled_enabled()) || mtp_;
    {
        // QWR_TAIL_FUSE=0 is the single kill switch for the whole fused greedy tail (argmax head +
        // chunk verify + fused draft head/top-k); the per-stage QWR_HEAD_FUSE=0 remains.
        static const bool tail_fuse = [] {
            const char* v = std::getenv("QWR_TAIL_FUSE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const bool head_fuse = [] {
            const char* v = std::getenv("QWR_HEAD_FUSE");
            return v == nullptr || std::atoi(v) != 0;
        }();
        head_fuse_ = tail_fuse && head_fuse;
    }
    {
        // T=1 sampled decode tail: one tiled top-20 pass instead of sample_kernel's 20 serial
        // full-vocab passes. Off by default; output is token-identical to the plain path.
        static const bool sampler_fast = [] {
            const auto enabled = [](const char* name) {
                const char* v = std::getenv(name);
                return v != nullptr && std::atoi(v) != 0;
            };
            return enabled("QWR_SPEC_T1_SAMPLER") || enabled("QWR_SAMPLER_FAST");
        }();
        sampler_fast_ = sampler_fast;
    }
    {
        // QWR_SUP_FORK=1 (default OFF): pre-create the fold fork/join events. They must exist before
        // the first capture (creating an event inside a captured body is not capture-legal), and the
        // aux stream they pair with is the pre-created non-blocking one from ModelRuntime.
        if (env_flag("QWR_SUP_FORK") && rt_.forward().context().aux_stream != nullptr) {
            QWR_HIP_CHECK(hipEventCreateWithFlags(&fold_fork_, hipEventDisableTiming));
            QWR_HIP_CHECK(hipEventCreateWithFlags(&fold_join_, hipEventDisableTiming));
        }
    }
    set_sampling(k::SamplingConfig{});
}

void StepRunner::apply_loop_mode_fields(std::size_t slot) noexcept {
    const StepLoopMode& m = loop_modes_[slot];
    draft_temp_  = m.draft_temp;
    draft_vocab_ = m.draft_vocab;
    draft_topk_  = m.draft_topk;
    pair_root_   = m.pair_root;
}

void StepRunner::reset_adapt_state() noexcept {
    adapt_rounds_        = 0;
    adapt_acc_rounds_    = 0;
    adapt_last_verified_ = 0;
    adapt_last_cap_      = 0;
    adapt_last_T_        = 1;
    adapt_conf_ema_      = 0.0f;
    adapt_ent_ema_       = 0.0f;
    adapt_acc_ema_       = 0.0f;
    adapt_k_             = adapt_ ? std::max<std::int32_t>(1, std::min(adapt_wide_cap_, mtp_k_))
                                  : mtp_k_;
}

void StepRunner::update_adapt_policy(const StepResult& r) noexcept {
    const float conf = (r.draft_confidence > 0.0f && std::isfinite(r.draft_confidence))
                           ? std::min(r.draft_confidence, 1.0f)
                           : 0.0f;
    const float ent  = (r.draft_entropy >= 0.0f && std::isfinite(r.draft_entropy))
                           ? r.draft_entropy
                           : 0.0f;
    if (adapt_rounds_ == 0) {
        adapt_conf_ema_ = conf;
        adapt_ent_ema_  = ent;
    } else {
        adapt_conf_ema_ = 0.5f * adapt_conf_ema_ + 0.5f * conf;
        adapt_ent_ema_  = 0.5f * adapt_ent_ema_ + 0.5f * ent;
    }
    ++adapt_rounds_;
    if (adapt_last_verified_ > 0 && adapt_last_cap_ > 0) {
        const float acc = std::clamp(static_cast<float>(r.accepted) /
                                         static_cast<float>(adapt_last_cap_),
                                     0.0f, 1.0f);
        adapt_acc_ema_ = adapt_acc_rounds_ == 0 ? acc : 0.7f * adapt_acc_ema_ + 0.3f * acc;
        ++adapt_acc_rounds_;
    }
    // Entropy is the Shannon entropy (nats) of the root draft q over the top-20 support, at most
    // ln(20) ~= 3.0. Penalise it by 0.10 per nat (capped at 2 nats) so a sharp q with a long tail
    // needs more top-1 mass to justify the wider verify.
    const float entropy_pen = 0.10f * std::min(std::max(adapt_ent_ema_, 0.0f), 2.0f);
    const float eff_conf    = std::clamp(adapt_conf_ema_ - entropy_pen, 0.0f, 1.0f);
    const bool have_acc     = adapt_acc_rounds_ > 0;
    const std::int32_t wide = std::max<std::int32_t>(1, std::min(adapt_wide_cap_, mtp_k_));
    const std::int32_t mid  = std::min<std::int32_t>(wide, 3);
    std::int32_t next       = 1;
    if (adapt_rounds_ <= 4) {
        // Warmup: one low-acceptance round at cold start must not collapse the width before the
        // EMA has seen the first few drafted rounds (the TREE6 first round typically accepts 1/5).
        next = wide;
    } else if (have_acc && adapt_acc_ema_ < 0.10f) {
        // Realised acceptance contradicts the drafter q: repeated near-total rejections fall to
        // the cheapest one-draft verify regardless of confidence.
        next = 1;
    } else if (have_acc && adapt_acc_ema_ < 0.20f) {
        // Poor acceptance: never widen beyond the T=4 rung.
        next = mid;
    } else if (eff_conf >= adapt_hi_) {
        next = wide;
    } else if (eff_conf >= adapt_lo_) {
        next = mid;
    } else if (have_acc && adapt_acc_ema_ >= 0.80f) {
        // Strong target agreement lets a moderately uncertain q keep the wide rung.
        next = wide;
    } else {
        next = 1;
    }
    adapt_k_ = std::clamp(next, 1, wide);
}

void StepRunner::reset_loop_runtime_state() noexcept {
    tail_mass_        = 0.0f;
    wide_head_        = false;
    raw_greedy_       = true;
    sampled_dflash_   = false;
    sampled_          = false;
    temperature_      = 0.0f;
    draft_confidence_ = 0.0f;
    draft_entropy_    = 0.0f;
    last_mtp_count_   = 0;
    last_mtp_.fill(0);
    reset_adapt_state();
}

void StepRunner::configure_loop_modes(std::span<const StepLoopMode> modes) {
    if (modes.empty() || modes.size() > kMaxLoopModes) {
        throw std::invalid_argument("StepRunner: loop mode allowlist must contain 1.." +
                                    std::to_string(kMaxLoopModes) + " entries");
    }
    for (std::size_t i = 0; i < modes.size(); ++i) {
        const StepLoopMode& m = modes[i];
        if (!std::isfinite(m.draft_temp) || m.draft_temp < 0.05f || m.draft_temp > 2.0f) {
            throw std::invalid_argument("StepRunner: loop mode " + std::to_string(i) +
                                        " draft temp is outside [0.05, 2.0]");
        }
        if (m.draft_topk < 1 || m.draft_topk > 20) {
            throw std::invalid_argument("StepRunner: loop mode " + std::to_string(i) +
                                        " draft topk is outside [1, 20]");
        }
        if (m.draft_vocab != 0 &&
            (m.draft_vocab < 128 || m.draft_vocab >= dims::kVocab || m.draft_vocab % 128 != 0)) {
            throw std::invalid_argument("StepRunner: loop mode " + std::to_string(i) +
                                        " draft vocab must be 0 or a 128-multiple < kVocab");
        }
        if (m.draft_vocab > 0 && !rt_.forward().is_exl3()) {
            throw std::invalid_argument("StepRunner: loop mode " + std::to_string(i) +
                                        " draft vocab requires an EXL3 checkpoint");
        }
    }
    loop_modes_.fill(StepLoopMode{});
    for (std::size_t i = 0; i < modes.size(); ++i) loop_modes_[i] = modes[i];
    loop_mode_count_ = modes.size();
    active_loop_mode_ = 0;
    apply_loop_mode_fields(0);
    reset_loop_runtime_state();
}

bool StepRunner::activate_loop_mode(std::size_t slot) {
    if (slot >= loop_mode_count_) throw std::out_of_range("StepRunner: loop mode out of range");
    if (slot == active_loop_mode_) return false;
    active_loop_mode_ = slot;
    apply_loop_mode_fields(slot);
    reset_loop_runtime_state();
    hipStream_t s = rt_.stream();
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    // Drop any stale proposal q/counters/scratch from the previous mode. set_sampling() rewrites
    // both configs before the request runs; graphs from this mode live in graphs_[slot].
    dev_.fill(0);
    std::memset(in_host_, 0, sizeof(StepInDev));
    std::memset(out_host_, 0, sizeof(StepOutDev));
    return true;
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    tail_mass_ = 0.0f;
    wide_head_ = false;
    sampled_        = config.temperature > 0.0f;
    temperature_    = config.temperature;
    sampled_dflash_ = sampled_spec_gate_ && sampled_;
    raw_greedy_ =
        !sampled_ && config.presence_penalty == 0.0f && config.frequency_penalty == 0.0f;
    reset_adapt_state();
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    // Proposal-side config: identical to the target config except the temperature is scaled by
    // QWR_MTP_DRAFT_TEMP. q is drawn from this config and exported, and the exact verifier tests
    // the draft against that same q, so the emitted marginal is still the target p.
    k::SamplingConfig cd = c;
    if (cd.temperature > 0.0f) {
        cd.temperature *= draft_temp_;
        if (draft_topk_ < cd.top_k || cd.top_k <= 0 || cd.top_k >= 20) cd.top_k = draft_topk_;
    }
    hipStream_t s       = rt_.stream();
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    QWR_HIP_CHECK(hipMemsetAsync(token_counts_, 0, sizeof(std::int32_t) * dims::kVocab, s));
    QWR_HIP_CHECK(hipMemcpyAsync(config_dev_, &c, sizeof(c), hipMemcpyHostToDevice, s));
    QWR_HIP_CHECK(hipMemcpyAsync(draft_config_dev_, &cd, sizeof(cd), hipMemcpyHostToDevice, s));
    QWR_HIP_CHECK(hipStreamSynchronize(s));
}

void StepRunner::reset_graphs() {
    for (auto& mode_banks : graphs_)
        for (auto& bank : mode_banks)
            for (auto& g : bank) g.reset();
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    hipStream_t s = rt_.stream();
    const bool saved_wide    = wide_head_;
    const bool saved_raw     = raw_greedy_;
    const bool saved_sd      = sampled_dflash_;
    const float saved_tmp    = temperature_;
    const bool saved_sampled = sampled_;
    const bool draft_en      = mtp_ || dflash_;
    auto& mode_graphs        = graphs_[active_loop_mode_];
    std::vector<std::int32_t> widths;
    if (dflash_) {
        widths = {1, dflash_slots_ + 1};
    } else if (mtp_) {
        // MTP verify width is T = k + 1 for every k the controller may pick (1..mtp_k_). Both the
        // greedy and the sampled draft chains are device-only, so both draft modes are captured.
        widths.clear();
        for (std::int32_t k = 1; k <= mtp_k_; ++k) widths.push_back(k + 1);
    } else {
        widths = {1};
    }
    try {
        // Mode 0 is the sampled no-draft graph (non-DFlash/non-MTP builds only: a DFlash/MTP
        // sampled step with drafts is mode 2 and never reuses it). Mode 1 is raw-greedy; mode 2 is
        // sampled with the exact verifier and the draft block.
        // Bank 3 is the same exact Tree4 verifier with a wider *next* MTP head.
        for (int m = 0; m < (bands_ ? 4 : 3); ++m) {
            wide_head_ = m == 3;
            if (m == 0 && (dflash_ || mtp_)) continue;
            if (m >= 2 && !sampled_spec_gate_) continue;
            raw_greedy_     = (m == 1);
            temperature_    = (m == 1) ? 0.0f : 1.0f;
            sampled_dflash_ = (m >= 2);
            sampled_        = (m != 1);
            auto& bank      = mode_graphs[std::size_t(m)];
            for (const std::int32_t T : widths) {
                if (wide_head_ && T != 4) continue;
                if (T > dims::kMaxGraphWidth || bank[std::size_t(T)]) continue;
                for (std::int32_t j = 0; j < T; ++j) in_host_->positions[j] = 0;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                bank[std::size_t(T)] = std::move(g);
                graph_dense_[active_loop_mode_][std::size_t(m)][std::size_t(T)] =
                    qsa_step_dense(0, T) ? 1 : 0;
            }
        }
        QWR_HIP_CHECK(hipStreamSynchronize(s));
    } catch (...) {
        wide_head_      = saved_wide;
        raw_greedy_     = saved_raw;
        sampled_dflash_ = saved_sd;
        temperature_    = saved_tmp;
        sampled_        = saved_sampled;
        throw;
    }
    wide_head_      = saved_wide;
    raw_greedy_     = saved_raw;
    sampled_dflash_ = saved_sd;
    temperature_    = saved_tmp;
    sampled_        = saved_sampled;
}

void StepRunner::enqueue_mtp(std::int32_t T, const float* x_src, hipStream_t s,
                             bool transition_done) {
    Forward& fwd            = rt_.forward();
    Workspace& ws           = rt_.ws();
    const Exl3MtpWeights& m = rt_.exl3_weights().mtp();
    // QWR_MTP_TREE4: the sampled bank produces the two-branch tree; the raw-greedy bank keeps the
    // deployed K-draft chain (a greedy tree would need its own argmax verifier, and greedy MTP is a
    // separate, already-fused path).
    const bool tree4_prod = tree4_ && sampled_dflash_;
    const bool tree6_prod = tree6_ && sampled_dflash_;
    const bool chain4_prod = chain4_ && sampled_dflash_;
    const bool chain6_prod = chain6_ && sampled_dflash_;
    const bool tree_prod  = tree4_prod || tree6_prod;
    const bool mtp_tree   = (tree4_prod && T == 4) || (tree6_prod && T == 6);
    const bool inplace_props = va_resident_enabled();
    // The verifier consumed dists_->bridge earlier in this step on the same stream, so the producer
    // may overwrite it in place for the next round instead of staging in `next` and copying.
    k::DraftDistribution* prop_dists = inplace_props ? dists_->bridge : dists_->next;
    // QWR_W20_CHAIN4/6: the linear chains reuse the tree-style MTP transition/select row path
    // (branch_mode stays 0, so it selects the accepted row of the linear chain), while the MTP
    // layer KV prep and the target verify both stay on the plain linear path (no tree flag).
    const bool mtp_tree_state =
        mtp_tree || (chain4_prod && T == 4) || (chain6_prod && T == 6);
    if (!transition_done) {
        step_mtp_transition(in_dev_, out_dev_, T, scratch_, s, mtp_tree_state);
    }
    // Draft i is the target of the MTP layer state at bridge_pos+i. The layer at bridge_pos
    // consumes the accepted target hidden + next-token embedding; each following layer consumes
    // the previous MTP hidden (staged in x_ar_) + the previous draft token's embedding and
    // appends its KV/indexer row at ar_positions[i-1]. Verification then runs T = k+1.
    const std::int32_t offered = mtp_k_;
    std::int32_t host_max_pos = 0;
    for (std::int32_t j = 0; j < T; ++j)
        host_max_pos = std::max(host_max_pos, in_host_->positions[j]);
    const std::int32_t mtp_pos_bound = std::max<std::int32_t>(0, host_max_pos + 4 * T + 8);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.last_position = mtp_pos_bound;
    // In tree4 mode, pass the real tree positions [p0, p0+1, p0+2, p0+1] so row 3 gets RoPE(p0+1),
    // stages its K/V into kMtpCache's k_tree/v_tree, and commits into p0+1 iff Branch B wins.
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        // T=1 target step: one full MTP layer at bridge_pos seeds the draft chain.
        fwd.mtp_layer(m, x_src, bio, s);
        fwd.mtp_final_mixer(m, ws.X_mtp, 1, ws.mix_bf16, s);
        // The first chained layer reads the MTP hidden, so stage it in x_ar_ (X_mtp is the next
        // layer's output and may not alias x_src). The draft kernels perform that copy.
        draft_and_advance(&scratch_->bridge_pos, 0, &prop_dists[0], s,
                          offered > 1 ? ws.X_mtp : nullptr, offered > 1 ? x_ar_ : nullptr);
    } else {
        // Verify round: append the MTP layer's KV/indexer state for the candidate batch, move the
        // accepted row to row 0, then finish only that row before chaining the drafts.
        if (mtp_tree) step_set_tree4_verify(true);
        fwd.mtp_layer_kv_prep(m, x_src, bio, s);
        tick(5, s);
        if (mtp_tree) {
            step_set_tree4_verify(false);
            const auto& cache = rt_.state().qsa(kMtpCache);
            const bool stage = T == 4 && k::indexer_tree4_enabled();
            k::qsa_commit_tree4(const_cast<k::QsaKvCache&>(cache.kv),
                                &in_dev_->positions[0], &scratch_->branch_mode, s,
                                stage ? cache.ring : nullptr, stage ? cache.block_keys : nullptr);
        }
        // Dense QSA skips q_idx preparation and never runs indexer_score_topk on this draft row;
        // skip the unused q_idx row copy with the same conservative regime/position bound.
        const bool dense_mtp = T <= dims::kMaxStepTokens && qsa_step_dense(host_max_pos, T);
        step_select_mtp_qsa(ws.q, ws.q_stage, dims::kQsaQProjRows, ws.q_idx, ws.inj, ws.X_mtp,
                            out_dev_, x_ar_, s, mtp_tree_state, scratch_, T == 6 ? 4 : 3,
                            !dense_mtp);
        StepIo single;
        single.T         = 1;
        single.positions = &scratch_->bridge_pos;
        single.last_position = mtp_pos_bound;
        if (ticks_.p) single.phase_ticks = static_cast<std::uint64_t*>(ticks_.p) + 11;
        single.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(m, x_ar_, single, s);
        fwd.mtp_final_mixer(m, x_ar_, 1, ws.mix_bf16, s);
        tick(6, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &prop_dists[0], s);
        tick(7, s);
    }
    // TREE4 chains 2 slots (0, 1) + 1 sibling; TREE6 chains 3 slots (0, 1, 2) + 2 siblings.
    // CHAIN4 (tree4_prod/tree6_prod false) chains all offered = 3 slots sequentially (0, 1, 2).
    // CHAIN6 chains all offered=5 slots by default; QWR_W20_CHAIN6_SHALLOW/TAIL chains only
    // chain6_tail_ real layers and draws the tail slots from the last real draft distribution.
    const std::int32_t chained =
        tree6_prod   ? std::min<std::int32_t>(offered, 3)
        : tree4_prod ? std::min<std::int32_t>(offered, 2)
        : chain6_prod ? std::min<std::int32_t>(offered, chain6_tail_)
                      : offered;
    for (std::int32_t slot = 1; slot < chained; ++slot) {
        StepIo next;
        next.T         = 1;
        next.tokens    = &scratch_->ar_token[slot - 1];
        next.positions = &scratch_->ar_positions[slot - 1];
        next.last_position = mtp_pos_bound;
        next.pass      = Pass::Decode;
        fwd.mtp_layer(m, x_ar_, next, s);
        fwd.mtp_final_mixer(m, ws.X_mtp, 1, ws.mix_bf16, s);
        if (slot == 1) tick(8, s);
        draft_and_advance(&scratch_->ar_positions[slot - 1], slot, &prop_dists[slot], s,
                          ws.X_mtp, x_ar_);
        if (slot == 1) tick(9, s);
    }
    if (chain6_prod && chained < offered) {
        // QWR_W20_CHAIN6_SHALLOW: the tail slots reuse q[chained-1] as proposal distribution.
        // Drafts are independent draws from that snapshot (no exclusion, so q is unchanged) and the
        // snapshot is exported into dists_->next[chained..offered) so the bridge qpair equals the
        // proposal for every tail slot. Positions use the same ar_positions[slot-1] key as the
        // full chain; no MTP-layer KV rows are written for tail slots (the next verify round
        // overwrites its p0..p0+5 MTP rows before any read).
        const std::int32_t qslot = chained - 1;
        step_chain6_tail_sample(&prop_dists[qslot], &scratch_->ar_positions[qslot],
                                offered - chained, config_dev_,
                                &out_dev_->mtp_drafts[chained], &scratch_->ar_token[chained],
                                &prop_dists[chained], s);
    }
    if (tree6_prod && offered >= 5) {
        step_tree6_siblings_sample(&prop_dists[0], &out_dev_->mtp_drafts[0],
                                   &scratch_->bridge_pos, config_dev_, &out_dev_->mtp_drafts[3],
                                   &out_dev_->mtp_drafts[4], s);
        QWR_HIP_CHECK(hipMemcpyAsync(&prop_dists[3], &prop_dists[0],
                                     sizeof(k::DraftDistribution), hipMemcpyDeviceToDevice, s));
        QWR_HIP_CHECK(hipMemcpyAsync(&prop_dists[4], &prop_dists[0],
                                     sizeof(k::DraftDistribution), hipMemcpyDeviceToDevice, s));
    } else if (tree4_prod && offered >= 3) {
        if (wildcard_) {
            // QWR_W18_WILDCARD: draw the sibling from the flattened leftover tail q_s and export
            // that exact proposal in dists_->next[2] so the bridge carries q_s to the verifier.
            step_w18_leftover_sibling_sample(
                &prop_dists[0], &out_dev_->mtp_drafts[0], &scratch_->bridge_pos, config_dev_,
                &out_dev_->mtp_drafts[2], &prop_dists[2], s);
        } else {
            step_tree4_sibling_sample(&prop_dists[0], &out_dev_->mtp_drafts[0],
                                      &scratch_->bridge_pos, config_dev_,
                                      &out_dev_->mtp_drafts[2], s);
            // Slot 2's draft was drawn from the slot-0 distribution (its sibling exclusion is
            // folded in by the verifier), so the exported q snapshot carries q0 there too. Keeps
            // the bridge self-consistent for the telemetry and for any narrower chain fallback.
            QWR_HIP_CHECK(hipMemcpyAsync(&prop_dists[2], &prop_dists[0],
                                         sizeof(k::DraftDistribution), hipMemcpyDeviceToDevice, s));
        }
    }
    if (sampled_dflash_) {
        // The verifier consumes this q snapshot on the next call: draft_kind couples the drafts
        // to it, and the exact accept/residual walk needs the distribution they were drawn from.
        // The policy signal is accumulated in the device arena so the captured step never writes
        // host memory; finish() reads it after the stream sync.
        step_draft_confidence(prop_dists, offered, draft_stats_dev_, draft_stats_dev_ + 1, s);
        if (!inplace_props) {
            QWR_HIP_CHECK(hipMemcpyAsync(dists_->bridge, prop_dists, sizeof(dists_->bridge),
                                         hipMemcpyDeviceToDevice, s));
        }
    }
}

// Diagnostic sampled runs only. Snapshot before the next projection reuses ws.logits.
// Four target rows plus the root and continuation proposals share this buffer.
void StepRunner::audit_copy(const float* logits, int row, int n, hipStream_t s) {
    if (audit_.p)
        QWR_HIP_CHECK(hipMemcpyAsync(static_cast<float*>(audit_.p) + row * dims::kVocab,
                                     logits, n * sizeof(float), hipMemcpyDeviceToDevice, s));
}

void StepRunner::audit_dump(int T, bool draft) {
    if (!audit_.p || !sampled_dflash_ || T > 4) return;
    if (bands_ && draft) {
        audit_cols_[0] = band_columns(0);
        audit_cols_[1] = band_columns(1);
    }
    std::vector<float> v(6 * dims::kVocab);
    QWR_HIP_CHECK(hipMemcpy(v.data(), audit_.p, v.size() * sizeof(float), hipMemcpyDeviceToHost));
    // Audit mode 2 ranks the logits the samplers see, including the actual
    // prefix penalties. The counts at this point include the just-emitted
    // tokens, so rewind them only for the target columns.
    const bool adjusted = std::atoi(std::getenv("QWR_ASTRA_AUDIT")) == 2;
    if (adjusted) {
        std::vector<std::int32_t> counts(dims::kVocab);
        k::SamplingConfig cfg{};
        QWR_HIP_CHECK(hipMemcpy(&cfg, config_dev_, sizeof(cfg), hipMemcpyDeviceToHost));
        QWR_HIP_CHECK(hipMemcpy(counts.data(), token_counts_, counts.size()*sizeof(int), hipMemcpyDeviceToHost));
        auto adjust = [&](int row, int n) {
            float* x = v.data() + row * dims::kVocab;
            for (int j = 0; j < n; ++j)
                if (counts[j] > 0) x[j] -= cfg.presence_penalty + cfg.frequency_penalty * counts[j];
        };
        if (draft) {
            adjust(4, audit_cols_[0]);
            if (mtp_k_ >= 2) adjust(5, audit_cols_[1]);
        }
        for (int i = 0; i < out_host_->licensed_count; ++i) --counts[out_host_->licensed[i]];
        for (int row = 0; row < T; ++row) {
            const int start = row == 3 ? 2 : 0;
            for (int i = start; i < row; ++i) ++counts[in_host_->drafts[i]];
            adjust(row, dims::kVocab);
            for (int i = start; i < row; ++i) --counts[in_host_->drafts[i]];
        }
    }
    std::fprintf(stderr, "[audit] %d %d %d %d", in_host_->positions[0], T,
                 out_host_->accepted, out_host_->anchor);
    if (adjusted) std::fprintf(stderr, " %d %d %d", in_host_->drafts[0], in_host_->drafts[1], in_host_->drafts[2]);
    for (int r = 0; r < 6; ++r) {
        if (r >= T && r < 4) continue;
        if (r >= 4 && (!draft || r - 4 >= mtp_k_)) continue;
        const int n = r < 4 ? dims::kVocab : audit_cols_[r - 4];
        const float* p = v.data() + r * dims::kVocab;
        std::uint64_t h = 14695981039346656037ull;
        int top[20] = {};
        int used = 0;
        for (int i = 0; i < n; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, p + i, sizeof(bits));
            h = (h ^ bits) * 1099511628211ull;
            if (used == 20 && p[i] <= p[top[19]]) continue;
            int j = used < 20 ? used++ : 19;
            while (j > 0 && p[i] > p[top[j - 1]]) {
                top[j] = top[j - 1];
                --j;
            }
            top[j] = i;
        }
        std::fprintf(stderr, " | %d %d %016llx", r, n, static_cast<unsigned long long>(h));
        for (int i : top) std::fprintf(stderr, " %d %.9g", i, p[i]);
    }
    std::fputc('\n', stderr);
}

std::int32_t StepRunner::band_columns(int slot) const {
    // All lengths are whole 128-column trellis tiles. Include the high-ID
    // vocabulary when the accepted output has recently used it.
    if (wide_head_) return slot == 0 ? dims::kVocab - 128 : 196608;
    if (bands_ == 2) return slot == 0 ? 131072 : 65536;
    return slot == 0 ? 98304 : 49152;
}

void StepRunner::draft_and_advance(const std::int32_t* position, std::int32_t slot,
                                   k::DraftDistribution* dist, hipStream_t s,
                                   const float* src_hidden, float* dst_hidden) {
    Forward& fwd  = rt_.forward();
    Workspace& ws = rt_.ws();
    // QWR_W12_MOON_SHORTHEAD: the draft head scores only the shortlist prefix, and the draft
    // sampler below is told that same domain. q is therefore normalized over the shortlist ids the
    // verifier receives, and the target p is still the full-head distribution: exact.
    // Both root siblings use q0, while q1 only matters on acceptance of branch A.
    // Move draft columns to the root without widening the target or reallocating
    // logits. The sampler must see exactly the columns written by this launch.
    static const int root_cols = [] {
        const char* v = std::getenv("QWR_ASTRA_ROOT_COLS");
        if (!v) return 0;
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        return *end == '\0' && n >= 128 && n < dims::kVocab && n % 128 == 0
                   ? static_cast<int>(n) : 0;
    }();
    const bool widen_root =
        slot == 0 && (tree4_ || tree6_ || chain4_ || chain6_) && sampled_dflash_ &&
                            draft_vocab_ > 0 && root_cols > draft_vocab_;
    const std::int32_t dv = bands_ && sampled_dflash_ ? band_columns(slot)
                            : widen_root ? root_cols : (draft_vocab_ > 0 ? draft_vocab_ : dims::kVocab);
    if (draft_vocab_ > 0) {
        lm_head_shortlist(rt_.exl3_weights().lm_head(), ws.mix_bf16, 1, dv, ws.logits,
                          ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        fwd.lm_head(ws.mix_bf16, 1, ws.logits, s);
    }
    if (audit_.p && slot < 2) {
        audit_cols_[slot] = dv;
        audit_copy(ws.logits, 4 + slot, dv, s);
    }
    if (raw_greedy_) {
        // Deterministic draft: the kernel copies the previous MTP hidden into x_ar_ so the next
        // layer can run after X_mtp is overwritten, and exports the point-mass marker (n = 0).
        step_greedy_draft_advance(ws.logits, dv, nullptr, src_hidden, dst_hidden,
                                  out_dev_, scratch_, dist, slot, s);
        return;
    }
    // The sampled overload draws from the same truncated top-20 q that it exports into `dist`, so
    // the exact verifier can consume the draft unchanged. It performs the hidden staging too.
    // force_sampled keeps MTP exact even without QWR_SPEC_SAMPLED: the verifier is armed by
    // QWR_MTP alone, so the producer must never silently fall back to the point mass.
    // draft_temp_ != 1.0 hands the kernel the proposal-only config; the default keeps config_dev_
    // so the master path stays byte-for-byte identical.
    const k::SamplingConfig* dcfg =
        (draft_temp_ != 1.0f || draft_topk_ != 20) ? draft_config_dev_ : config_dev_;
    static const bool triple6 = [] {
        const char* v = std::getenv("QWR_C14_TREE6_TRIPLE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool use_det_root =
        slot == 0 && sampled_dflash_ &&
        ((pair_root_ && tree4_ && mtp_k_ == 3) || (triple6 && tree6_ && mtp_k_ == 5));
    step_greedy_draft_advance(ws.logits, dv, nullptr, src_hidden, dst_hidden, out_dev_,
                              scratch_, dist, slot, s, dcfg, position,
                              /*force_sampled=*/true, use_det_root);
}

void StepRunner::enqueue_sampled_accept(std::int32_t T, hipStream_t s) {
    // Exact stochastic verification against the [T][vocab] target logits. `length` is the input
    // position of the anchor column (the verifier keys the plain-sampler stream by absolute
    // position); `dists_->bridge` is the q snapshot for the incoming drafts, and `draft_kind`
    // (device) says the drafts are coupled to that q.
    ModelState& st = rt_.state();
    Workspace& ws  = rt_.ws();
    const k::SpeculativeSamplingOptions options{1, k::kSpecTargetSupport};
    const std::int32_t k = T - 1;
    k::speculative_accept(in_dev_->tokens, ws.logits, in_dev_->drafts, &in_dev_->k, k,
                          dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor,
                          out_dev_->licensed, &out_dev_->licensed_count, &out_dev_->accepted,
                          ws.accept_ws, ws.accept_ws_bytes, s, dists_->bridge,
                          &in_dev_->draft_kind, &options);
    // Same GDN commit the fused greedy verifier performs for its accepted prefix.
    step_set_gdn_commit(out_dev_, st.gdn_control(), s);
}

void StepRunner::enqueue_step(std::int32_t T, hipStream_t s, bool draft) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    static const bool kProfile = std::getenv("QWR_PROFILE_LAYER") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms  = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = now();
    hipStream_t fold_bg = nullptr;
    // QWR_MTP_TREE4: this round verifies the 4-wide tree only in the sampled bank at T=4, and only
    // when the round actually drafts (a context-edge T=4 step is a plain chain over consecutive
    // positions, because step() only forces the tree when the budget allows it).
    const bool tree4_step = tree4_ && T == 4 && sampled_dflash_ && draft;
    const bool tree6_step = tree6_ && T == 6 && sampled_dflash_ && draft;
    const bool chain4_step = chain4_ && T == 4 && sampled_dflash_ && draft;
    const bool chain6_step = chain6_ && T == 6 && sampled_dflash_ && draft;
    const bool tree       = tree4_step || tree6_step;
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    static const bool ple_mapped = [] {
        const char* v = std::getenv("QWR_SUP8_PLE_MAPPED");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (ple_mapped && rt_.has_ple() && rt_.ple_dev_ptr() != nullptr &&
        rt_.ple_staging_device() != nullptr) {
        const std::size_t ple_bytes = std::min(
            rt_.ple_buf_bytes(),
            std::size_t(T) * dims::kPleHeads * std::size_t(rt_.ple_store().row_bytes()));
        step_copy(rt_.ple_dev_ptr(), rt_.ple_staging_device(), ple_bytes, s);
    }
    tick(0, s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    std::int32_t host_max_pos = 0;
    for (std::int32_t j = 0; j < T; ++j)
        host_max_pos = std::max(host_max_pos, in_host_->positions[j]);
    io.last_position   = host_max_pos + 4 * T + 8;
    io.ple_history_dev = in_dev_->ple_history;
    if (ticks_.p) io.phase_ticks = static_cast<std::uint64_t*>(ticks_.p) + 16;
    fwd.embed(io, s);
    step_set_tree4_verify(tree);
    fwd.all_layers(io, s);
    tick(1, s);
    step_set_tree4_verify(false);
    const auto t1 = now();
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    // Raw-greedy DFlash/MTP verify at T = 2..8: the head writes one top-2 key per 128-column chunk
    // and the verifier merges them, so the [T][vocab] FP32 logits matrix is never materialized. Every
    // other mode (sampled, plain, T = 1, T > 8, logit diagnostics) keeps the logits path.
    const bool head_fused = head_fuse_ && (dflash_ || mtp_) && raw_greedy_ && !logit_diagnostics_ &&
                            T >= 2 && T <= 8 && fwd.is_exl3() && ws.head_chunks != nullptr;
    fwd.final_mixer_auto(ws.X, T, ws.mix_bf16, s);
    if (head_fused) {
        fwd.lm_head_argmax(ws.mix_bf16, T, ws.head_chunks, s);
    } else {
        fwd.lm_head(ws.mix_bf16, T, ws.logits, s);
    }
    tick(2, s);
    if (sampled_dflash_ && T <= 4) audit_copy(ws.logits, 0, T * dims::kVocab, s);
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    const auto t2 = now();
    bool transition_done = false;
    if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    if (T == 1) {
        if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, config_dev_,
                                 draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            if (sampler_fast_ && sampled_) {
                step_sample_tiled(ws.logits, dims::kVocab, config_dev_, in_dev_->positions,
                                  k::kSamplePurposeDecode, &out_dev_->licensed[0], ws.sample_ws,
                                  ws.sample_ws_bytes, s);
            } else {
                step_sample(ws.logits, dims::kVocab, config_dev_, in_dev_->positions,
                            k::kSamplePurposeDecode, &out_dev_->licensed[0], s);
            }
            step_finish_single(in_dev_, out_dev_, s);
        }
    } else {
        if (head_fused) {
            step_greedy_verify_accept_chunks(ws.head_chunks, T, dims::kVocab / 128, in_dev_,
                                             out_dev_, scratch_, st.gdn_control(), config_dev_,
                                             draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (sampled_dflash_) {
            // Exact accept/correction/bonus over the target top-20, using the drafter's q. This is
            // the only non-greedy verify that licenses draft tokens.
            if (tree6_step) {
                const k::SpeculativeSamplingOptions tree_opts{1, k::kSpecTargetSupport};
                k::speculative_accept_tree6(ws.logits, in_dev_->drafts, &in_dev_->positions[0],
                                            dims::kVocab, config_dev_, &out_dev_->length,
                                            &out_dev_->anchor, out_dev_->licensed,
                                            &out_dev_->licensed_count, &out_dev_->accepted,
                                            &scratch_->branch_mode, ws.accept_ws,
                                            ws.accept_ws_bytes, s, dists_->bridge, &tree_opts);
                step_set_gdn_commit(out_dev_, st.gdn_control(), s);
            } else if (tree4_step) {
                // QWR_MTP_TREE4: drafts = [d0_a, d1_a, d0_b]; qpair[0] = q0 (d0_a and the sibling
                // d0_b were drawn from it), qpair[1] = the slot-1 continuation distribution.
                const k::SpeculativeSamplingOptions tree_opts{1, k::kSpecTargetSupport};
                if (wildcard_) {
                    // QWR_W18_WILDCARD: qpair[2] carries the flattened leftover-tail sibling
                    // proposal q_s drawn by step_w18_leftover_sibling_sample.
                    k::speculative_accept_tree4_w18(
                        ws.logits, in_dev_->drafts, &in_dev_->positions[0], dims::kVocab,
                        config_dev_, &out_dev_->length, &out_dev_->anchor, out_dev_->licensed,
                        &out_dev_->licensed_count, &out_dev_->accepted, &scratch_->branch_mode,
                        ws.accept_ws, ws.accept_ws_bytes, s, dists_->bridge, &tree_opts);
                } else {
                    k::speculative_accept_tree4(ws.logits, in_dev_->drafts, &in_dev_->positions[0],
                                                dims::kVocab, config_dev_, &out_dev_->length,
                                                &out_dev_->anchor, out_dev_->licensed,
                                                &out_dev_->licensed_count, &out_dev_->accepted,
                                                &scratch_->branch_mode, ws.accept_ws,
                                                ws.accept_ws_bytes, s, dists_->bridge, &tree_opts);
                }
                step_set_gdn_commit(out_dev_, st.gdn_control(), s);
            } else if (chain4_step) {
                // QWR_W20_CHAIN4: exact TREE6 branch-A chain verifier over columns 0..3, no
                // sibling tests; linear chain forward stays active (step_tree4_verify false).
                const k::SpeculativeSamplingOptions chain_opts{1, k::kSpecTargetSupport};
                k::speculative_accept_chain4(ws.logits, in_dev_->drafts, &in_dev_->positions[0],
                                             dims::kVocab, config_dev_, &out_dev_->length,
                                             &out_dev_->anchor, out_dev_->licensed,
                                             &out_dev_->licensed_count, &out_dev_->accepted,
                                             &scratch_->branch_mode, ws.accept_ws,
                                             ws.accept_ws_bytes, s, dists_->bridge, &chain_opts);
                step_set_gdn_commit(out_dev_, st.gdn_control(), s);
            } else if (chain6_step) {
                // QWR_W20_CHAIN6: exact TREE6 branch-A chain verifier over columns 0..5, no
                // sibling tests; linear chain forward stays active (step_tree4_verify false).
                const k::SpeculativeSamplingOptions chain_opts{1, k::kSpecTargetSupport};
                k::speculative_accept_chain6(ws.logits, in_dev_->drafts, &in_dev_->positions[0],
                                             dims::kVocab, config_dev_, &out_dev_->length,
                                             &out_dev_->anchor, out_dev_->licensed,
                                             &out_dev_->licensed_count, &out_dev_->accepted,
                                             &scratch_->branch_mode, ws.accept_ws,
                                             ws.accept_ws_bytes, s, dists_->bridge, &chain_opts);
                step_set_gdn_commit(out_dev_, st.gdn_control(), s);
            } else {
                // Plain linear exact chain (incl. QWR_W20_CHAIN4 k=3 at T=4): consumes drafts[0..k)
                // against bridge q[0..k) and the linear round-local penalty overlay.
                enqueue_sampled_accept(T, s);
            }
        } else {
            // Master fallback for a sampled request with no exact verifier (the engine never
            // requests drafts here): keep the plain path's bookkeeping and the greedy accept.
            QWR_HIP_CHECK(hipMemcpyAsync(&out_dev_->length, &in_dev_->length, sizeof(std::int32_t),
                                         hipMemcpyDeviceToDevice, s));
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, false, s);
        }
        // QWR_SUP_FORK=1 (default OFF): the GDN fold and the PLE conv fold replay the verify round's
        // recorded columns into the state pool / conv state and touch nothing the MTP draft block
        // below reads (the MTP layer is QSA, its cache is a separate state bank), so they run
        // concurrently on the aux stream while the draft block runs here. Fork/join are event nodes
        // of the same captured HIP graph; the join is at the end of the step, after enqueue_mtp.
        tick(3, s);
        hipStream_t aux = fwd.context().aux_stream;
        if (draft && fold_fork_ != nullptr && fold_join_ != nullptr && aux != nullptr) {
            QWR_HIP_CHECK(hipEventRecord(fold_fork_, s));
            QWR_HIP_CHECK(hipStreamWaitEvent(aux, fold_fork_, 0));
            fold_bg = aux;
        }
        const hipStream_t fbs = fold_bg != nullptr ? fold_bg : s;
        if (tree) {
            // QWR_MTP_TREE4: the committed path is either the prefix [0, accepted] (branch 0) or
            // columns [0, 3] (branch 1, d0_b at p0+1). The branch marker is on the device, so the
            // same captured launches replay for either branch.
            k::gdn_fold_tree4(st.gdn_pool().recurrent, st.gdn_records(),
                              &st.gdn_control()->commit, &scratch_->branch_mode, fbs, T,
                              fold_bg ? bg_fold_ctas_ : 0);
            for (std::int32_t c = 0; c < kQsaCaches; ++c) {
                // Commits the staged KV row into p0+1 on branch B (no-op on branch A).
                const bool stage = tree4_step && k::indexer_tree4_enabled();
                k::qsa_commit_tree4(const_cast<k::QsaKvCache&>(st.qsa(c).kv), &in_dev_->positions[0],
                                    &scratch_->branch_mode, fbs, stage ? st.qsa(c).ring : nullptr,
                                    stage ? st.qsa(c).block_keys : nullptr);
            }
            step_ple_fold_tree4(st.ple_conv_state(), ws.c_record, &st.gdn_control()->commit,
                                &scratch_->branch_mode, T, fbs);
        } else {
            k::gdn_fold(st.gdn_pool(), st.gdn_records(), st.gdn_control(), T, fbs,
                        fold_bg ? bg_fold_ctas_ : 0);
            k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_->licensed_count, T, fbs);
        }
    }
    if (kProfile) QWR_HIP_CHECK(hipStreamSynchronize(s));
    const auto t3 = now();
    tick(4, s);
    if (dflash_) {
        fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s);
        if (draft) {
            const k::SamplingConfig* df_cfg =
                (draft_temp_ != 1.0f || draft_topk_ != 20) ? draft_config_dev_ : config_dev_;
            const bool inplace_props = va_resident_enabled();
            k::DraftDistribution* prop_dists =
                inplace_props ? dists_->bridge : dists_->next;
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, df_cfg,
                                   out_dev_->mtp_drafts, prop_dists, s, sampled_dflash_);
            if (sampled_dflash_) {
                // Draft-side policy signal (q of the first new slot) and the q snapshot the next
                // step's verify consumes. In the default path `next` is overwritten by every draft
                // block, so `bridge` is copied as the stable source; the in-place path lets the
                // verifier consume `bridge` first on this stream and the block refill it directly.
                step_draft_confidence(prop_dists, dflash_slots_, draft_stats_dev_,
                                      draft_stats_dev_ + 1, s);
                if (!inplace_props) {
                    QWR_HIP_CHECK(hipMemcpyAsync(dists_->bridge, prop_dists,
                                                 sizeof(dists_->bridge), hipMemcpyDeviceToDevice,
                                                 s));
                }
            }
        }
    } else if (draft && mtp_) {
        enqueue_mtp(T, ws.X, s, transition_done);
    }
    if (kProfile) {
        QWR_HIP_CHECK(hipStreamSynchronize(s));
        const auto t4 = now();
        std::printf("[prof step%02d] layers=%.2f mixhead=%.2f accept=%.2f dflash=%.2f\n", T,
                    ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
    }
    if (fold_bg != nullptr) {
        QWR_HIP_CHECK(hipEventRecord(fold_join_, fold_bg));
        QWR_HIP_CHECK(hipStreamWaitEvent(s, fold_join_, 0));
    }
    fwd.join_background(s);
    if (ticks_.p) {
        tick(10, s);
        step_copy(trace_.device_ptr(), ticks_.p, trace_bytes, s);
    }
    const bool publish_stats = draft && sampled_dflash_ && draft_stats_mapped_ != nullptr;
    if (publish_stats && va_resident_enabled()) {
        // The device stats sit directly after StepOutDev and the mapped stats directly after
        // out_mapped_, so one 288-byte copy publishes both outputs.
        step_copy(out_mapped_, out_dev_, sizeof(StepOutDev) + 16, s);
    } else {
        step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
        if (publish_stats) step_copy(draft_stats_mapped_, draft_stats_dev_, 16, s);
    }
    if (spin_sync_ && done_seq_mapped_ != nullptr) {
        step_signal_done(done_seq_mapped_, in_dev_, s);
    }
}

StepResult StepRunner::finish(double seconds, bool draft) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(std::int32_t) * std::size_t(r.count));
    const std::int32_t max_d = dflash_ ? dflash_slots_ : (mtp_ ? mtp_k_ : 1);
    r.mtp_count              = draft ? max_d : 0;
    // first_token leaves in_host_->k == 0; any verify step records the actual k it launched
    // (including a context-edge round that verifies drafts without producing next drafts).
    r.verified_drafts        = std::max<std::int32_t>(0, in_host_->k);
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(std::int32_t) * std::size_t(max_d));
    if (logit_diagnostics_)
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    if (sampled_dflash_ && draft) {
        if (draft_stats_host_ != nullptr) {
            draft_confidence_  = draft_stats_host_[0];
            draft_entropy_     = draft_stats_host_[1];
        } else {
            // The stats were produced on the device (graph-capturable); the caller already synchronized
            // the stream before finish(), so this two-float copy never lands inside the graph.
            QWR_HIP_CHECK(hipMemcpy(&draft_confidence_, draft_stats_dev_, sizeof(float),
                                    hipMemcpyDeviceToHost));
            QWR_HIP_CHECK(
                hipMemcpy(&draft_entropy_, draft_stats_dev_ + 1, sizeof(float), hipMemcpyDeviceToHost));
        }
        r.draft_confidence = draft_confidence_;
        r.draft_entropy    = draft_entropy_;
    }
    // Estimate high-ID frequency from already licensed tokens only. The next
    // graph can change shortlist width because the previous graph exported
    // its actual q alongside its drafts for exact residual verification.
    if (bands_ && sampled_dflash_) {
        for (int i = 0; i < r.count; ++i)
            tail_mass_ = 0.94f * tail_mass_ + (r.licensed[i] >= 131072 ? 0.06f : 0.0f);
    }
    if (draft && adapt_ && mtp_ && sampled_dflash_) update_adapt_policy(r);
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    if (adapt_log_ && draft && mtp_ && sampled_dflash_) {
        std::fprintf(stderr,
                     "[w20.adapt] T=%d k=%d next_k=%d conf=%.4f entropy=%.4f accepted=%d count=%d\n",
                     adapt_last_T_, adapt_last_verified_, adapt_k_, r.draft_confidence,
                     r.draft_entropy, r.accepted, r.count);
    }
    return r;
}

StepResult StepRunner::first_token(std::int32_t length) {
    const std::int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    hipStream_t s  = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    fwd.final_mixer_auto(x_last, 1, ws.mix_bf16, s);
    fwd.lm_head(ws.mix_bf16, 1, ws.logits, s);
    if (sampled_dflash_) audit_copy(ws.logits, 0, dims::kVocab, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    step_sample(ws.logits, dims::kVocab, config_dev_, in_dev_->positions, k::kSamplePurposePrefill,
                &out_dev_->licensed[0], s);
    step_finish_single(in_dev_, out_dev_, s);
    const bool draft_mtp = mtp_ && (raw_greedy_ || sampled_dflash_) &&
                           rt_.options().max_context - rt_.position() >= mtp_k_;
    const bool draft_dflash = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_mtp) {
        QWR_HIP_CHECK(hipMemcpyAsync(x_ar_, x_last, sizeof(float) * dims::kStreamHidden,
                                     hipMemcpyDeviceToDevice, s));
        enqueue_mtp(1, x_ar_, s, /*transition_done=*/false);
    } else if (draft_dflash) {
        rt_.sync_dflash_supplement(s);
        const k::SamplingConfig* df_cfg =
            (draft_temp_ != 1.0f || draft_topk_ != 20) ? draft_config_dev_ : config_dev_;
        const bool inplace_props = va_resident_enabled();
        k::DraftDistribution* prop_dists = inplace_props ? dists_->bridge : dists_->next;
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               df_cfg, out_dev_->mtp_drafts, prop_dists, s, sampled_dflash_);
        if (sampled_dflash_) {
            step_draft_confidence(prop_dists, dflash_slots_, draft_stats_dev_,
                                  draft_stats_dev_ + 1, s);
            if (!inplace_props) {
                QWR_HIP_CHECK(hipMemcpyAsync(dists_->bridge, prop_dists,
                                             sizeof(dists_->bridge), hipMemcpyDeviceToDevice, s));
            }
        }
    }
    const bool publish_stats = draft && sampled_dflash_ && draft_stats_mapped_ != nullptr;
    if (publish_stats && va_resident_enabled()) {
        step_copy(out_mapped_, out_dev_, sizeof(StepOutDev) + 16, s);
    } else {
        step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
        if (publish_stats) step_copy(draft_stats_mapped_, draft_stats_dev_, 16, s);
    }
    QWR_HIP_CHECK(hipStreamSynchronize(s));
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    audit_dump(1, draft_mtp);
    if (adapt_ || adapt_log_) {
        adapt_last_T_        = 1;
        adapt_last_verified_ = 0;
        adapt_last_cap_      = 0;
    }
    return finish(secs, draft);
}

StepResult StepRunner::step(std::int32_t anchor, std::span<const std::int32_t> drafts,
                            bool mtp_drafts) {
    const std::int32_t k_in = std::int32_t(drafts.size());
    const std::int32_t p0   = rt_.position();
    // QWR_W20_ADAPT=1 (default OFF): width switching applies only to sampled MTP exact speculation
    // (the only path with both draft_q confidence/entropy and the exact sampled verifier). Greedy,
    // DFlash and plain paths keep their existing width policy unchanged.
    const bool adapt_round = adapt_ && mtp_ && sampled_dflash_ && mtp_drafts && k_in > 0;
    // QWR_MTP_TREE4: whenever the engine re-offers the tree it produced, verify the full 4-wide tree
    // regardless of how many drafts the controller chose to send (the producer only emits the tree
    // shape in this mode, and a narrower window would verify a chain over tree-shaped columns).
    bool tree4_round = tree4_ && sampled_dflash_ && mtp_drafts && last_mtp_count_ == 3 &&
                       k_in >= 2 && rt_.options().max_context - p0 - 4 >= mtp_k_;
    bool tree6_round = tree6_ && sampled_dflash_ && mtp_drafts && last_mtp_count_ == 5 &&
                       k_in >= 3 && rt_.options().max_context - p0 - 6 >= mtp_k_;
    // QWR_W20_CHAIN4: re-offered chain verifies all three linear drafts at T=4. Unlike TREE4/6 the
    // columns stay a plain linear chain (positions p0..p0+3, linear PLE/GDN/QSA/fold, no fork).
    bool chain4_round = chain4_ && sampled_dflash_ && mtp_drafts && last_mtp_count_ == 3 &&
                        k_in >= 2 && rt_.options().max_context - p0 - 4 >= mtp_k_;
    bool chain6_round = chain6_ && sampled_dflash_ && mtp_drafts && last_mtp_count_ == 5 &&
                        k_in >= 3 && rt_.options().max_context - p0 - 6 >= mtp_k_;
    bool tree_round  = false;
    std::int32_t k   = 0;
    if (adapt_round) {
        // Execute the policy chosen in finish(): adapt_k_ is 1, the T=4 rung (3), or the context
        // capped wide rung (5 for TREE6, 3 for TREE4/CHAIN4). Never widen past the offered drafts.
        std::int32_t want = std::clamp(adapt_k_, 1, std::min(k_in, mtp_k_));
        // TREE6 slots [d0_a,d1_a,d2_a,d0_b,d0_c] and TREE4 slots [d0_a,d1_a,d0_b]: slots 0..2
        // (TREE6) / 0..1 (TREE4) are the causal chain with matching bridge q snapshots, while the
        // root-sibling slots are not chain-conditioned. Snap a non-full width to the chain prefix;
        // the full tree width uses the tree verifier only when the exact tree shape and context
        // budget are available (otherwise fall back to the exact chain prefix).
        if (tree6_ && want > 3 && want < 5) want = 3;
        if (tree6_ && want == 5) {
            const bool full_ok = k_in >= 5 && last_mtp_count_ == 5 &&
                                 rt_.options().max_context - p0 - 6 >= mtp_k_;
            if (!full_ok) want = std::min<std::int32_t>(3, k_in);
        } else if (tree4_ && want == 3) {
            const bool full_ok = k_in >= 3 && last_mtp_count_ == 3 &&
                                 rt_.options().max_context - p0 - 4 >= mtp_k_;
            if (!full_ok) want = std::min<std::int32_t>(2, k_in);
        }
        while (want > 1 && want + 1 > rt_.options().max_context - p0) {
            want = want >= 5 ? 3 : 1;
        }
        k = want;
        tree4_round = tree4_ && k == 3 && k_in >= 3 && last_mtp_count_ == 3 &&
                      rt_.options().max_context - p0 - 4 >= mtp_k_;
        tree6_round = tree6_ && k == 5 && k_in >= 5 && last_mtp_count_ == 5 &&
                      rt_.options().max_context - p0 - 6 >= mtp_k_;
        // Chain modes verify linearly at the selected width; no tree layout is involved.
        chain4_round = false;
        chain6_round = false;
        tree_round  = tree4_round || tree6_round;
    } else {
        tree_round = tree4_round || tree6_round || chain4_round || chain6_round;
        k = (tree6_round || chain6_round) ? 5 : ((tree4_round || chain4_round) ? 3 : k_in);
    }
    // Tree producers put root siblings in their upper slots (TREE4 slot 2; TREE6 slots 3..4).
    // The generic linear exact verifier (used when the full-tree guard is false, e.g. at the
    // context edge) only has the causal chain's q snapshots: non-wildcard sibling slots carry a
    // copy of q0 while their actual draw distribution is q0 conditioned on excluding `d0_a`
    // (and `d0_b`), which only the tree verifier models. Clamp to the causal chain prefix so a
    // sibling token can never be accepted against the wrong q.
    if (!tree_round && sampled_dflash_ && mtp_drafts) {
        if (tree4_ && !wildcard_ && last_mtp_count_ == 3 && k > 2) k = 2;
        if (tree6_ && last_mtp_count_ == 5 && k > 3) k = 3;
    }
    const std::int32_t T   = k + 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    const bool spec_ok = raw_greedy_ || sampled_dflash_;
    const bool draft =
        (mtp_ && spec_ok && rt_.options().max_context - p0 - T >= mtp_k_) ||
        (dflash_ && rt_.options().max_context - p0 - T >= 1 && spec_ok);
    if (adapt_ || adapt_log_) {
        adapt_last_T_        = T;
        adapt_last_verified_ = draft ? k : 0;
        adapt_last_cap_      = draft && adapt_round
                                   ? (tree6_round ? 3 : (tree4_round ? 2 : k))
                                   : 0;
    }
    // Non-MTP modes keep their existing policy (DFlash drafts only with a verify block). MTP
    // captures both the greedy and the sampled chain now that every producer signal is device-only;
    // a non-draft MTP step (near the context edge) still forces eager so it cannot append MTP KV
    // rows past max_context. Bank 0 of the non-MTP graphs is captured with the fast sampler when
    // the flag is on, so a temperature == 0 + penalties request must bypass it.
    const bool graph =
        use_graphs_ &&
        (mtp_ ? draft
              : ((!dflash_ || draft) && !(sampler_fast_ && !raw_greedy_ && !sampled_)));
    hipStream_t s    = rt_.stream();
    const std::uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->tokens[0] = anchor;
    for (std::int32_t j = 0; j < k; ++j) {
        const std::int32_t d = tree_round ? last_mtp_[std::size_t(j)] : drafts[std::size_t(j)];
        in_host_->tokens[j + 1] = d;
        in_host_->drafts[j]     = d;
    }
    // Tree layout: slot 3 (d0_b) shares slot 1's absolute position p0+1 (it is verified against the
    // history of p0+1, staged in the KV cache's extra row).
    std::int32_t host_max_pos = 0;
    for (std::int32_t j = 0; j < T; ++j) {
        in_host_->positions[j] =
            (tree6_round && j >= 4) ? p0 + 1 : ((tree4_round && j == 3) ? p0 + 1 : p0 + j);
        host_max_pos = std::max(host_max_pos, in_host_->positions[j]);
    }
    in_host_->k              = k;
    in_host_->length         = p0;
    in_host_->seq            = seq;
    in_host_->draft_kind     = mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                           std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());
    in_host_->ple_history[0] = rt_.ngram_history().prev1;
    in_host_->ple_history[1] = rt_.ngram_history().prev2;

    wide_head_ = bands_ && tree4_round && tail_mass_ >= 0.045f;
    const int bank = wide_head_ ? 3 : static_cast<int>(step_graph_mode(raw_greedy_, sampled_dflash_));
    auto& graph_slot =
        graphs_[active_loop_mode_][std::size_t(bank)][std::size_t(T)];
    auto& graph_dense =
        graph_dense_[active_loop_mode_][std::size_t(bank)][std::size_t(T)];
    const std::uint8_t dense_step = qsa_step_dense(host_max_pos, T) ? 1 : 0;
    if (graph && (!graph_slot || graph_dense != dense_step)) {
        graph_slot.reset();
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft); });
        graph_slot = std::make_unique<DecodeGraphExecutable>();
        graph_slot->instantiate(def);
        graph_slot->upload(s);
        graph_dense = dense_step;
        QWR_HIP_CHECK(hipStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (rt_.has_ple()) {
        if (tree6_round && T == 6) {
            rt_.ple_store().gather_tokens(in_host_->tokens, 4, rt_.ngram_history(),
                                          rt_.ple_staging_host());
            const io::NgramHistory b_hist{in_host_->tokens[0], rt_.ngram_history().prev1};
            const std::size_t row_stride =
                std::size_t(io::kNgramHeads) * static_cast<std::size_t>(rt_.ple_store().row_bytes());
            rt_.ple_store().gather_tokens(&in_host_->tokens[4], 1, b_hist,
                                          rt_.ple_staging_host() + 4 * row_stride);
            rt_.ple_store().gather_tokens(&in_host_->tokens[5], 1, b_hist,
                                          rt_.ple_staging_host() + 5 * row_stride);
        } else if (tree4_round && T == 4) {
            // Slots 0..2 follow the linear branch [anchor, d0_a, d1_a]; slot 3 (d0_b) branches off
            // anchor at p0+1, so its n-gram history is {prev1=anchor, prev2=history.prev1}.
            rt_.ple_store().gather_tokens(in_host_->tokens, 3, rt_.ngram_history(),
                                          rt_.ple_staging_host());
            const io::NgramHistory b_hist{in_host_->tokens[0], rt_.ngram_history().prev1};
            const std::size_t row_stride =
                std::size_t(io::kNgramHeads) * static_cast<std::size_t>(rt_.ple_store().row_bytes());
            rt_.ple_store().gather_tokens(&in_host_->tokens[3], 1, b_hist,
                                          rt_.ple_staging_host() + 3 * row_stride);
        } else {
            rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(),
                                          rt_.ple_staging_host());
        }
        static const bool ple_mapped_step = [] {
            const char* v = std::getenv("QWR_SUP8_PLE_MAPPED");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (!ple_mapped_step) rt_.sync_ple_rows(T, s);
    }
    const auto t_ple = std::chrono::steady_clock::now();
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const std::int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if (graph) graph_slot->launch(s);
    else enqueue_step(T, s, draft);
    const auto t_launch = std::chrono::steady_clock::now();
    if (spin_sync_ && done_seq_host_ != nullptr) {
        // Flush the WDDM command queue immediately, then spin-poll mapped host completion flag.
        (void)hipStreamQuery(s);
        std::uint64_t spins = 0;
        while (true) {
            const std::uint32_t cur = *done_seq_host_;
            if (cur == seq) {
                std::atomic_thread_fence(std::memory_order_acquire);
                break;
            }
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#endif
            if ((++spins & 0xFFFFu) == 0u) {
                if (hipStreamQuery(s) == hipSuccess) break;
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_launch)
                        .count() > 5.0) {
                    QWR_HIP_CHECK(hipStreamSynchronize(s));
                    break;
                }
            }
        }
    } else {
        QWR_HIP_CHECK(hipStreamSynchronize(s));
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t_end - t0).count();
    static const bool host_prof = [] {
        const char* v = std::getenv("QWR_C14_HOST_PROF");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (host_prof) {
        static double sum_ple = 0, sum_launch = 0, sum_wait = 0;
        static int cnt = 0;
        sum_ple    += std::chrono::duration<double, std::micro>(t_ple - t0).count();
        sum_launch += std::chrono::duration<double, std::micro>(t_launch - t_ple).count();
        sum_wait   += std::chrono::duration<double, std::micro>(t_end - t_launch).count();
        if (++cnt % 128 == 0) {
            std::fprintf(stderr, "[c14.host n=%d] ple=%.1f us launch=%.1f us wait=%.1f us\n",
                         cnt, sum_ple / 128.0, sum_launch / 128.0, sum_wait / 128.0);
            sum_ple = sum_launch = sum_wait = 0;
        }
    }
    StepResult r      = finish(secs, draft);
    audit_dump(T, draft);
    if (ticks_.p && T >= 2 && mtp_ && sampled_dflash_ && draft) {
        auto* a = static_cast<const std::uint64_t*>(trace_.data());
        std::fprintf(stderr, "[astra] %d %d %.6f", T, ticks_per_ms_, secs * 1e3);
        auto stamp = [&](int i) { return a[mtp_k_ == 1 && (i == 8 || i == 9) ? 7 : i]; };
        for (int i = 1; i <= 10; ++i)
            std::fprintf(stderr, " %llu", static_cast<unsigned long long>(stamp(i) - stamp(i - 1)));
        for (int i = 11; i <= 15; ++i)
            std::fprintf(stderr, " %llu", static_cast<unsigned long long>(a[i] - a[i == 11 ? 5 : i - 1]));
        for (int l = 0; l < dims::kLayers; ++l) {
            auto* p = a + 16 + l * 6;
            for (int i = 1; i <= 5; ++i)
                std::fprintf(stderr, " %llu", static_cast<unsigned long long>(p[i] - p[i - 1]));
        }
        std::fputc('\n', stderr);
    }
    std::int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (std::int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const std::int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwr::model

