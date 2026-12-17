#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwr::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct Layout {
    std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
    std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
    std::size_t qsa_tree = 0, qsa_tree_stride = 0, qsa_tree_bytes = 0;
    std::size_t gdn_pool_bytes = 0, gdn_rec_bytes = 0;
};

Layout layout(const StateOptions& o, KvFormat format) {
    Layout l;
    std::size_t off  = 0;
    l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
    l.gdn_rec_bytes  = kernels::gdn_records_bytes();
    l.gdn_pool       = off; off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records    = off; off = align_up(off + l.gdn_rec_bytes);
    l.gdn_control    = off; off = align_up(off + sizeof(kernels::GdnStepControl));
    l.ple            = off;
    off              = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
    // ORDER II FUTURA: one staged K/V row per QSA layer for the T = 4 native MTP tree's branch-b
    // slot (QsaKvCache::k_tree / v_tree), i.e. exactly one extra (token, both KV heads, both
    // planes) row of the negotiated format: 576 B per layer for Q4_0, 5.6 KiB for the 10 target
    // caches (6.2 KiB with the MTP layer).
    {
        const std::size_t caches = std::size_t(kQsaCaches) + (o.has_mtp ? 1u : 0u);
        // 2 staged rows per QSA layer (row 0 = d0_b for TREE4/TREE6, row 1 = d0_c for TREE6): ~12 KiB total.
        l.qsa_tree_stride        = align_up(2u * kernels::qsa_kv_bytes_per_token(format));
        l.qsa_tree_bytes         = caches * l.qsa_tree_stride;
        l.qsa_tree               = off;
        off                      = align_up(off + l.qsa_tree_bytes);
    }
    if (o.has_dflash) {
        const std::size_t layer_kv =
            std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(hip_bfloat16);
        l.dflash_ring       = off;
        l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv;
        off                 = align_up(off + l.dflash_ring_bytes);
    }
    l.total = off;
    return l;
}

}  // namespace

ModelState::ModelState(const StateOptions& options)
    : options_(options), capacity_(options.max_context) {
    // QSA paged KV cache: the plan is negotiated by QR5's KvCache against the free VRAM after the
    // model weights have been uploaded. The optional MTP layer needs one extra cache.
    const int32_t qsa_caches = kQsaCaches + (options.has_mtp ? 1 : 0);
    KvCacheOptions ko;
    ko.capacity_tokens      = std::uint32_t(options.max_context);
    ko.layers               = std::uint32_t(qsa_caches);
    ko.format               = options.kv_format;
    ko.hot_tokens           = options.kv_hot_tokens;
    ko.cold_kv              = options.cold_kv;
    ko.hadamard             = options.hadamard;
    ko.weights_bytes        = options.weights_bytes;
    ko.dflash_bytes         = options.dflash_bytes;
    ko.gdn_bytes            = kernels::gdn_state_pool_bytes(1) + kernels::gdn_records_bytes();
    ko.workspace_bytes      = options.workspace_bytes;
    kv_.configure(ko);
    capacity_ = kv_.capacity_tokens();

    const Layout l = layout(options, kv_.format());
    buffer_        = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
    gdn_pool_    = kernels::gdn_state_pool_bind(base_ + l.gdn_pool, l.gdn_pool_bytes, 1);
    // QWR_W12_OV2_VRAM_CUT audit: every large buffer here is live state, not scratch. The GDN
    // recurrent+conv pool and the verify-record planes are written by the decode/verify kernels and
    // read by gdn_fold; the PLE conv state is committed by ple_mix; the DFlash ring is already
    // conditional on has_dflash. None of them can be aliased or dropped, so this file is unchanged
    // by the VRAM cut (the workspace-side cut lives in model/workspace.cpp).
    gdn_records_ = kernels::gdn_records_bind(base_ + l.gdn_records, l.gdn_rec_bytes);
    gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base_ + l.gdn_control);

    qsa_.resize(std::size_t(qsa_caches));
    unsigned char* const tree_rows = base_ + l.qsa_tree;
    for (int i = 0; i < qsa_caches; ++i) {
        QsaLayerState& q = qsa_[std::size_t(i)];
        q.kv             = kv_.layer_view(i);
        q.ring           = static_cast<hip_bfloat16*>(kv_.indexer_ring(i));
        q.block_keys     = static_cast<hip_bfloat16*>(kv_.indexer_block_keys(i));
        // ORDER II FUTURA: the T = 4 tree's branch-b staging row (QsaKvCache::k_tree / v_tree),
        // 4 * row_bytes (K plane of both KV heads, then the V plane). Zero extra cost on every
        // non-tree run: the rows are written before they are read inside a tree verify step.
        unsigned char* const staged = tree_rows + std::size_t(i) * l.qsa_tree_stride;
        q.kv.k_tree                 = staged;
        q.kv.v_tree                 = staged + 4u * std::size_t(q.kv.row_bytes);
    }
    ple_state_ = reinterpret_cast<hip_bfloat16*>(base_ + l.ple);
    if (options_.has_dflash) {
        dflash_ring_base_  = base_ + l.dflash_ring;
        dflash_ring_bytes_ = l.dflash_ring_bytes;
        const std::size_t elems =
            std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
        auto* p = reinterpret_cast<hip_bfloat16*>(dflash_ring_base_);
        for (int i = 0; i < kernels::kDflashLayers; ++i) {
            dflash_k_[std::size_t(i)] = p;
            p += elems;
            dflash_v_[std::size_t(i)] = p;
            p += elems;
        }
    }
    bytes_ = l.total + kv_.vram_bytes();
}

void ModelState::reset(hipStream_t stream) {
    // QSA planes and indexer block keys are position-addressed and always written before they are
    // read, so only the non-position state is zeroed.
    const std::size_t state_bytes = layout(options_, kv_.format()).total;
    QWR_HIP_CHECK(hipMemsetAsync(base_, 0, state_bytes, stream));
    const kernels::GdnStepControl control{0, 0, 0, 0};
    QWR_HIP_CHECK(hipMemcpyAsync(gdn_control_, &control, sizeof(control), hipMemcpyHostToDevice,
                                 stream));
    QWR_HIP_CHECK(hipStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(std::int32_t gdn_layer) const {
    return kernels::gdn_recurrent_state(gdn_pool_, 0, gdn_layer);
}
hip_bfloat16* ModelState::gdn_conv(std::int32_t gdn_layer) const {
    return kernels::gdn_conv_state(gdn_pool_, 0, gdn_layer);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
    std::vector<Region> r;
    r.push_back({gdn_pool_.recurrent, kernels::gdn_state_slot_recurrent_bytes()});
    r.push_back({gdn_pool_.conv, kernels::gdn_state_slot_conv_bytes()});
    r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
    for (std::size_t i = 0; i < qsa_.size(); ++i) {
        r.push_back({qsa_[i].ring, std::size_t(kernels::kIdxRing) *
                                       kernels::kIdxDim *
                                       sizeof(hip_bfloat16)});
    }
    if (options_.has_dflash && dflash_ring_bytes_ > 0) {
        r.push_back({dflash_ring_base_, dflash_ring_bytes_});
    }
    return r;
}

}  // namespace qwr::model
