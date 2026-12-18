// GDN delta-rule launchers: T=1 decode, T<=16 verify record, one-shot fold over all 30 layers and
// the slot swap. No kernel here allocates or synchronizes, so every launch is HIP-graph safe.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using gdn::StagedMode;
using gdn::StagedParams;

constexpr dim3 kBlock(gdn::kWaveSize, gdn::kNumWarps, 1);

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(aligned(pool.recurrent, 16) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "control must be a 16-byte aligned device pointer");
}

void require_records(const GdnRecords& records, const char* op) {
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            op, "invalid record storage");
}

StagedParams source_params(const hip_bfloat16* conv_out, const float* g, const float* beta,
                           const GdnStatePool& pool, std::int32_t layer,
                           const GdnStepControl* control, hip_bfloat16* core, std::int32_t width,
                           const char* op) {
    require_pool(pool, layer, control, op);
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 16), op,
            "invalid tensor pointer");
    StagedParams p{};
    p.q         = conv_out;
    p.k         = conv_out + gdn_dims::kKeyDim;
    p.v         = conv_out + 2 * gdn_dims::kKeyDim;
    p.qkv_ld    = gdn_dims::kConvChannels;
    p.g         = g;
    p.beta      = beta;
    p.recurrent = pool.recurrent;
    p.control   = control;
    p.out       = core;
    p.layer     = layer;
    p.width     = width;
    return p;
}

static __global__ void gdn_swap_slots_kernel(GdnStepControl* control) {
    const std::int32_t source  = control->source_slot;
    control->source_slot      = control->destination_slot;
    control->destination_slot = source;
}

// ORDER II FUTURA tree fold: one tile of the fold with the committed tree path. The arithmetic is
// copied expression for expression from gdn::staged_fold_fast (same key record load, same FP32
// delta-rule chain, same conv history tail), so branch mode 0 reproduces gdn_fold exactly; only the
// column sequence changes: 0..commit-1 for the chain, {0, 3} for the branch-b commit.
__device__ __forceinline__ void fold_tree_tile(const StagedParams& p, std::int32_t source_slot,
                                               std::int32_t destination_slot, std::int32_t commit,
                                               std::int32_t branch, int tile, bool contig) {
    using namespace gdn;
    const int lane  = static_cast<int>(threadIdx.x);
    const int warp  = static_cast<int>(threadIdx.y);
    const int thread = warp * kWaveSize + lane;
    std::uint32_t value_head;
    std::int32_t layer;
    std::int32_t state_tile;
    if (contig) {
        // QWR_W18_MIXER=1: flat tile-major order, consecutive CTAs stream consecutive 8 KiB state
        // tiles inside one value head (still independent tiles, identical arithmetic).
        constexpr int kTilesPerLayer = kValueHeadCount * kStateTiles;
        const int local = tile % kTilesPerLayer;
        layer           = tile / kTilesPerLayer;
        value_head      = static_cast<std::uint32_t>(local / kStateTiles);
        state_tile      = local - static_cast<int>(value_head) * kStateTiles;
    } else {
        value_head = static_cast<std::uint32_t>(tile % kValueHeadCount);
        const std::int32_t z = tile / kValueHeadCount;
        layer                = z / kStateTiles;
        state_tile           = z % kStateTiles;
    }
    const std::uint32_t qk_head = value_head % static_cast<std::uint32_t>(kQkHeadCount);
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    const std::int32_t columns  = branch == 0 ? commit : (commit > 0 ? 2 : 0);
    const GdnStepControl active{source_slot, destination_slot, commit, 0};

    const float* const state_read =
        p.recurrent + state_layer_offset(source_slot, layer) + head_offset;
    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, state_read, dv_base, dqk_base);

    const hip_bfloat16* const key_base = p.key_record +
                                         record_column(layer, 0) * gdn_dims::kKeyDim +
                                         static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const value_base = p.value_record +
                                           record_column(layer, 0) * gdn_dims::kValueDim +
                                           static_cast<std::int64_t>(value_head) * kStateDim;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

    const std::int32_t branch_base = (p.width == 6) ? 4 : 3;
    const std::int32_t bslot       = branch_base + (branch - 1);
#pragma unroll 1
    for (std::int32_t step = 0; step < columns; ++step) {
        const std::int32_t token = branch == 0 ? step : (step == 0 ? 0 : bslot);
        const RawQkLane key_lane = load_raw_qk_lane(
            key_base + static_cast<std::int64_t>(token) * gdn_dims::kKeyDim, dqk_base);
        const float key_factor = head_l2_scale(lane_sumsq(key_lane.value), lane);
        const uint2 gate = p.gate_record[record_column(layer, token) * kValueHeadCount + value_head];
        const float alpha = expf(__uint_as_float(gate.x));
        const float beta  = __uint_as_float(gate.y);
        const float v_r   = bf16_to_f32(value_base[static_cast<std::int64_t>(token) *
                                                        gdn_dims::kValueDim +
                                                    dv_base + owned_row]);

        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) key[c] = key_lane.value[c] * key_factor;
        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kWaveMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }
    }

    store_state_tile(state,
                     p.recurrent + state_layer_offset(destination_slot, layer) + head_offset,
                     dv_base, dqk_base);
    const std::int32_t tile_block =
        static_cast<std::int32_t>(value_head) * kStateTiles + state_tile;
    if (branch == 0 || columns == 0) {
        fold_conv_history(p, layer, tile_block, thread, active, branch == 0 ? commit : 0);
        return;
    }
    // Branch b: history = tail3(history || conv[0] || conv[3]).
    if (tile_block >= kConvChannels / 128) return;
    const std::int32_t channel = tile_block * 128 + thread;
    const hip_bfloat16* const source =
        p.conv_state + conv_layer_offset(source_slot, layer) + channel;
    hip_bfloat16* const destination =
        p.conv_state + conv_layer_offset(destination_slot, layer) + channel;
    const hip_bfloat16* const record =
        p.conv_record + record_column(layer, 0) * kConvChannels + channel;
    destination[0]                 = source[2 * kConvChannels];
    destination[kConvChannels]     = record[0];
    destination[2 * kConvChannels] = record[static_cast<std::int64_t>(bslot) * kConvChannels];
}

static __global__ void __launch_bounds__(gdn::kThreads, 4)
    gdn_fold_tree4_kernel(StagedParams p, std::int32_t source_slot, std::int32_t destination_slot,
                          std::int32_t commit_width, const std::int32_t* __restrict__ commit_dev,
                          const std::int32_t* __restrict__ branch_dev, std::int32_t layer_begin,
                          std::int32_t layer_end, bool contig) {
    using namespace gdn;
    const std::int32_t branch = *branch_dev;
    std::int32_t commit       = *commit_dev;
    if (commit < 0) commit = 0;
    if (commit > commit_width) commit = commit_width;
    const std::int32_t columns = branch == 0 ? commit : (commit > 0 ? 2 : 0);
    if (columns <= 0 && source_slot == destination_slot) return;
    constexpr int kTilesPerLayer = kValueHeadCount * kStateTiles;
    const int tile_begin         = layer_begin * kTilesPerLayer;
    const int tile_end           = layer_end * kTilesPerLayer;
    const int ctas               = static_cast<int>(gridDim.x * gridDim.z);
    for (int tile = tile_begin + static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
         tile < tile_end; tile += ctas) {
        fold_tree_tile(p, source_slot, destination_slot, commit, branch, tile, contig);
    }
}

}  // namespace

void gdn_recurrent_decode(const hip_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, hip_bfloat16* core, hipStream_t stream) {
    const StagedParams p =
        source_params(conv_out, g, beta, pool, layer, control, core, 1, "gdn_recurrent_decode");
    const dim3 grid(gdn::kValueHeadCount, 1, gdn::kStateTiles);
    gdn::gdn_staged_kernel<StagedMode::Decode>
        <<<grid, kBlock, 0, stream>>>(p);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_recurrent_record(const hip_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, hip_bfloat16* core, hipStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record";
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require_records(records, kOp);
    StagedParams p = source_params(conv_out, g, beta, pool, layer, control, core, tokens, kOp);
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    const dim3 grid(gdn::kValueHeadCount, 1, gdn::kStateTiles);
    gdn::gdn_staged_kernel<StagedMode::Record>
        <<<grid, kBlock, 0, stream>>>(p);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, hipStream_t stream, std::int32_t ctas,
              std::int32_t layer_begin, std::int32_t layer_end) {
    constexpr const char* kOp = "gdn_fold";
    require_pool(pool, 0, control, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require_records(records, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(layer_begin >= 0 && layer_begin <= layer_end && layer_end <= gdn_dims::kLayers, kOp,
            "invalid layer range");
    if (layer_begin == layer_end) return;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.control      = control;
    p.layer        = layer_begin;
    p.layer_end    = layer_end;
    p.width        = width;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid =
        ctas > 0 ? dim3(static_cast<unsigned>(ctas))
                 : dim3(gdn::kValueHeadCount, 1, n_layers * gdn::kStateTiles);
    gdn::gdn_staged_kernel<StagedMode::Fold><<<grid, kBlock, 0, stream>>>(p);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_swap_slots(GdnStepControl* control, hipStream_t stream) {
    require(aligned(control, 16), "gdn_swap_slots", "invalid control pointer");
    gdn_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_fold_tree4(const GdnStatePool& pool, std::int32_t source_slot,
                    std::int32_t destination_slot, const GdnRecords& records,
                    const std::int32_t* commit_count_dev, const std::int32_t* branch_mode_dev,
                    std::int32_t width, hipStream_t stream, std::int32_t ctas) {
    constexpr const char* kOp = "gdn_fold_tree4";
    require(aligned(pool.recurrent, 16) && aligned(pool.conv, 16) && pool.slots > 0, kOp,
            "invalid state pool");
    require(source_slot >= 0 && source_slot < pool.slots && destination_slot >= 0 &&
                destination_slot < pool.slots,
            kOp, "slot out of range");
    require_records(records, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(aligned(commit_count_dev, 4) && aligned(branch_mode_dev, 4), kOp,
            "the tree scalars must be 4-byte aligned device pointers");
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.width        = width;
    const dim3 grid =
        ctas > 0 ? dim3(static_cast<unsigned>(ctas))
                 : dim3(gdn::kValueHeadCount, 1, gdn_dims::kLayers * gdn::kStateTiles);
    gdn_fold_tree4_kernel<<<grid, kBlock, 0, stream>>>(
        p, source_slot, destination_slot, width, commit_count_dev, branch_mode_dev, 0,
        gdn_dims::kLayers, gdn::mixer_enabled() || gdn::d18_gdn_fold_enabled());
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_fold_tree4(float* state, const GdnRecords& records, const std::int32_t* commit_count_dev,
                    const std::int32_t* branch_mode_dev, hipStream_t stream, std::int32_t width,
                    std::int32_t ctas) {
    // The conv-history pool directly follows the recurrent image of the single-slot pool layout
    // (gdn_state_pool_bind: recurrent region first, then conv, both 256-byte aligned), so one
    // pointer is enough for the whole in-place fold of the engine's only slot.
    static_assert((static_cast<std::size_t>(gdn_dims::kLayers) * gdn_dims::kRecurrentLayerElems *
                   sizeof(float)) % 256 == 0,
                  "the conv pool must directly follow the recurrent image");
    require(aligned(state, 16), "gdn_fold_tree4", "invalid state pointer");
    hip_bfloat16* const conv = reinterpret_cast<hip_bfloat16*>(
        state + static_cast<std::size_t>(gdn_dims::kLayers) * gdn_dims::kRecurrentLayerElems);
    const GdnStatePool pool{state, conv, 1};
    gdn_fold_tree4(pool, 0, 0, records, commit_count_dev, branch_mode_dev, width, stream,
                   gdn::d18_gdn_fold_enabled() ? ctas : 0);
}

}  // namespace qwr::kernels
