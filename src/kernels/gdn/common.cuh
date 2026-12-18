#pragma once

// GDN geometry and the shared register-tile primitives of the recurrence. Included by
// recurrent.cuh, causal_conv1d.cuh, gating.cuh, norm.cu, recurrent.cu and prefill.cu.

#include "kernels/gdn/hip_common.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/gdn/gdn.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwr::kernels::gdn {

using hip::bf16_bits_from_f32;
using hip::bf16_to_f32;
using hip::bf16_t;
using hip::block_sum;
using hip::f16_to_f32;
using hip::kWaveMask;
using hip::kWaveSize;
using hip::ld_f4;
using hip::load_vec;
using hip::pack_bf16x2;
using hip::round_bf16;
using hip::sigmoid;
using hip::silu;
using hip::softplus;
using hip::st_f4;
using hip::store_vec;
using hip::to_bf16;
using hip::unpack_bf16x2;
using hip::warp_sum;
using hip::warp_sum_n;

// QWR_W18_MIXER=1 (default OFF): host-side switch for the w18 mixed attention/GDN schedule.
// Read per launch so the same process can A/B it; every gated kernel keeps the exact FP order.
inline bool mixer_enabled() {
    const char* value = std::getenv("QWR_W18_MIXER");
    return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

// QWR_D18_GDN=1 (default OFF in this candidate; set in tools/moonshot_env.sh): GDN-only recurrent
// and committed-fold scheduling. Exact per-column arithmetic and record layout are unchanged; the
// switch selects the tree-parallel T=4 verify schedule, the one-warp-per-row small-T norm launch,
// and contiguous persistent tree-fold scheduling. QWR_D18_GDN=0 keeps the historical path.
inline bool d18_gdn_enabled() {
    const char* value = std::getenv("QWR_D18_GDN");
    return value != nullptr && value[0] != '\0' && std::atoi(value) != 0;
}

// QWR_D18_GDN_FOLD isolates the contiguous capped tree-fold schedule from the rest of the
// QWR_D18_GDN experiment. When QWR_D18_GDN is unset (or empty), FOLD=1 enables only the fold
// schedule and leaves verify/norm on the old path. Explicit FOLD=0 forces the original full-grid
// fold even when QWR_D18_GDN=1. If QWR_D18_GDN is explicitly 0, the historical path stays off.
inline bool d18_gdn_fold_enabled() {
    const char* fold_value = std::getenv("QWR_D18_GDN_FOLD");
    const char* mode_value = std::getenv("QWR_D18_GDN");
    const bool mode_set    = mode_value != nullptr && mode_value[0] != '\0';
    const bool mode_on     = mode_set && std::atoi(mode_value) != 0;
    if (fold_value != nullptr && fold_value[0] != '\0') {
        if (std::atoi(fold_value) == 0) return false;
        if (mode_set) return mode_on;
        return true;
    }
    return mode_on;
}

inline constexpr std::int32_t kStateDim      = gdn_dims::kHeadDim;   // 128 key columns
inline constexpr std::int32_t kChunkSize     = gdn_dims::kChunk;     // 64
inline constexpr std::int32_t kQkHeadCount   = gdn_dims::kQkHeads;   // 16
inline constexpr std::int32_t kValueHeadCount = gdn_dims::kValueHeads;  // 32

// One CTA (4 waves x 32 lanes) owns one value head and a 16-row slice of its [128 v][128 k] state:
// wave `w` holds value rows 16*tile + 4w .. +4, lane `l` holds key columns 4l..4l+4.
inline constexpr int kDvPerWarp  = 4;
inline constexpr int kNumWarps   = 4;
inline constexpr int kBlockDv    = kNumWarps * kDvPerWarp;   // 16 value rows per CTA
inline constexpr int kQkPerLane  = kStateDim / kWaveSize;    // 4 key columns per lane
inline constexpr int kStateTiles = kStateDim / kBlockDv;     // 8 CTAs per value head
inline constexpr int kGroup      = kValueHeadCount / kQkHeadCount;  // 2 value heads per q/k head
inline constexpr int kMaxWidth   = gdn_dims::kMaxRecordWidth;
inline constexpr int kThreads    = kWaveSize * kNumWarps;    // 128

inline constexpr float kQkL2NormEps = 1.0e-6f;
inline constexpr float kOutputScale = 0.08838834764831845f;  // 1/sqrt(128)

static_assert(kStateDim % kWaveSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateTiles == 8);
static_assert(kGroup == 2);
static_assert(kThreads <= 1024);

using gdn_dims::kConvChannels;
using gdn_dims::kLayers;

// Four raw q/k values of one lane, as loaded (bf16 bits) and as f32.
struct RawQkLane {
    std::uint32_t bits[4];
    float value[kQkPerLane];
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const hip_bfloat16* base,
                                                     std::uint32_t dqk_base) {
    RawQkLane out;
    const std::uint32_t w0 = load_vec<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(
                                                          base + dqk_base));
    const std::uint32_t w1 = load_vec<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(
                                                          base + dqk_base + 2));
    out.bits[0] = w0;
    out.bits[1] = w1;
    const float2 a = unpack_bf16x2(w0);
    const float2 b = unpack_bf16x2(w1);
    out.value[0]   = a.x;
    out.value[1]   = a.y;
    out.value[2]   = b.x;
    out.value[3]   = b.y;
    return out;
}

// Lane partial of a 128-wide head's sum of squares.
__device__ __forceinline__ float lane_sumsq(const float (&value)[kQkPerLane]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) sum = fmaf(value[i], value[i], sum);
    return sum;
}

// Normalization scale of one head, formed on lane 0 and broadcast. x / sqrt(sum + eps) matches
// ggml's scale(rms_norm(x, eps / 128), 1 / sqrt(128)) exactly in FP32.
__device__ __forceinline__ float head_l2_scale(float lane_partial, int lane) {
    const float sum = warp_sum(lane_partial);
    const float inv = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
    return __shfl_sync(kWaveMask, inv, 0);
}

__device__ __forceinline__ void row_partials(const float (&state)[kDvPerWarp][kQkPerLane],
                                             const float (&vec)[kQkPerLane],
                                             float (&partial)[kDvPerWarp]) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) partial[r] = fmaf(state[r][c], vec[c], partial[r]);
    }
}

// Sums the lane partials of a wave's four state rows with six shuffles (offsets 16, 8, 4, 2, 1)
// instead of twenty. Returns the sum of row (lane >> 3) & 3, which lanes 8r..8r+7 hold for row r.
__device__ __forceinline__ float gdn_row_sums(const float (&partial)[kDvPerWarp], int lane) {
    static_assert(kDvPerWarp == 4 && kWaveSize == 32);
    const bool upper16 = (lane & 16) != 0;
    const float pair0  = (upper16 ? partial[2] : partial[0]) +
                         __shfl_xor_sync(kWaveMask, upper16 ? partial[0] : partial[2], 16);
    const float pair1  = (upper16 ? partial[3] : partial[1]) +
                         __shfl_xor_sync(kWaveMask, upper16 ? partial[1] : partial[3], 16);
    const bool upper8 = (lane & 8) != 0;
    float sum =
        (upper8 ? pair1 : pair0) + __shfl_xor_sync(kWaveMask, upper8 ? pair0 : pair1, 8);
    sum += __shfl_xor_sync(kWaveMask, sum, 4);
    sum += __shfl_xor_sync(kWaveMask, sum, 2);
    sum += __shfl_xor_sync(kWaveMask, sum, 1);
    return sum;
}

__device__ __forceinline__ float gdn_delta(float beta, float value, float alpha,
                                           float projection) {
    return beta * fmaf(-alpha, projection, value);
}

__device__ __forceinline__ float gdn_update(float alpha, float state, float delta, float key) {
    return fmaf(delta, key, alpha * state);
}

__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const float* head_base, std::uint32_t dv_base,
                                                std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float4 v = load_vec<float4>(head_base +
                                          static_cast<std::int64_t>(dv_base + r) * kStateDim +
                                          dqk_base);
        state[r][0]    = v.x;
        state[r][1]    = v.y;
        state[r][2]    = v.z;
        state[r][3]    = v.w;
    }
}

__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 float* head_base, std::uint32_t dv_base,
                                                 std::uint32_t dqk_base) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_vec(head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base,
                  make_float4(state[r][0], state[r][1], state[r][2], state[r][3]));
    }
}

__device__ __forceinline__ std::int64_t state_layer_offset(std::int32_t slot,
                                                           std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * kLayers + layer) *
           static_cast<std::int64_t>(gdn_dims::kRecurrentLayerElems);
}

__device__ __forceinline__ std::int64_t conv_layer_offset(std::int32_t slot, std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * kLayers + layer) *
           static_cast<std::int64_t>(gdn_dims::kConvLayerElems);
}

// Record column of (layer, token) in every record plane.
__device__ __forceinline__ std::int64_t record_column(std::int32_t layer, std::int32_t token) {
    return static_cast<std::int64_t>(layer) * kMaxWidth + token;
}

}  // namespace qwr::kernels::gdn
