#pragma once

// GDN delta-rule recurrence: one staged kernel shared by the T=1 decode, the verify record and the
// fold, so their arithmetic is identical by construction. Every multiply-add in the recurrence is an
// explicit fmaf, so no path depends on compiler contraction.
//
// State layout per (slot, layer, value head): FP32 [128 v][128 k], state[v][k]; value head h reads
// q/k head h / 2. A CTA is 4 waves x 32 lanes: wave w owns value rows 16*tile + 4w .. +4, lane l
// owns key columns 4l .. 4l+4. Wave32, so wave_size == 32 (gfx1101) is a hard requirement.

#include "kernels/gdn/common.cuh"
#include "kernels/gdn/gdn.h"
#include "kernels/common/pdl.cuh"

#include <hip/hip_bfloat16.h>

#include <cstdint>

namespace qwr::kernels::gdn {

enum class StagedMode { Decode, Record, Fold };

struct StagedParams {
    // Decode/Record sources: q/k/v views with a shared row stride, g/beta [T][32].
    const hip_bfloat16* q;
    const hip_bfloat16* k;
    const hip_bfloat16* v;
    std::int64_t qkv_ld;
    const float* g;
    const float* beta;
    // Records (written by Record, read by Fold).
    hip_bfloat16* key_record;
    hip_bfloat16* value_record;
    uint2* gate_record;
    const hip_bfloat16* conv_record;
    // State pool.
    float* recurrent;
    hip_bfloat16* conv_state;
    const GdnStepControl* control;
    hip_bfloat16* out;
    std::int32_t layer;      // Decode/Record (or Fold layer_begin)
    std::int32_t width;
    std::int32_t layer_end;  // Fold exclusive upper bound
};

// Fold: conv history of the committed prefix, tail3(source history || record[0:commit]).
__device__ __forceinline__ void fold_conv_history(const StagedParams& p, std::int32_t layer,
                                                  std::int32_t tile_block, int tid,
                                                  const GdnStepControl& control,
                                                  std::int32_t commit) {
    if (tile_block >= kConvChannels / 128) return;
    const std::int32_t channel = tile_block * 128 + tid;
    const hip_bfloat16* source =
        p.conv_state + conv_layer_offset(control.source_slot, layer) + channel;
    hip_bfloat16* destination =
        p.conv_state + conv_layer_offset(control.destination_slot, layer) + channel;
    const hip_bfloat16* record = p.conv_record + record_column(layer, 0) * kConvChannels + channel;
    const auto tap              = [&](std::int32_t token) {
        return record[static_cast<std::int64_t>(token) * kConvChannels];
    };
    hip_bfloat16 h0;
    hip_bfloat16 h1;
    hip_bfloat16 h2;
    if (commit == 0) {
        h0 = source[0];
        h1 = source[kConvChannels];
        h2 = source[2 * kConvChannels];
    } else if (commit == 1) {
        h0 = source[kConvChannels];
        h1 = source[2 * kConvChannels];
        h2 = tap(0);
    } else if (commit == 2) {
        h0 = source[2 * kConvChannels];
        h1 = tap(0);
        h2 = tap(1);
    } else {
        h0 = tap(commit - 3);
        h1 = tap(commit - 2);
        h2 = tap(commit - 1);
    }
    destination[0]                 = h0;
    destination[kConvChannels]     = h1;
    destination[2 * kConvChannels] = h2;
}

// Zero-LDS, zero-barrier T=1 decode path: the state tile is already in registers, only q/k/v, g and
// beta are read from global.
__device__ __forceinline__ void staged_decode_fast(const StagedParams& p, int tile) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kValueHeadCount);
    const std::int32_t state_tile  = tile / kValueHeadCount;
    const std::uint32_t qk_head    = value_head % kQkHeadCount;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.control->source_slot);
    float* const state_ptr      = p.recurrent + state_layer_offset(src_slot, p.layer) + head_offset;
    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, state_ptr, dv_base, dqk_base);
    pdl_wait();

    const hip_bfloat16* const k_ptr =
        pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const q_ptr =
        pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const v_ptr =
        pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const RawQkLane key_lane   = load_raw_qk_lane(k_ptr, dqk_base);
    const float key_factor     = head_l2_scale(lane_sumsq(key_lane.value), lane);
    const RawQkLane query_lane = load_raw_qk_lane(q_ptr, dqk_base);
    const float query_factor   = head_l2_scale(lane_sumsq(query_lane.value), lane);
    const float alpha          = expf(pdl_coherent(p.g)[value_head]);
    const float beta           = pdl_coherent(p.beta)[value_head];

    float key[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) key[c] = key_lane.value[c] * key_factor;

    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
    float partial[kDvPerWarp];
    row_partials(state, key, partial);
    const float projection  = gdn_row_sums(partial, lane);
    const float v_r         = bf16_to_f32(v_ptr[dv_base + owned_row]);
    const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kWaveMask, owned_delta, r * 8);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
        }
    }

    float query[kQkPerLane];
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) query[c] = query_lane.value[c] * query_factor;
    row_partials(state, query, partial);
    const float attn_val = gdn_row_sums(partial, lane);
    if ((lane & 7) == 0) {
        p.out[static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
            to_bf16(attn_val * kOutputScale);
    }
    store_state_tile(state, state_ptr, dv_base, dqk_base);
}

// Verify record path: stages every token's q/k/v and gates through LDS, keeps the state tile in
// registers, writes the per-column records, and never touches the state pool.
__device__ __forceinline__ void staged_record_fast(const StagedParams& p, int tile) {
    constexpr int kPacksPerColumn = kStateDim / 8;

    __shared__ __align__(16) hip_bfloat16 key_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) hip_bfloat16 query_raw[kMaxWidth][kStateDim];
    __shared__ __align__(16) hip_bfloat16 value_raw[kMaxWidth][kBlockDv];
    __shared__ float key_scale[kMaxWidth];
    __shared__ float query_scale[kMaxWidth];
    __shared__ float decay[kMaxWidth];
    __shared__ uint2 gate_raw[kMaxWidth];

    constexpr std::size_t kLdsBytes = sizeof(key_raw) + sizeof(query_raw) + sizeof(value_raw) +
                                      sizeof(key_scale) + sizeof(query_scale) + sizeof(decay) +
                                      sizeof(gate_raw);
    static_assert(kLdsBytes < 64 * 1024, "record staging must fit the 64 KiB LDS budget");
    static_assert(kThreads <= 1024);

    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWaveSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kValueHeadCount);
    const std::int32_t state_tile  = tile / kValueHeadCount;
    const std::uint32_t qk_head    = value_head % kQkHeadCount;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    pdl_trigger();
    const std::int32_t src_slot = pdl_load_settled(&p.control->source_slot);
    const float* const state_read =
        p.recurrent + state_layer_offset(src_slot, p.layer) + head_offset;
    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, state_read, dv_base, dqk_base);
    pdl_wait();

    const hip_bfloat16* const key_base =
        pdl_coherent(p.k) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const query_base =
        pdl_coherent(p.q) + static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const value_base =
        pdl_coherent(p.v) + static_cast<std::int64_t>(value_head) * kStateDim;
    const float* const g_ptr    = pdl_coherent(p.g);
    const float* const beta_ptr = pdl_coherent(p.beta);
    const std::int32_t valid    = p.width;

    for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
        const int token = task / kPacksPerColumn;
        const int pack  = task - token * kPacksPerColumn;
        store_vec(&key_raw[token][pack * 8],
                  load_vec<uint4>(key_base + token * p.qkv_ld + pack * 8));
        store_vec(&query_raw[token][pack * 8],
                  load_vec<uint4>(query_base + token * p.qkv_ld + pack * 8));
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        store_vec(&value_raw[token][pack * 8],
                  load_vec<uint4>(value_base + token * p.qkv_ld + tile_dv + pack * 8));
    }
    for (int token = thread; token < valid; token += kThreads) {
        const std::int64_t offset = static_cast<std::int64_t>(token) * kValueHeadCount + value_head;
        const float gv            = g_ptr[offset];
        const float bv            = beta_ptr[offset];
        gate_raw[token]           = make_uint2(__float_as_uint(gv), __float_as_uint(bv));
    }
    __syncthreads();

    for (int token = warp; token < valid; token += kNumWarps) {
        const RawQkLane key = load_raw_qk_lane(key_raw[token], dqk_base);
        const float ks      = head_l2_scale(lane_sumsq(key.value), lane);
        const RawQkLane query = load_raw_qk_lane(query_raw[token], dqk_base);
        const float qs        = head_l2_scale(lane_sumsq(query.value), lane);
        if (lane == 0) {
            key_scale[token]   = ks;
            query_scale[token] = qs;
            decay[token]       = expf(__uint_as_float(gate_raw[token].x));
        }
    }

    if (state_tile == 0 && value_head < kQkHeadCount) {
        for (int task = thread; task < valid * kPacksPerColumn; task += kThreads) {
            const int token = task / kPacksPerColumn;
            const int pack  = task - token * kPacksPerColumn;
            hip_bfloat16* destination = p.key_record +
                                        record_column(p.layer, token) * gdn_dims::kKeyDim +
                                        static_cast<std::int64_t>(qk_head) * kStateDim;
            store_vec(destination + pack * 8, load_vec<uint4>(&key_raw[token][pack * 8]));
        }
    }
    for (int task = thread; task < valid * (kBlockDv / 8); task += kThreads) {
        const int token = task / (kBlockDv / 8);
        const int pack  = task - token * (kBlockDv / 8);
        hip_bfloat16* destination = p.value_record +
                                    record_column(p.layer, token) * gdn_dims::kValueDim +
                                    static_cast<std::int64_t>(value_head) * kStateDim;
        store_vec(destination + tile_dv + pack * 8,
                  load_vec<uint4>(&value_raw[token][pack * 8]));
    }
    if (state_tile == 0) {
        for (int token = thread; token < valid; token += kThreads) {
            p.gate_record[record_column(p.layer, token) * kValueHeadCount + value_head] =
                gate_raw[token];
        }
    }
    __syncthreads();

    const int local_dv  = warp * kDvPerWarp;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);
#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
        const RawQkLane key_lane = load_raw_qk_lane(key_raw[token], dqk_base);
        const float key_factor   = key_scale[token];
        float key[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) key[c] = key_lane.value[c] * key_factor;
        const float alpha = decay[token];
        const float beta  = __uint_as_float(gate_raw[token].y);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float projection  = gdn_row_sums(partial, lane);
        const float v_r         = bf16_to_f32(value_raw[token][local_dv + owned_row]);
        const float owned_delta = gdn_delta(beta, v_r, alpha, projection);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kWaveMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        const RawQkLane query_lane = load_raw_qk_lane(query_raw[token], dqk_base);
        const float query_factor   = query_scale[token];
        float query[kQkPerLane];
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) query[c] = query_lane.value[c] * query_factor;
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                to_bf16(attn_val * kOutputScale);
        }
    }
}

// Zero-LDS, zero-barrier fold tile: replays the record columns into the destination slot and
// rebuilds the conv history tail. Every tile's arithmetic is independent of the grid.
__device__ __forceinline__ void staged_fold_fast(const StagedParams& p,
                                                 const GdnStepControl& control,
                                                 std::int32_t valid, int tile) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const int thread               = warp * kWaveSize + lane;
    const std::uint32_t value_head = static_cast<std::uint32_t>(tile % kValueHeadCount);
    const std::int32_t z           = tile / kValueHeadCount;
    const std::uint32_t qk_head    = value_head % kQkHeadCount;
    const std::int32_t layer       = z / kStateTiles;
    const std::int32_t state_tile  = z % kStateTiles;
    const std::uint32_t tile_dv    = static_cast<std::uint32_t>(state_tile * kBlockDv);
    const std::uint32_t dv_base    = tile_dv + static_cast<std::uint32_t>(warp * kDvPerWarp);
    const std::uint32_t dqk_base   = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;

    if (valid <= 0 && control.source_slot == control.destination_slot) return;

    const float* const state_read =
        p.recurrent + state_layer_offset(control.source_slot, layer) + head_offset;
    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, state_read, dv_base, dqk_base);

    const hip_bfloat16* const key_base = p.key_record +
                                         record_column(layer, 0) * gdn_dims::kKeyDim +
                                         static_cast<std::int64_t>(qk_head) * kStateDim;
    const hip_bfloat16* const value_base = p.value_record +
                                           record_column(layer, 0) * gdn_dims::kValueDim +
                                           static_cast<std::int64_t>(value_head) * kStateDim;
    const int owned_row = (lane >> 3) & (kDvPerWarp - 1);

#pragma unroll 1
    for (std::int32_t token = 0; token < valid; ++token) {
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
                     p.recurrent + state_layer_offset(control.destination_slot, layer) +
                         head_offset,
                     dv_base, dqk_base);
    fold_conv_history(p, layer, static_cast<std::int32_t>(value_head) * kStateTiles + state_tile,
                      thread, control, valid);
}

// Decode and record launch one CTA per tile (grid kValueHeadCount x 1 x kStateTiles); a fold grid
// (kValueHeadCount x 1 x kLayers * kStateTiles, or any smaller flat one) sweeps the tiles in turn.
// Every tile's arithmetic is independent of the grid.
template <StagedMode Mode>
static __global__ void __launch_bounds__(kThreads, 4)
    gdn_staged_kernel(const StagedParams p) {
    if constexpr (Mode == StagedMode::Decode) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_decode_fast(p, tile);
        return;
    }
    if constexpr (Mode == StagedMode::Record) {
        const int tile = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
        staged_record_fast(p, tile);
        return;
    }
    constexpr int kTilesPerLayer = kValueHeadCount * kStateTiles;
    const int tile_begin         = p.layer * kTilesPerLayer;
    const int tile_end           = p.layer_end * kTilesPerLayer;
    pdl_trigger();
    pdl_wait();
    const GdnStepControl control = *p.control;
    const std::int32_t valid     = min(max(control.commit, 0), p.width);
    const int ctas               = static_cast<int>(gridDim.x * gridDim.z);
    for (int tile = tile_begin + static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
         tile < tile_end; tile += ctas) {
        staged_fold_fast(p, control, valid, tile);
    }
}

}  // namespace qwr::kernels::gdn
