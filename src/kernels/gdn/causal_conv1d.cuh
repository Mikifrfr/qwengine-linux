#pragma once

// Depthwise causal width-4 convolution with fused SiLU over the 8192 GDN conv channels.
// qwen4exp GGUF layout: input x = qkvz columns 0..8191 (row stride 12288), weight F32 [8192][4]
// channel-major with tap 0 oldest (ggml `ssm_conv1d`, tap fastest), history BF16 [3][8192] oldest
// first, output BF16 [T][8192]. Every form evaluates conv4_silu, so decode, record and prefill
// outputs agree bit for bit for equal inputs. SiLU is x / (1 + exp(-x)) in FP32.

#include "kernels/gdn/common.cuh"
#include "kernels/gdn/gdn.h"
#include "kernels/common/pdl.cuh"

#include <hip/hip_bfloat16.h>

#include <cstdint>

namespace qwr::kernels::gdn {

inline constexpr std::int64_t kConvC = gdn_dims::kConvChannels;
inline constexpr std::int64_t kXLd   = gdn_dims::kQkvzLd;

// Accumulation order is tap 0 (oldest) first, matching ggml_ssm_conv's k = 0..3 loop.
__device__ __forceinline__ float conv4_silu_f(float4 w, float x0, float x1, float x2, float x3) {
    float acc = w.x * x0;
    acc       = fmaf(w.y, x1, acc);
    acc       = fmaf(w.z, x2, acc);
    acc       = fmaf(w.w, x3, acc);
    return silu(acc);
}

__device__ __forceinline__ float conv4_silu(float4 w, hip_bfloat16 x0, hip_bfloat16 x1,
                                            hip_bfloat16 x2, hip_bfloat16 x3) {
    return conv4_silu_f(w, bf16_to_f32(x0), bf16_to_f32(x1), bf16_to_f32(x2), bf16_to_f32(x3));
}

__device__ __forceinline__ float4 conv_weight(const float* weight, std::int64_t c) {
    return load_vec<float4>(weight + c * 4);
}

__device__ __forceinline__ std::int64_t conv_history_offset(std::int32_t slot, std::int32_t layer) {
    return (static_cast<std::int64_t>(slot) * kLayers + layer) *
           static_cast<std::int64_t>(gdn_dims::kConvLayerElems);
}

// T = 1 decode, in place on the selected slot's history.
static __global__ void conv_decode_kernel(const hip_bfloat16* __restrict__ x,
                                          const float* __restrict__ weight,
                                          hip_bfloat16* __restrict__ conv_states,
                                          std::int32_t layer,
                                          const GdnStepControl* __restrict__ control,
                                          hip_bfloat16* __restrict__ out) {
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) return;
    const float4 w = conv_weight(weight, c);
    hip_bfloat16* history =
        conv_states + conv_history_offset(pdl_load_settled(&control->source_slot), layer);
    const hip_bfloat16 s0 = history[c];
    const hip_bfloat16 s1 = history[kConvC + c];
    const hip_bfloat16 s2 = history[2 * kConvC + c];
    pdl_wait();
    const hip_bfloat16 x0   = pdl_coherent(x)[c];
    out[c]                  = to_bf16(conv4_silu(w, s0, s1, s2, x0));
    history[c]              = s1;
    history[kConvC + c]     = s2;
    history[2 * kConvC + c] = x0;
}

// T <= 16 verify columns from the selected slot's history; no state write. Zero-LDS,
// zero-barrier 1-thread-per-channel form: loads the weight and the 3 history taps once, then
// streams T tokens through registers.
template <int ExactT = 0>
static __global__ void conv_record_kernel(const hip_bfloat16* __restrict__ x,
                                          const float* __restrict__ weight,
                                          const hip_bfloat16* __restrict__ conv_states,
                                          std::int32_t layer,
                                          const GdnStepControl* __restrict__ control,
                                          hip_bfloat16* __restrict__ conv_record,
                                          hip_bfloat16* __restrict__ out, std::int32_t tokens) {
    pdl_trigger();
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) return;
    const float4 w = conv_weight(weight, c);
    const hip_bfloat16* init =
        conv_states + conv_history_offset(pdl_load_settled(&control->source_slot), layer);
    hip_bfloat16 s0 = init[c];
    hip_bfloat16 s1 = init[kConvC + c];
    hip_bfloat16 s2 = init[2 * kConvC + c];
    pdl_wait();
    const hip_bfloat16* xs = pdl_coherent(x);
    hip_bfloat16* rec_base =
        conv_record + static_cast<std::int64_t>(layer) * gdn_dims::kMaxRecordWidth * kConvC + c;
    if constexpr (ExactT > 0) {
        hip_bfloat16 xv[ExactT];
#pragma unroll
        for (int t = 0; t < ExactT; ++t) xv[t] = xs[static_cast<std::int64_t>(t) * kXLd + c];
#pragma unroll
        for (int t = 0; t < ExactT; ++t) {
            const hip_bfloat16 x3 = xv[t];
            out[static_cast<std::int64_t>(t) * kConvC + c] = to_bf16(conv4_silu(w, s0, s1, s2, x3));
            rec_base[static_cast<std::int64_t>(t) * kConvC] = x3;
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
    } else {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const hip_bfloat16 x3 = xs[static_cast<std::int64_t>(t) * kXLd + c];
            out[static_cast<std::int64_t>(t) * kConvC + c] =
                to_bf16(conv4_silu(w, s0, s1, s2, x3));
            rec_base[static_cast<std::int64_t>(t) * kConvC] = x3;
            s0 = s1;
            s1 = s2;
            s2 = x3;
        }
    }
}

// Prefill: one thread per (token, channel pair), both channels of the pair in registers.
static __global__ void conv_prefill_kernel(const hip_bfloat16* __restrict__ x,
                                           const float* __restrict__ weight,
                                           const hip_bfloat16* __restrict__ state_in,
                                           hip_bfloat16* __restrict__ out, std::int32_t T) {
    constexpr std::int64_t kPairs = kConvC / 2;
    const std::int64_t pair_blocks = (kPairs + blockDim.x - 1) / blockDim.x;
    const std::int64_t block       = blockIdx.x;
    const std::int32_t t           = static_cast<std::int32_t>(block / pair_blocks);
    const std::int64_t p =
        (block - static_cast<std::int64_t>(t) * pair_blocks) * blockDim.x + threadIdx.x;
    if (t >= T || p >= kPairs) return;

    const auto tap = [&](int half, std::int32_t pos) {
        const hip_bfloat16* src = pos < 0 ? state_in + (pos + 3) * kConvC + 2 * p
                                          : x + static_cast<std::int64_t>(pos) * kXLd + 2 * p;
        return bf16_to_f32(src[half]);
    };
    const float lo = conv4_silu_f(conv_weight(weight, 2 * p), tap(0, t - 3), tap(0, t - 2),
                                  tap(0, t - 1), tap(0, t));
    const float hi = conv4_silu_f(conv_weight(weight, 2 * p + 1), tap(1, t - 3), tap(1, t - 2),
                                  tap(1, t - 1), tap(1, t));
    out[static_cast<std::int64_t>(t) * kConvC + 2 * p]     = to_bf16(lo);
    out[static_cast<std::int64_t>(t) * kConvC + 2 * p + 1] = to_bf16(hi);
}

// Trailing history after T prefill tokens. Runs after conv_prefill_kernel (stream order), and the
// initial values are loaded before any store, so state_out may alias state_in.
static __global__ void conv_prefill_state_kernel(const hip_bfloat16* x,
                                                 const hip_bfloat16* state_in,
                                                 hip_bfloat16* state_out, std::int32_t T) {
    const std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (c >= kConvC) return;
    const hip_bfloat16 old[3] = {state_in[c], state_in[kConvC + c], state_in[2 * kConvC + c]};
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = T - 3 + s;
        state_out[s * kConvC + c] =
            pos < 0 ? old[pos + 3] : x[static_cast<std::int64_t>(pos) * kXLd + c];
    }
}

}  // namespace qwr::kernels::gdn
