#pragma once

// Elementwise GDN gate prep over [T][32] value heads. Input ab FP32 [T][64] in the GGUF
// `ssm_beta_alpha` row order: columns 0..31 are the beta logits, columns 32..63 the alpha logits.
//   beta[t][h] = sigmoid(ab[t][h])
//   g[t][h]    = ssm_a[h] * softplus(ab[t][32 + h] + dt_bias[h])
// ssm_a is the GGUF tensor as stored (already the negated/exponentiated -exp(A_log) form the
// qwen4exp graph multiplies softplus by), so no extra exp is applied here. Transcendentals use the
// plain FP32 math functions, never polynomial approximations.

#include "kernels/gdn/common.cuh"
#include "kernels/gdn/gdn.h"
#include "kernels/common/pdl.cuh"

#include <cstdint>

namespace qwr::kernels::gdn {

static __global__ void gating_kernel(const float* __restrict__ ab, const float* __restrict__ ssm_a,
                                     const float* __restrict__ dt_bias, float* __restrict__ g,
                                     float* __restrict__ beta, std::int64_t n) {
    pdl_trigger();
    const std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    constexpr int kV     = gdn_dims::kValueHeads;
    const std::int64_t t = i / kV;
    const int h          = static_cast<int>(i - t * kV);
    const float a_scale  = ssm_a[h];
    const float bias     = dt_bias[h];
    pdl_wait();
    const float* ab_row = pdl_coherent(ab) + t * gdn_dims::kAbLd;
    const float beta_logit = ab_row[gdn_dims::kBetaOffset + h];
    const float alpha_logit = ab_row[gdn_dims::kAlphaOffset + h];
    beta[i] = sigmoid(beta_logit);
    g[i]    = a_scale * softplus(alpha_logit + bias);
}

}  // namespace qwr::kernels::gdn
