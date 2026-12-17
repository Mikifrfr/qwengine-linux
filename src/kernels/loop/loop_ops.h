#pragma once

// HIP kernels for recurrent-depth 4-stream HyperConnection layer looping
// (Open-Channel v4 `HCWorkspaceEntry`, `HCCrossPassMixer`, and `LoopCD-Hidden`).
//
// All tensors are token-major over the 4-stream HC residual highway [T][4][2048] (= [T][8192]):
//   - `norm_*_1p`: pre-shifted (1.0f + weight) FP32 [8192]
//   - `gs_tanh`, `gm_eff`, `gamma_eff`, `one_plus_dkappa_eff`: pre-folded FP32 [8192]
// All launches are 100% HIP-graph capturable (no allocations, no stream synchronizations).
// Port of ext/qwengine/src/kernels/loop/loop_ops.h to HIP.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

// WorkspaceEntry front half:
//   ns = rms_norm_1p(s_prev, norm_s_1p)         [T][4][2048]
//   na = rms_norm_1p(anchor, norm_a_1p)         [T][4][2048]
//   cat_bf16[t] = [bf16(ns[t]) | bf16(na[t])]   [T][16384]
//   s_hat = mul_ref_rms ? ns * rms(anchor) : rms_match(ns, anchor)
//   mixed_f32 = anchor + gs_tanh * (s_hat - anchor)
void loop_workspace_entry_prep(const float* anchor, const float* s_prev, const float* norm_s_1p,
                               const float* norm_a_1p, const float* gs_tanh, bool mul_ref_rms,
                               std::int32_t tokens, hip_bfloat16* cat_bf16, float* mixed_f32,
                               hipStream_t stream);

// WorkspaceEntry back half:
//   d = delta_rms_match ? rms_match(delta_bf16, anchor) : float(delta_bf16)
//   x_out = mixed_f32 + gm_eff * d   (x_out may alias mixed_f32)
void loop_workspace_entry_finish(const float* anchor, const float* mixed_f32,
                                 const hip_bfloat16* delta_bf16, const float* gm_eff,
                                 bool delta_rms_match, std::int32_t tokens, float* x_out,
                                 hipStream_t stream);

// CrossPassMixer front half:
//   u_bf16 = bf16(rms_norm_1p(m_source, norm_1p))   [T][8192]
void loop_mixer_norm(const float* m_source, const float* norm_1p, std::int32_t tokens,
                     hip_bfloat16* u_bf16, hipStream_t stream);

// CrossPassMixer back half (in-place on x_inout):
//   d = delta_rms_match ? rms_match(delta_bf16, x_inout) : float(delta_bf16)
//   x_inout = one_plus_dkappa_eff * x_inout + gamma_eff * d
void loop_mixer_finish(float* x_inout, const hip_bfloat16* delta_bf16,
                       const float* one_plus_dkappa_eff, const float* gamma_eff,
                       bool delta_rms_match, std::int32_t tokens, hipStream_t stream);

// Optional inference-time LoopCD-Hidden extrapolation (in-place on s_final_inout):
//   raw = s_final + omega * (s_final - s_ref)
//   s_final = rms_match(raw, s_final)   (per-stream [4][2048] or global [8192])
void loop_cd_hidden(float* s_final_inout, const float* s_ref, float omega, bool global_rms,
                    std::int32_t tokens, hipStream_t stream);

}  // namespace qwr::kernels
