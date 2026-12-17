#pragma once

// MTP draft-layer glue (vLLM qwen4_exp nvidia/mtp.py):
//   e = fc_embedding(rmsnorm_2560(embed(tok_{t+1}); pre_fc_norm_embedding))
//   h = fc_hidden(rmsnorm_10240(X_pre_mixer; pre_fc_norm_hidden)) applied per stream
//   X_mtp[t][s] = h[t][s] + e[t]
// The fc projections are linear-area kernels; this area owns the norms and the merge.
// Port of ext/qwengine/src/kernels/mtp/mtp.h to HIP (Qwen4-35B-A3B dims: hidden 2048, 4 streams).
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwr::kernels {

// out[t][i] = bf16(float(x[t][i]) * rsqrt(mean_i x[t][i]^2 + 1e-6) * mult[i]) for one norm over all
// n_cols values of each row; mult is the FP32 effective multiplier (1 + w). BF16 input: the
// 2048-wide embedding norm. FP32 input: the 8192-wide norm over the pre-mixer streams
// X [T][4][2048]. n_cols must be a positive multiple of 8; rows are contiguous; x, mult and out
// must be 16-byte aligned.
void rmsnorm_bf16(const hip_bfloat16* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  hip_bfloat16* out, hipStream_t stream);
void rmsnorm_bf16(const float* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  hip_bfloat16* out, hipStream_t stream);

// X_mtp[t][s][d] = float(bf16(float(h[t][s][d]) + float(e[t][d]))): h bf16 [T][4][2048]
// (fc_hidden output over T*4 rows), e bf16 [T][2048], X_mtp FP32 [T][4][2048].
void mtp_merge_streams(const hip_bfloat16* h, const hip_bfloat16* e, std::int32_t T, float* X_mtp,
                       hipStream_t stream);

}  // namespace qwr::kernels
