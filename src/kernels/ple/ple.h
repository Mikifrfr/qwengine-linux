#pragma once

// Per-layer n-gram embedding (PLE) for Qwen4-35B-A3B, applied before layer 1's attention GR.
//
//   E   = 16 IQ4_NL rows x 128 values (72 B per head row, 1152 B per token) -> BF16 [T][2048]
//   K   = key(E)    BF16 [T][8192], V = value(E) BF16 [T][2048]        (linear area)
//   Kn  = bf16(rmsnorm_2048-groups(K) * norm_key)
//   Qn  = bf16(rmsnorm_2048-groups(X) * norm_query)
//   g_s = sum_d Kn_s * Qn_s / sqrt(2048);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//   GV_s = bf16(sigmoid(g_s) * V)
//   c   = bf16(rmsnorm_2048-groups(GV) * norm_conv)
//   out = GV + silu(w0*c[t-9] + w1*c[t-6] + w2*c[t-3] + w3*c[t])   (depthwise, 8192 channels)
//   X  += out
// All norms use eps 1e-6 with FP32 effective multipliers (1+w). The conv state is the last 9 c
// vectors, BF16 [9][8192] oldest first (zero at sequence start).
//
// The engram row format is the GGUF IQ4_NL one our 11.5 GB shard-2 asset uses: 4 blocks of 18 B per
// 128-value head row (fp16 d + 16 packed bytes), decoded with ggml's non-linear 4-bit codebook.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwr::kernels {

// Rows are the host-mapped shard-2 gather buffer: [T][16 heads][72 B]. `weight_scale` is an extra
// global multiplier (1.0 for the GGUF engram, which is self-scaling through each block's d).
// Output E is BF16 [T][2048].
void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, hip_bfloat16* E,
                 hipStream_t stream);

// EXL3 v2 n-gram table rows: [T][16 heads][66 B] (`exl3_ngram_trellis`, K=4, ring dim 128), decoded
// with the `mul1` codebook and the per-head F16 bias [16][128] given as a device pointer in
// `head_bias`. Output E is BF16 [T][2048].
void ple_dequant_exl3(const std::uint8_t* rows, std::int32_t T, const void* head_bias,
                      hip_bfloat16* E, hipStream_t stream);

struct PleMixWeights {
    const float* norm_key    = nullptr;  // [8192] (1 + w)
    const float* norm_query  = nullptr;  // [8192] (1 + w)
    const float* norm_conv   = nullptr;  // [8192] (1 + w)
    const float* conv_weight = nullptr;  // [8192][4], tap 0 oldest (GGUF `ple_conv1d`)
};

// Workspace for ple_mix over T tokens (per-(token, stream) gate values).
[[nodiscard]] std::size_t ple_mix_workspace_bytes(std::int32_t T);

// X FP32 [T][4][2048] += out (see above). K BF16 [T][8192], V BF16 [T][2048]. c_record receives c,
// BF16 [T][8192]; column t's conv reads c_record for t-9+3j >= 0 and conv_state[9 + t-9+3j]
// otherwise.
//   commit_state == false (decode/verify, T <= kMaxStepTokens): conv_state is read only; ple_fold
//     later commits the accepted prefix of c_record.
//   commit_state == true (prefill chunk, any T): afterwards conv_state = last 9 of
//     (conv_state || c[0:T]).
void ple_mix(float* X, const hip_bfloat16* K, const hip_bfloat16* V, const PleMixWeights& w,
             hip_bfloat16* conv_state, hip_bfloat16* c_record, std::int32_t T, bool commit_state,
             void* workspace, std::size_t workspace_bytes, hipStream_t stream, bool tree4 = false);

// conv_state = last 9 of (conv_state || c_record[0:n]) with n = clamp(*n_commit, 0, max_commit)
// read from device memory (accepted drafts + 1). c_record is BF16 [>= max_commit][8192].
void ple_fold(hip_bfloat16* conv_state, const hip_bfloat16* c_record, const std::int32_t* n_commit,
              std::int32_t max_commit, hipStream_t stream);

// Zeroes the 9-vector conv history (sequence start).
void ple_reset(hip_bfloat16* conv_state, hipStream_t stream);

}  // namespace qwr::kernels
