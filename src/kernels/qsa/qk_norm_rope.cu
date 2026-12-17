// Query/key RMSNorm + RoPE for the QSA layers, read in place from the fused qkv projection
// (query interleaved with the output gate per head), FP32 effective multipliers, HF float32 RoPE
// table. Port of ext/qwengine/src/kernels/qsa/qk_norm_rope.cu to HIP/gfx1101.
//
// One wave owns one head row of one token. Lane l holds dims l + 32 r, so the rotary pairs
// (i, i + 32) of dims [0, 64) are (r = 0, r = 1) of the same lane and the rotation needs no
// shuffle: every lane rotates exactly one pair with frequency l.
#include "kernels/qsa/qsa.h"

#include "kernels/qsa/qsa_common.cuh"

#include <cstdint>

namespace qwr::kernels {
namespace {

using namespace qsa_detail;

constexpr int kRowsPerCta    = 8;                             // one wave per row
constexpr int kRowsPerToken  = kQsaHeads + kQsaKvHeads;       // 18 head rows per token
constexpr int kElemsPerLane  = kQsaHeadDim / kWarpSize;       // 8

__device__ __forceinline__ void norm_rope_row(const hip_bfloat16* __restrict__ src,
                                              const float* __restrict__ weight,
                                              std::int32_t position, hip_bfloat16* __restrict__ dst,
                                              int lane) {
    hip_bfloat16 out[kElemsPerLane];
    norm_rope_row_bf16(src, weight, position, out, lane);
#pragma unroll
    for (int r = 0; r < kElemsPerLane; ++r) dst[lane + kWarpSize * r] = out[r];
}

__global__ __launch_bounds__(kRowsPerCta * 32) void qsa_qk_norm_rope_kernel(
    const hip_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    hip_bfloat16* __restrict__ q_out, hip_bfloat16* __restrict__ k_out, std::int32_t tokens) {
    const int lane  = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int row   = static_cast<int>(blockIdx.x) * kRowsPerCta + static_cast<int>(threadIdx.x) / kWarpSize;
    const int token = row / kRowsPerToken;
    const int head  = row - token * kRowsPerToken;
    if (token >= tokens) return;
    const bool query = head < kQsaHeads;
    const std::int64_t in_offset =
        static_cast<std::int64_t>(token) * kQsaQkvLd +
        (query ? head * 2 * kQsaHeadDim : kQsaKeyCol + (head - kQsaHeads) * kQsaHeadDim);
    const std::int32_t position = positions[token];
    if (query) {
        hip_bfloat16* dst =
            q_out + (static_cast<std::int64_t>(token) * kQsaHeads + head) * kQsaHeadDim;
        norm_rope_row(qkv + in_offset, q_weight, position, dst, lane);
    } else {
        hip_bfloat16* dst =
            k_out + (static_cast<std::int64_t>(token) * kQsaKvHeads + head - kQsaHeads) * kQsaHeadDim;
        norm_rope_row(qkv + in_offset, k_weight, position, dst, lane);
    }
}

}  // namespace

void qsa_qk_norm_rope(const hip_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const std::int32_t* positions, std::int32_t tokens, hip_bfloat16* q_out,
                      hip_bfloat16* k_out, hipStream_t stream) {
    if (tokens <= 0) return;
    const int rows = tokens * kRowsPerToken;
    qsa_qk_norm_rope_kernel<<<dim3(static_cast<unsigned>((rows + kRowsPerCta - 1) / kRowsPerCta)),
                             dim3(kRowsPerCta * 32), 0, stream>>>(
        qkv, q_norm, k_norm, positions, q_out, k_out, tokens);
}

}  // namespace qwr::kernels
