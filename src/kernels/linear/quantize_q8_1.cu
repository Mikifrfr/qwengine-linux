// Q8_1 activation quantization (lift of ggml-cuda/quantize.cu:106 `quantize_q8_1`).
//
// One wave32 handles one 32-value block: a butterfly max gives the block scale, the int8 codes
// are dp4a-ready, and the block's `s` field carries d * sum(qs) so the K-quant min terms collapse
// to one multiply. No allocation, no sync, graph-capturable.
#include "kernels/common/ggml_dequant.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <stdexcept>

namespace qwr::kernels {
namespace {

inline constexpr int kQuantWarps        = 8;
inline constexpr int kQuantBlockThreads = kQuantWarps * 32;
static_assert(kQuantBlockThreads <= 1024);

__launch_bounds__(kQuantBlockThreads) __global__
    void quantize_q8_1_kernel(const hip_bfloat16* __restrict__ x,
                              ggml::block_q8_1* __restrict__ y, std::int64_t blocks) {
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int64_t block   = static_cast<std::int64_t>(blockIdx.x) * kQuantWarps +
                          (static_cast<std::int64_t>(threadIdx.x) >> 5);
    if (block >= blocks) return;

    const float xi = bf16_to_float_d(x[block * 32 + lane]);
    float amax     = fabsf(xi);
    amax           = warp_max<32>(amax);

    const float d  = amax / 127.0f;
    const int q    = amax == 0.0f ? 0 : static_cast<int>(roundf(xi / d));
    const int8_t q8 = static_cast<std::int8_t>(q);
    const int sum   = warp_sum<32>(q);

    y[block].qs[lane] = q8;
    if (lane == 0) {
        y[block].d = __float2half(d);
        y[block].s = __float2half(d * static_cast<float>(sum));
    }
}

}  // namespace

void quantize_activations_q8_1(const hip_bfloat16* src, std::int32_t rows, std::int32_t k,
                               ggml::block_q8_1* dst, hipStream_t stream) {
    if (rows <= 0 || k <= 0) return;
    if ((k % 32) != 0) {
        throw std::invalid_argument("quantize_activations_q8_1: k must be a multiple of 32");
    }
    const std::int64_t blocks = static_cast<std::int64_t>(rows) * (k / 32);
    const auto grid = static_cast<unsigned int>((blocks + kQuantWarps - 1) / kQuantWarps);
    quantize_q8_1_kernel<<<grid, kQuantBlockThreads, 0, stream>>>(src, dst, blocks);
}

}  // namespace qwr::kernels
