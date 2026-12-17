// Token embedding gather into the four residual streams.
//
// The GGUF keeps token_embd as IQ4_NL (1152 B per 2048-dim row), so the gather dequantizes one
// 32-value chunk per thread instead of copying BF16 bytes. BF16 / F16 tables use the same layout
// with a plain convert. `table` may be a host-mapped pointer.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/ggml_dequant.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace qwr::kernels {
namespace {

template <GgmlType T>
__launch_bounds__(1024) __global__
    void embed_gather_kernel(const std::uint8_t* __restrict__ table, const std::int32_t* tokens,
                             std::uint32_t row_bytes, std::int32_t chunks, float* X,
                             hip_bfloat16* emb) {
    pdl_wait();
    pdl_trigger();
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (c >= chunks) return;

    const std::int64_t row = pdl_coherent(tokens)[t];
    const std::uint8_t* rp = table + row * row_bytes;

    float y[32];
    if constexpr (ggml::is_quantized<T>) {
        constexpr ggml::Traits<T> tr;
        ggml::dequant_chunk<T>(rp + static_cast<std::int64_t>(c / tr.kChunksPerBlock) *
                                        tr.kBytesPerBlock,
                               c % tr.kChunksPerBlock, y);
    } else if constexpr (T == GgmlType::BF16) {
        const hip_bfloat16* src = reinterpret_cast<const hip_bfloat16*>(rp) + c * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = bf16_to_float_d(src[j]);
    } else {
        const __half* src = reinterpret_cast<const __half*>(rp) + c * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) y[j] = __half2float(src[j]);
    }

    if (emb != nullptr) {
        hip_bfloat16* dst = emb + static_cast<std::int64_t>(t) * (chunks * 32) + c * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) dst[j] = bf16_from_float(y[j]);
    }
    if (X == nullptr) return;

#pragma unroll
    for (int s = 0; s < dims::kStreams; ++s) {
        float* dst = X + (static_cast<std::int64_t>(t) * dims::kStreams + s) * (chunks * 32) + c * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) dst[j] = y[j];
    }
}

template <GgmlType Type>
void launch_embed(const void* table, std::int32_t dims, const std::int32_t* tokens,
                  std::int32_t count, float* X, hip_bfloat16* emb, hipStream_t stream) {
    const std::uint32_t row_bytes = static_cast<std::uint32_t>(ggml::row_bytes(Type, dims));
    const int chunks              = dims / 32;
    embed_gather_kernel<Type><<<static_cast<unsigned int>(count), static_cast<unsigned int>(chunks),
                                0, stream>>>(static_cast<const std::uint8_t*>(table), tokens,
                                             row_bytes, chunks, X, emb);
}

}  // namespace

void embed_gather(const void* table, GgmlType type, std::int32_t dims, const std::int32_t* tokens,
                  std::int32_t T, float* X, hip_bfloat16* emb, hipStream_t stream) {
    if (T == 0) return;
    if (table == nullptr || tokens == nullptr) {
        throw std::invalid_argument("embed_gather: null table or tokens");
    }
    if (dims <= 0 || (dims % 32) != 0) {
        throw std::invalid_argument("embed_gather: dims must be a positive multiple of 32");
    }
    switch (type) {
    case GgmlType::IQ4_NL: launch_embed<GgmlType::IQ4_NL>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::Q4_0: launch_embed<GgmlType::Q4_0>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::Q8_0: launch_embed<GgmlType::Q8_0>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::Q4_K: launch_embed<GgmlType::Q4_K>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::Q5_K: launch_embed<GgmlType::Q5_K>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::Q2_K: launch_embed<GgmlType::Q2_K>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::BF16: launch_embed<GgmlType::BF16>(table, dims, tokens, T, X, emb, stream); break;
    case GgmlType::F16: launch_embed<GgmlType::F16>(table, dims, tokens, T, X, emb, stream); break;
    default:
        throw std::invalid_argument("embed_gather: unsupported table type");
    }
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
