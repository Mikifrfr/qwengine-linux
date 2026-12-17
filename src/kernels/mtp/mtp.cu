// MTP glue kernels: whole-row RMSNorm to BF16 and the stream merge h + e.
// Port of ext/qwengine/src/kernels/mtp/mtp.cu to HIP/gfx1101 (same reduction order, same rounding).
#include "kernels/mtp/mtp.h"

#include "core/model_dims.h"

#include <cstdint>
#include <stdexcept>

namespace qwr::kernels {
namespace {

using dims::kHidden;
using dims::kStreamHidden;
using dims::kRmsEps;

constexpr int kNormThreads = 256;

__device__ __forceinline__ float bf16_to_float(hip_bfloat16 value) {
    return __uint_as_float(static_cast<unsigned>(value.data) << 16);
}

__device__ __forceinline__ hip_bfloat16 float_to_bf16(float value) {
    const unsigned bits    = __float_as_uint(value);
    const unsigned rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    hip_bfloat16 out;
    out.data = static_cast<unsigned short>(rounded >> 16);
    return out;
}

__device__ __forceinline__ void load8(const hip_bfloat16* p, float (&out)[8]) {
    unsigned words[4];
    __builtin_memcpy(words, p, sizeof(words));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = __uint_as_float((words[i] & 0xffffu) << 16);
        out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ void load8(const float* p, float (&out)[8]) {
    float4 a, b;
    __builtin_memcpy(&a, p, sizeof(a));
    __builtin_memcpy(&b, p + 4, sizeof(b));
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

// One workgroup per row; deterministic reduction (fixed per-thread order, shuffle tree, warps in
// order), matching the source project's FP32 accumulation exactly.
template <class In>
__global__ __launch_bounds__(kNormThreads) void rmsnorm_bf16_kernel(const In* __restrict__ x,
                                                                    std::int32_t n_cols,
                                                                    const float* __restrict__ mult,
                                                                    hip_bfloat16* __restrict__ out) {
    __shared__ float red[kNormThreads / 32];
    const In* row       = x + static_cast<std::int64_t>(blockIdx.x) * n_cols;
    hip_bfloat16* orow  = out + static_cast<std::int64_t>(blockIdx.x) * n_cols;
    const int chunks    = n_cols / 8;
    float sum           = 0.0f;
    for (int c = threadIdx.x; c < chunks; c += kNormThreads) {
        float v[8];
        load8(row + c * 8, v);
#pragma unroll
        for (int e = 0; e < 8; ++e) sum += v[e] * v[e];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) total += red[w];
    const float r = 1.0f / sqrtf(total / static_cast<float>(n_cols) + kRmsEps);

    for (int c = threadIdx.x; c < chunks; c += kNormThreads) {
        float v[8];
        load8(row + c * 8, v);
        float4 m0, m1;
        __builtin_memcpy(&m0, mult + c * 8, sizeof(m0));
        __builtin_memcpy(&m1, mult + c * 8 + 4, sizeof(m1));
        const float m[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        hip_bfloat16 o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = float_to_bf16(v[e] * r * m[e]);
        __builtin_memcpy(orow + c * 8, o, sizeof(o));
    }
}

constexpr int kMergeThreads = 256;
constexpr int kMergeChunks  = kStreamHidden / 8;

__global__ void mtp_merge_streams_kernel(const hip_bfloat16* __restrict__ h,
                                         const hip_bfloat16* __restrict__ e, std::int32_t T,
                                         float* __restrict__ X) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kMergeChunks) return;
    const std::int64_t t = idx / kMergeChunks;
    const int ch0        = static_cast<int>(idx - t * kMergeChunks) * 8;
    const int d0         = ch0 % kHidden;
    float hv[8], ev[8];
    load8(h + t * kStreamHidden + ch0, hv);
    load8(e + t * kHidden + d0, ev);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = bf16_to_float(float_to_bf16(hv[i] + ev[i]));
    float4 a = make_float4(o[0], o[1], o[2], o[3]);
    float4 b = make_float4(o[4], o[5], o[6], o[7]);
    __builtin_memcpy(X + t * kStreamHidden + ch0, &a, sizeof(a));
    __builtin_memcpy(X + t * kStreamHidden + ch0 + 4, &b, sizeof(b));
}

template <class In>
void rmsnorm_launch(const In* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                    hip_bfloat16* out, hipStream_t stream) {
    if (T == 0) return;
    if (n_cols <= 0 || n_cols % 8 != 0) {
        throw std::invalid_argument("rmsnorm_bf16: n_cols must be a positive multiple of 8");
    }
    if (reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(out) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(mult) % 16 != 0) {
        throw std::invalid_argument("rmsnorm_bf16: x, mult and out must be 16-byte aligned");
    }
    rmsnorm_bf16_kernel<In><<<dim3(static_cast<unsigned>(T)), dim3(kNormThreads), 0, stream>>>(
        x, n_cols, mult, out);
}

}  // namespace

void rmsnorm_bf16(const hip_bfloat16* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  hip_bfloat16* out, hipStream_t stream) {
    rmsnorm_launch(x, T, n_cols, mult, out, stream);
}

void rmsnorm_bf16(const float* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  hip_bfloat16* out, hipStream_t stream) {
    rmsnorm_launch(x, T, n_cols, mult, out, stream);
}

void mtp_merge_streams(const hip_bfloat16* h, const hip_bfloat16* e, std::int32_t T, float* X_mtp,
                       hipStream_t stream) {
    if (T == 0) return;
    const std::int64_t items = static_cast<std::int64_t>(T) * kMergeChunks;
    const unsigned grid = static_cast<unsigned>((items + kMergeThreads - 1) / kMergeThreads);
    mtp_merge_streams_kernel<<<dim3(grid), dim3(kMergeThreads), 0, stream>>>(h, e, T, X_mtp);
}

}  // namespace qwr::kernels
