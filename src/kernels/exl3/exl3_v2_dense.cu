// EXL3 v2 (`mul1` codebook, QWR_EXL3_V2=1) dense projection path -- LEGACY FALLBACK.
//
// The checkpoint stores dense/QSA/GDN/shared-expert/lm_head weights as integer-bitrate `mul1`
// trellises (cb=2, marker 0x83DCD12D). Integer-bitrate mul1 dense weights now run the tuned
// CB-templated kernels in exl3_linear.cu (CB=2 instantiations of gemv_kernel /
// gemm_prefill_kernel / gemm_prefill_ws_kernel; the trellis layout is identical to mcg, only
// exl3_cb_2 differs). This translation unit remains as the correctness-first fallback for
// mul1 bitrates outside the compiled 4/5/6 set (it throws there, preserving prior behavior).
// It prioritises correctness over throughput:
//
//   xr[T][k]      = f16(H128(x[t] * suh))                 (one wave per 128-wide k chunk)
//   raw[T][n]     = xr @ W_hat                            (one 256-thread CTA per 16-col n tile,
//                                                          tile loaded into LDS, one state per
//                                                          thread p=0..255, multi-token reuse)
//   out[T][n]     = epilogue(H128(raw) * svh)             (one wave per 128-wide n chunk)
//
// The trellis tile decode uses exl3::tile_state_at / mul1_1 from exl3_mcg.cuh (bit-exact with
// exllamav3's decode_3inst<2>).
#include "kernels/exl3/exl3.h"

#include "kernels/common/math.cuh"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/exl3/exl3_mcg.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using exl3::h_bits;
using exl3::h_from_bits;
using exl3::u32;

constexpr int kTokBlock = 16;
constexpr int kV2Threads = 256;

__global__ void __launch_bounds__(32) v2_rot_rows_kernel(const Bf16* __restrict__ x,
                                                         const __half* __restrict__ suh,
                                                         std::uint16_t* __restrict__ out,
                                                         std::int32_t k, std::int32_t rows) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (row >= rows) return;
    const Bf16* src      = x + static_cast<std::size_t>(row) * k + chunk;
    const __half* su     = suh + chunk;
    std::uint16_t* dst   = out + static_cast<std::size_t>(row) * k + chunk;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
    }
    exl3::had128_wave_scaled(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
}

template <int bits>
__global__ __launch_bounds__(kV2Threads) void v2_dense_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    std::int32_t k, std::int32_t n, std::int32_t n_calc, std::int32_t tokens,
    float* __restrict__ raw) {
    constexpr int kTileU16 = 16 * bits;
    constexpr int kWords   = 8 * bits;
    __shared__ __align__(16) u32 s_tile[kWords];
    __shared__ float s_red[kTokBlock][256];

    const int tid  = static_cast<int>(threadIdx.x);
    const int nt   = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kTokBlock;
    const int ntk  = min(kTokBlock, tokens - row0);
    if (ntk <= 0) return;

    const int p    = tid;  // 0..255 == trellis state index
    const int lane = p >> 3;
    const int j    = p & 7;
    const int r    = exl3::tile_row(lane, j);
    const int c    = exl3::tile_col(lane, j);

    const std::int32_t kb = k >> 4;
    const std::int32_t nb = n >> 4;
    const u32* wbase      = reinterpret_cast<const u32*>(trellis);

    float acc[kTokBlock];
#pragma unroll
    for (int tk = 0; tk < kTokBlock; ++tk) acc[tk] = 0.0f;

    for (std::int32_t kt = 0; kt < kb; ++kt) {
        const u32* tile = wbase + (static_cast<std::size_t>(kt) * nb + nt) * kWords;
        if (tid < kWords) s_tile[tid] = tile[tid];
        __syncthreads();
        const u32 state = exl3::tile_state_at(s_tile, (p + 1) * bits, kWords);
        const float w   = __half2float(exl3::mul1_1(state));
        const std::int32_t krow = kt * 16 + r;
        for (int tk = 0; tk < ntk; ++tk) {
            const __half xv = h_from_bits(xr[static_cast<std::size_t>(row0 + tk) * k + krow]);
            acc[tk] = fmaf(__half2float(xv), w, acc[tk]);
        }
        __syncthreads();
    }

    for (int tk = 0; tk < ntk; ++tk) s_red[tk][c * 16 + r] = acc[tk];
    __syncthreads();
    for (int idx = tid; idx < 16 * ntk; idx += kV2Threads) {
        const int tk = idx >> 4;
        const int col = idx & 15;
        float sum = 0.0f;
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) sum += s_red[tk][col * 16 + rr];
        const std::int32_t out_col = nt * 16 + col;
        if (out_col < n_calc) {
            raw[static_cast<std::size_t>(row0 + tk) * n + out_col] = sum;
        }
    }
}

__device__ __forceinline__ void v2_epi_store(const LinearEpilogueParams& ep, std::int32_t n,
                                             std::int32_t col, std::int32_t token, float v) {
    switch (ep.kind) {
    case LinearEpilogue::StoreBf16: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        static_cast<hip_bfloat16*>(ep.out)[static_cast<std::int64_t>(token) * ld + col] =
            hip_bfloat16(v);
        break;
    }
    case LinearEpilogue::StoreF32: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        static_cast<float*>(ep.out)[static_cast<std::int64_t>(token) * ld + col] = v;
        break;
    }
    case LinearEpilogue::GrWrite: {
        float* base = static_cast<float*>(ep.out) + static_cast<std::int64_t>(token) * 4 * n + col;
        const float inj[4] = {ep.inj[static_cast<std::int64_t>(token) * 4 + 0],
                              ep.inj[static_cast<std::int64_t>(token) * 4 + 1],
                              ep.inj[static_cast<std::int64_t>(token) * 4 + 2],
                              ep.inj[static_cast<std::int64_t>(token) * 4 + 3]};
        for (int s = 0; s < 4; ++s) {
            float* d = base + static_cast<std::int64_t>(s) * n;
            *d       = fmaf(inj[s], v, *d);
        }
        break;
    }
    default: break;
    }
}

__global__ __launch_bounds__(32) void v2_out_had_kernel(
    const float* __restrict__ raw, const __half* __restrict__ svh, std::int32_t n,
    std::int32_t tokens, LinearEpilogueParams ep) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (row >= tokens) return;
    const float* src = raw + static_cast<std::size_t>(row) * n + chunk + lane * 4;
    float v[4] = {src[0], src[1], src[2], src[3]};
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + chunk;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = chunk + lane * 4 + i;
        const float y = v[i] * __half2float(sv[lane * 4 + i]);
        v2_epi_store(ep, n, col, row, y);
    }
}

}  // namespace

std::size_t exl3_v2_linear_workspace_bytes(const Exl3Weight& w, std::int32_t tokens) {
    if (tokens <= 0 || w.k <= 0 || w.n <= 0) return 0;
    const std::size_t xr = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k) * 2;
    const std::size_t xr_aligned = (xr + 255) & ~static_cast<std::size_t>(255);
    return xr_aligned + static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.n) * 4;
}

void exl3_v2_linear(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                    const LinearEpilogueParams& ep, void* workspace, std::size_t workspace_bytes,
                    hipStream_t stream, std::int32_t n_out) {
    if (tokens <= 0) return;
    if (!w.mul1 || w.half_k) {
        throw std::invalid_argument("exl3_v2_linear: requires integer-bitrate mul1 weight");
    }
    if (w.trellis == nullptr || w.suh == nullptr || w.svh == nullptr || x == nullptr ||
        ep.out == nullptr) {
        throw std::invalid_argument("exl3_v2_linear: null buffer");
    }
    if (w.k <= 0 || w.n <= 0 || (w.k % 128) != 0 || (w.n % 128) != 0 ||
        w.k_bits < 1 || w.k_bits > 8) {
        throw std::invalid_argument("exl3_v2_linear: unsupported weight geometry");
    }
    if (ep.kind != LinearEpilogue::StoreBf16 && ep.kind != LinearEpilogue::StoreF32 &&
        ep.kind != LinearEpilogue::GrWrite) {
        throw std::invalid_argument("exl3_v2_linear: epilogue not implemented for v2");
    }
    if (ep.kind == LinearEpilogue::GrWrite && ep.inj == nullptr) {
        throw std::invalid_argument("exl3_v2_linear: GrWrite needs inj");
    }
    const std::int32_t n_calc = n_out > 0 ? n_out : w.n;
    if (n_calc <= 0 || (n_calc % 128) != 0 || n_calc > w.n) {
        throw std::invalid_argument("exl3_v2_linear: bad n_out");
    }
    const std::size_t need = exl3_v2_linear_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_v2_linear: workspace too small");
    }
    const std::size_t xr_bytes =
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k) * 2;
    const std::size_t xr_aligned = (xr_bytes + 255) & ~static_cast<std::size_t>(255);
    auto* xr  = static_cast<std::uint16_t*>(workspace);
    auto* raw = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + xr_aligned);

    const dim3 rot_grid(static_cast<unsigned>(w.k / 128), static_cast<unsigned>(tokens));
    v2_rot_rows_kernel<<<rot_grid, 32, 0, stream>>>(x, w.suh, xr, w.k, tokens);

    const dim3 dense_grid(static_cast<unsigned>(n_calc / 16),
                          static_cast<unsigned>((tokens + kTokBlock - 1) / kTokBlock));
#define QWR_V2_DENSE_CASE(B)                                                              \
    case B:                                                                               \
        v2_dense_kernel<B><<<dense_grid, kV2Threads, 0, stream>>>(                        \
            xr, w.trellis, w.k, w.n, n_calc, tokens, raw);                                \
        break
    switch (w.k_bits) {
        QWR_V2_DENSE_CASE(4);
        QWR_V2_DENSE_CASE(5);
        QWR_V2_DENSE_CASE(6);
    default:
        throw std::invalid_argument("exl3_v2_linear: only 4/5/6-bit mul1 dense tensors are "
                                    "implemented");
    }
#undef QWR_V2_DENSE_CASE

    const dim3 out_grid(static_cast<unsigned>(n_calc / 128), static_cast<unsigned>(tokens));
    v2_out_had_kernel<<<out_grid, 32, 0, stream>>>(raw, w.svh, w.n, tokens, ep);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_v2_linear: launch failed");
    }
}

}  // namespace qwr::kernels
