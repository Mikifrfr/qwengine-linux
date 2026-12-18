// Host dispatch and the prefill WMMA GEMM for the dense projections.
//
// Path selection (linear.h): T=1 dp4a GEMV, T=2..8 decode-once batched GEMV, T>=9 dequantize to
// BF16 tiles + 16x16x16 WMMA with FP32 accumulate. StoreF32 writes the accumulator tile straight
// to the caller's logits buffer; every other epilogue is applied by apply_epilogue_kernel over a
// raw FP32 tile in the workspace.
//
// T <= 8 first quantizes every activation row to Q8_1 (`quantize_activations_q8_1`, one launch),
// then runs a dp4a GEMV over those blocks: the T=1 kernel walks one row per warp, the T=2..8
// kernel decodes each weight chunk once and dots it against all token rows. Both are templated on
// the epilogue's unit count so the elementwise case carries only `MaxTokens` accumulators.
#include "kernels/common/ggml_dequant.cuh"
#include "kernels/common/mma_w32.cuh"
#include "kernels/linear/gemv_q.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_output.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using detail::epilogue_units;
using detail::kBatchBlockThreads;
using detail::kBatchWarps;
using detail::kGemvBlockThreads;
using detail::kGemvWarps;

// ---------------------------------------------------------------------------------------------
// Unquantized weights (BF16 / F16 / F32): SIMT dot, warp per row.

// The float GEMV is one warp per row, so with 256 router rows only 256 waves exist and a single
// row's k loop is a chain of dependent 32-strided loads. Hoisting eight iterations' loads before
// their FMAs gives each wave eight requests in flight (the 87 GB/s router GEMV is exactly the
// no-overlap rate); the per-lane accumulation order is still i = lane, lane+32, ... so the result
// is bit-identical. `Ilp = false` keeps the old loop for the QWR_GEMV_FLOAT_ILP=0 control.
template <ggml::GgmlType T, int Warps = kGemvWarps, bool Ilp = true>
__launch_bounds__(Warps * 32) __global__
    void gemv_float_kernel(const void* __restrict__ w, const hip_bfloat16* __restrict__ x,
                           std::int32_t k, std::int32_t n, std::int32_t tokens,
                           LinearEpilogueParams params) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units = n / epilogue_units(params.kind);
    if (row >= units) return;

    const int unit_rows = epilogue_units(params.kind);
    for (int t = 0; t < tokens; ++t) {
        float totals[detail::kMaxUnits];
        for (int g = 0; g < unit_rows; ++g) {
            const int wr = detail::epilogue_weight_row(params.kind, row, units, g);
            const void* row_ptr;
            if constexpr (T == GgmlType::F32) {
                row_ptr = static_cast<const float*>(w) + static_cast<std::int64_t>(wr) * k;
            } else if constexpr (T == GgmlType::BF16) {
                row_ptr = static_cast<const hip_bfloat16*>(w) + static_cast<std::int64_t>(wr) * k;
            } else {
                row_ptr = static_cast<const __half*>(w) + static_cast<std::int64_t>(wr) * k;
            }
            const hip_bfloat16* xt = x + static_cast<std::int64_t>(t) * k;
            float partial            = 0.0f;
            int i                    = lane;
            if constexpr (Ilp) {
                constexpr int kU = 8;
                for (; i + (kU - 1) * 32 < k; i += kU * 32) {
                    float xv[kU];
                    float wv[kU];
#pragma unroll
                    for (int j = 0; j < kU; ++j) xv[j] = bf16_to_float_d(xt[i + j * 32]);
#pragma unroll
                    for (int j = 0; j < kU; ++j) {
                        const int idx = i + j * 32;
                        if constexpr (T == GgmlType::F32) {
                            wv[j] = static_cast<const float*>(row_ptr)[idx];
                        } else if constexpr (T == GgmlType::BF16) {
                            wv[j] = bf16_to_float_d(
                                static_cast<const hip_bfloat16*>(row_ptr)[idx]);
                        } else {
                            wv[j] = __half2float(static_cast<const __half*>(row_ptr)[idx]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < kU; ++j) partial += wv[j] * xv[j];
                }
            }
            for (; i < k; i += 32) {
                const float xv = bf16_to_float_d(xt[i]);
                if constexpr (T == GgmlType::F32) {
                    partial += static_cast<const float*>(row_ptr)[i] * xv;
                } else if constexpr (T == GgmlType::BF16) {
                    partial += bf16_to_float_d(static_cast<const hip_bfloat16*>(row_ptr)[i]) * xv;
                } else {
                    partial += __half2float(static_cast<const __half*>(row_ptr)[i]) * xv;
                }
            }
            totals[g] = warp_sum(partial);
        }
        if (lane != 0) continue;
        detail::apply_units(params, n, row, t, totals, unit_rows);
    }
}

// F16 GEMV for T=1..8 (StoreF32/StoreBf16): uint4 loads (8 halves per lane per request, both
// weight and activation), each weight vector reused across all tokens, and a runtime split-K
// inside the CTA (LDS reduction, no workspace, deterministic) so shapes with few output rows
// (GR down: n=256, k=8192) still fill the GPU instead of running 256 warps total. Summation
// order differs from gemv_float_kernel (contiguous per-lane chunks); F32 accumulation throughout.
template <int Tokens, bool OutBf16, bool GrLo = false>
__launch_bounds__(256) __global__ void gemv_f16_vec_kernel(
    const __half* __restrict__ w, const Bf16* __restrict__ x, std::int32_t k, std::int32_t n,
    std::int32_t out_ld, void* __restrict__ out, std::int32_t split,
    Bf16* __restrict__ out_bf16 = nullptr) {
    constexpr int kWarps = 8;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int slice      = warp % split;
    const int row_local  = warp / split;
    const int rows_block = kWarps / split;
    const int row        = static_cast<int>(blockIdx.x) * rows_block + row_local;
    const int seg        = ((k + split * 256 - 1) / (split * 256)) * 256;
    const int start      = slice * seg;
    const int end        = min(k, start + seg);
    const int crow       = row < n ? row : n - 1;
    const __half* wrow   = w + static_cast<std::int64_t>(crow) * k;

    float partial[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) partial[t] = 0.0f;

    auto dot8 = [&](int idx) {
        const uint4 wv4 = *reinterpret_cast<const uint4*>(wrow + idx);
        const std::uint32_t ww[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ww[j]));
            wf[2 * j]      = f.x;
            wf[2 * j + 1]  = f.y;
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4 xv4 = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(t) * k + idx);
            const std::uint32_t xx[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f   = bf16x2_bits_to_float2(xx[j]);
                partial[t]       = fmaf(wf[2 * j], f.x, partial[t]);
                partial[t]       = fmaf(wf[2 * j + 1], f.y, partial[t]);
            }
        }
    };

    int i = start + lane * 8;
    for (; i + 264 <= end; i += 512) {
        dot8(i);
        dot8(i + 256);
    }
    for (; i + 8 <= end; i += 256) dot8(i);
    for (; i < end; i += 8) {
        const int cnt = min(8, end - i);
        float wf[8];
        for (int j = 0; j < cnt; ++j) wf[j] = __half2float(wrow[i + j]);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* xt = x + static_cast<std::int64_t>(t) * k;
            for (int j = 0; j < cnt; ++j)
                partial[t] = fmaf(wf[j], bf16_to_float_d(xt[i + j]), partial[t]);
        }
    }

    float total[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) total[t] = warp_sum(partial[t]);

    auto store_one = [&](int t, float v) {
        if constexpr (GrLo) {
            const float vv = v * 0.25f;
            const float y  = vv / (1.0f + __expf(-vv));
            const std::int64_t at = static_cast<std::int64_t>(t) * out_ld + row;
            static_cast<float*>(out)[at]  = y;
            out_bf16[at]                  = hip_bfloat16(y);
        } else if constexpr (OutBf16) {
            static_cast<Bf16*>(out)[static_cast<std::int64_t>(t) * out_ld + row] =
                bf16_from_float(v);
        } else {
            static_cast<float*>(out)[static_cast<std::int64_t>(t) * out_ld + row] = v;
        }
    };

    if (split == 1) {
        if (lane == 0 && row < n) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) store_one(t, total[t]);
        }
    } else {
        __shared__ float sred[8][8][Tokens];
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) sred[slice][row_local][t] = total[t];
        }
        __syncthreads();
        if (slice == 0 && lane == 0 && row < n) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float s = total[t];
                for (int sl = 1; sl < split; ++sl) s += sred[sl][row_local][t];
                store_one(t, s);
            }
        }
    }
}

// Fused GR up projection + GrMix for the dense-f16 low-rank pair (k = 256, n = 4 * 2048).
// One warp owns one output dimension d of the 2048-wide mixed output and computes all four stream
// dots for every token from one weight sweep (the four stream rows are loaded once and reused
// across tokens); a block stages lo[T][256] in LDS for its eight warps. The per-lane fmaf order,
// warp_sum tree and the s=0..3 GrMix expression are identical to gemv_f16_vec_kernel +
// gr_mix_to_bf16, so mix_out is bit-identical.
template <int Tokens>
__launch_bounds__(256) __global__ void gr_up_mix_f16_kernel(
    const __half* __restrict__ w, const Bf16* __restrict__ lo, const float* __restrict__ xn,
    Bf16* __restrict__ mix_out, std::int32_t out_ld) {
    constexpr int kK = 256, kHid = 2048, kWidth = 8192, kStreams = 4;
    __shared__ __align__(16) Bf16 sLo[Tokens][kK];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < Tokens * kK; i += 256) {
        const int t = i / kK;
        const int k = i % kK;
        sLo[t][k] = lo[static_cast<std::int64_t>(t) * kK + k];
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d    = static_cast<int>(blockIdx.x) * 8 + warp;
    if (d >= kHid) return;
    const int k0 = lane * 8;
    float xf[Tokens][8];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const uint4 xv = *reinterpret_cast<const uint4*>(&sLo[t][k0]);
        const std::uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = bf16x2_bits_to_float2(xx[j]);
            xf[t][2 * j] = f.x;
            xf[t][2 * j + 1] = f.y;
        }
    }
    float wf[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const __half* wrow =
            w + static_cast<std::int64_t>(s * kHid + d) * kK + k0;
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow);
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ww[j]));
            wf[s][2 * j] = f.x;
            wf[s][2 * j + 1] = f.y;
        }
    }
    float gate[Tokens][kStreams];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(wf[s][j], xf[t][j], acc);
            gate[t][s] = warp_sum(acc);
        }
    }
    if (lane != 0) return;
    const int ld = out_ld > 0 ? out_ld : kHid;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float m = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            m += (1.0f / (1.0f + __expf(-gate[t][s]))) *
                 xn[static_cast<std::int64_t>(t) * kWidth + s * kHid + d];
        }
        static_cast<Bf16*>(mix_out)[static_cast<std::int64_t>(t) * ld + d] =
            bf16_from_float(0.25f * m);
    }
}

// ---------------------------------------------------------------------------------------------
// T=1 router GEMV with wide requests and an exact summation order (QWR_ROUTER_WIDE /
// QWR_ROUTER_BF16). The f32 router ran one warp per row and issued 8 x 128 B weight loads plus
// 8 x 64 B activation loads per 1 KB of progress, then drained to vmcnt(0) eight times: it was
// request-latency bound (A7: 843 cycles per 128 B request, 87 GB/s), not bandwidth bound. Here a
// lane fetches 16 B of one row (float4 for F32, 8 BF16 for BF16), the warp transposes the 512 B
// groups through four per-warp LDS slots, and lane j still accumulates elements j, j+32, j+64, ...
// in that order. The load pattern is therefore 512 B per instruction and 64 -> 16 requests per row
// (F32) or 64 -> 8 (BF16), while the summation tree is unchanged, so the logits are bit-identical
// to gemv_float_kernel. The BF16->F32 widening is exact (the checkpoint tensor is BF16), so the
// bf16-weight variant is bit-identical too.
template <ggml::GgmlType T, int Warps = kGemvWarps, int Batch = 4>
__launch_bounds__(Warps * 32) __global__ void gemv_float_wide_kernel(
    const void* __restrict__ w, const Bf16* __restrict__ x, std::int32_t k, std::int32_t n,
    float* __restrict__ out) {
    static_assert(T == GgmlType::F32 || T == GgmlType::BF16);
    constexpr int kPerLane = (T == GgmlType::F32) ? 4 : 8;  // 16 B of weights per lane
    constexpr int kGroup   = 32 * kPerLane;                // 128 F32 / 256 BF16 elements
    constexpr int kRound   = Batch * kGroup;
    // uint4 for both types: a float4 aggregate batch spilled to scratch on the F32 instantiation,
    // the raw 16 B vector stays in VGPRs (F32 rows are a bit copy into the float slot).
    using Vec = uint4;

    extern __shared__ float smem[];
    float* sx = smem;                 // [k] activation row, BF16 widened once per CTA
    float* sw = smem + k;             // [Warps][Batch][kGroup] transposed weight groups

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Stage the single activation row once per CTA (8 BF16 per thread per pass). The tail keeps a
    // k that is not a whole multiple of the CTA width correct.
    for (int base = 0; base < k; base += (Warps * 32) * 8) {
        const int i = base + tid * 8;
        if (i + 8 <= k) {
            const uint4 raw  = *reinterpret_cast<const uint4*>(x + i);
            const float2 a0  = bf16x2_bits_to_float2(raw.x);
            const float2 a1  = bf16x2_bits_to_float2(raw.y);
            const float2 a2  = bf16x2_bits_to_float2(raw.z);
            const float2 a3  = bf16x2_bits_to_float2(raw.w);
            *reinterpret_cast<float4*>(sx + i) = make_float4(a0.x, a0.y, a1.x, a1.y);
            *reinterpret_cast<float4*>(sx + i + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
        } else {
            for (int j = 0; i + j < k; ++j) sx[i + j] = bf16_to_float_d(x[i + j]);
        }
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * Warps + warp;
    if (row >= n) return;
    const float* row_f = static_cast<const float*>(w) + static_cast<std::int64_t>(row) * k;
    const Bf16* row_b  = reinterpret_cast<const Bf16*>(w) + static_cast<std::int64_t>(row) * k;
    float* slot        = sw + warp * (Batch * kGroup);
    float partial      = 0.0f;

    for (int base = 0; base < k; base += kRound) {
        // One 512 B load per group and lane, staged straight into the warp's transpose slots so no
        // vector needs to stay live across the fence.
#pragma unroll
        for (int g = 0; g < Batch; ++g) {
            const int at = base + g * kGroup + kPerLane * lane;
            if constexpr (T == GgmlType::F32) {
                *reinterpret_cast<Vec*>(slot + g * kGroup + kPerLane * lane) =
                    *reinterpret_cast<const Vec*>(row_f + at);
            } else {
                const Vec raw = *reinterpret_cast<const Vec*>(row_b + at);
                const float2 y0 = bf16x2_bits_to_float2(raw.x);
                const float2 y1 = bf16x2_bits_to_float2(raw.y);
                const float2 y2 = bf16x2_bits_to_float2(raw.z);
                const float2 y3 = bf16x2_bits_to_float2(raw.w);
                *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane) =
                    make_float4(y0.x, y0.y, y1.x, y1.y);
                *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane + 4) =
                    make_float4(y2.x, y2.y, y3.x, y3.y);
            }
        }
        __syncwarp();
#pragma unroll
        for (int g = 0; g < Batch; ++g) {
#pragma unroll
            for (int t = 0; t < kPerLane; ++t) {
                const int idx = base + g * kGroup + lane + 32 * t;
                partial += slot[g * kGroup + lane + 32 * t] * sx[idx];
            }
        }
        // WAR fence: the next round reuses this warp's slots.
        __syncwarp();
    }

    partial = warp_sum(partial);
    if (lane == 0) out[row] = partial;
}

// Weight-streaming batched wide GEMV for T = 2..4 (QWR_SUP2_FLOAT_BATCH=1, default OFF).
// Covers all 40 MoE routers (F32 or BF16) and all 30 GDN `ab` projections on verify steps:
// loads each weight row ONCE in 512 B uint4 bursts instead of T separate scalar passes, keeping
// the exact lane-strided summation order and warp_sum tree of gemv_float_kernel (0/96 bit-exact).
template <ggml::GgmlType T, int Tokens, int Warps = kGemvWarps,
          int Batch = (T == GgmlType::F32 ? 2 : 1)>
__launch_bounds__(Warps * 32) __global__ void gemv_float_wide_batch_kernel(
    const void* __restrict__ w, const Bf16* __restrict__ x, std::int32_t k, std::int32_t n,
    float* __restrict__ out, std::int32_t out_ld,
    const float* __restrict__ gate_w = nullptr, float* __restrict__ gate_out = nullptr) {
    static_assert(T == GgmlType::F32 || T == GgmlType::BF16);
    static_assert(Tokens >= 2 && Tokens <= 6);
    constexpr int kPerLane = (T == GgmlType::F32) ? 4 : 8;  // 16 B of weights per lane
    constexpr int kGroup   = 32 * kPerLane;                // 128 F32 / 256 BF16 elements
    constexpr int kRound   = Batch * kGroup;               // 256 elements/round for both types
    using Vec = uint4;

    extern __shared__ float smem[];
    float* sx = smem;                         // [Tokens][k] widened BF16 activations
    float* sw = smem + Tokens * k;            // [Warps][Batch][kGroup] transposed weights

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Stage all Tokens activation rows once per CTA (8 BF16 per thread per pass).
    const int total_x = Tokens * k;
    for (int base = 0; base < total_x; base += (Warps * 32) * 8) {
        const int i = base + tid * 8;
        if (i + 8 <= total_x) {
            const uint4 raw  = *reinterpret_cast<const uint4*>(x + i);
            const float2 a0  = bf16x2_bits_to_float2(raw.x);
            const float2 a1  = bf16x2_bits_to_float2(raw.y);
            const float2 a2  = bf16x2_bits_to_float2(raw.z);
            const float2 a3  = bf16x2_bits_to_float2(raw.w);
            *reinterpret_cast<float4*>(sx + i)     = make_float4(a0.x, a0.y, a1.x, a1.y);
            *reinterpret_cast<float4*>(sx + i + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
        } else {
            for (int j = 0; i + j < total_x; ++j) sx[i + j] = bf16_to_float_d(x[i + j]);
        }
    }
    __syncthreads();

    // QWR_SUP7_ROUTER_GATE: optional extra CTA computes the F32 shared-expert gate dot for all
    // Tokens from the already-staged LDS activations (exact same lane-strided sum as gr_gate_f32).
    if (gate_w != nullptr && static_cast<int>(blockIdx.x) * Warps >= n) {
        if (warp != 0) return;
        float gacc[Tokens];
#pragma unroll
        for (int s = 0; s < Tokens; ++s) gacc[s] = 0.0f;
        for (int i = lane; i < k; i += 32) {
            const float gw = gate_w[i];
#pragma unroll
            for (int s = 0; s < Tokens; ++s) gacc[s] = fmaf(sx[s * k + i], gw, gacc[s]);
        }
#pragma unroll
        for (int s = 0; s < Tokens; ++s) {
            const float sum = warp_sum(gacc[s]);
            if (lane == 0) gate_out[s] = sum;
        }
        return;
    }

    const int row = static_cast<int>(blockIdx.x) * Warps + warp;
    if (row >= n) return;
    const float* row_f = static_cast<const float*>(w) + static_cast<std::int64_t>(row) * k;
    const Bf16* row_b  = reinterpret_cast<const Bf16*>(w) + static_cast<std::int64_t>(row) * k;
    float* slot        = sw + warp * (Batch * kGroup);

    float partial[Tokens];
#pragma unroll
    for (int s = 0; s < Tokens; ++s) partial[s] = 0.0f;

    for (int base = 0; base < k; base += kRound) {
#pragma unroll
        for (int g = 0; g < Batch; ++g) {
            const int at = base + g * kGroup + kPerLane * lane;
            if constexpr (T == GgmlType::F32) {
                *reinterpret_cast<Vec*>(slot + g * kGroup + kPerLane * lane) =
                    *reinterpret_cast<const Vec*>(row_f + at);
            } else {
                const Vec raw = *reinterpret_cast<const Vec*>(row_b + at);
                const float2 y0 = bf16x2_bits_to_float2(raw.x);
                const float2 y1 = bf16x2_bits_to_float2(raw.y);
                const float2 y2 = bf16x2_bits_to_float2(raw.z);
                const float2 y3 = bf16x2_bits_to_float2(raw.w);
                *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane) =
                    make_float4(y0.x, y0.y, y1.x, y1.y);
                *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane + 4) =
                    make_float4(y2.x, y2.y, y3.x, y3.y);
            }
        }
        __syncwarp();
#pragma unroll
        for (int g = 0; g < Batch; ++g) {
#pragma unroll
            for (int t = 0; t < kPerLane; ++t) {
                const int idx = base + g * kGroup + lane + 32 * t;
                const float wv = slot[g * kGroup + lane + 32 * t];
#pragma unroll
                for (int s = 0; s < Tokens; ++s) {
                    partial[s] += wv * sx[s * k + idx];
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        const float sum = warp_sum(partial[s]);
        if (lane == 0) out[static_cast<std::int64_t>(s) * out_ld + row] = sum;
    }
}

// QWR_C14_ROUTER_TOPK_FUSE=1 (default OFF): fused router + shared-expert gate + top-8 softmax
// routing in ONE 65-CTA launch for T = 2..6 (last CTA runs top-8 straight from L2-hot buffers).
__device__ unsigned int g_c14_router_arrive = 0u;

template <ggml::GgmlType T, int Tokens, int Warps = kGemvWarps,
          int Batch = (T == GgmlType::F32 ? 2 : 1)>
__launch_bounds__(Warps * 32) __global__ void router_gate_topk_batch_kernel(
    const void* __restrict__ w, const Bf16* __restrict__ x, std::int32_t k, std::int32_t n,
    float* __restrict__ out, const float* __restrict__ gate_w, float* __restrict__ gate_out,
    std::int32_t* __restrict__ idx_out, float* __restrict__ wts_out,
    float* __restrict__ sh_gate_out) {
    static_assert(T == GgmlType::F32 || T == GgmlType::BF16);
    static_assert(Tokens >= 2 && Tokens <= 6);
    constexpr int kPerLane = (T == GgmlType::F32) ? 4 : 8;
    constexpr int kGroup   = 32 * kPerLane;
    constexpr int kRound   = Batch * kGroup;
    using Vec = uint4;

    extern __shared__ float smem[];
    float* sx = smem;
    float* sw = smem + Tokens * k;
    __shared__ int s_win;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int total_x = Tokens * k;
    for (int base = 0; base < total_x; base += (Warps * 32) * 8) {
        const int i = base + tid * 8;
        if (i + 8 <= total_x) {
            const uint4 raw  = *reinterpret_cast<const uint4*>(x + i);
            const float2 a0  = bf16x2_bits_to_float2(raw.x);
            const float2 a1  = bf16x2_bits_to_float2(raw.y);
            const float2 a2  = bf16x2_bits_to_float2(raw.z);
            const float2 a3  = bf16x2_bits_to_float2(raw.w);
            *reinterpret_cast<float4*>(sx + i)     = make_float4(a0.x, a0.y, a1.x, a1.y);
            *reinterpret_cast<float4*>(sx + i + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
        } else {
            for (int j = 0; i + j < total_x; ++j) sx[i + j] = bf16_to_float_d(x[i + j]);
        }
    }
    __syncthreads();

    if (static_cast<int>(blockIdx.x) * Warps >= n) {
        if (warp == 0) {
            float gacc[Tokens];
#pragma unroll
            for (int s = 0; s < Tokens; ++s) gacc[s] = 0.0f;
            for (int i = lane; i < k; i += 32) {
                const float gw = gate_w[i];
#pragma unroll
                for (int s = 0; s < Tokens; ++s) gacc[s] = fmaf(sx[s * k + i], gw, gacc[s]);
            }
#pragma unroll
            for (int s = 0; s < Tokens; ++s) {
                const float sum = warp_sum(gacc[s]);
                if (lane == 0) gate_out[s] = sum;
            }
        }
    } else {
        const int row = static_cast<int>(blockIdx.x) * Warps + warp;
        if (row < n) {
            const float* row_f = static_cast<const float*>(w) + static_cast<std::int64_t>(row) * k;
            const Bf16* row_b  = reinterpret_cast<const Bf16*>(w) + static_cast<std::int64_t>(row) * k;
            float* slot        = sw + warp * (Batch * kGroup);

            float partial[Tokens];
#pragma unroll
            for (int s = 0; s < Tokens; ++s) partial[s] = 0.0f;

            for (int base = 0; base < k; base += kRound) {
#pragma unroll
                for (int g = 0; g < Batch; ++g) {
                    const int at = base + g * kGroup + kPerLane * lane;
                    if constexpr (T == GgmlType::F32) {
                        *reinterpret_cast<Vec*>(slot + g * kGroup + kPerLane * lane) =
                            *reinterpret_cast<const Vec*>(row_f + at);
                    } else {
                        const Vec raw = *reinterpret_cast<const Vec*>(row_b + at);
                        const float2 y0 = bf16x2_bits_to_float2(raw.x);
                        const float2 y1 = bf16x2_bits_to_float2(raw.y);
                        const float2 y2 = bf16x2_bits_to_float2(raw.z);
                        const float2 y3 = bf16x2_bits_to_float2(raw.w);
                        *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane) =
                            make_float4(y0.x, y0.y, y1.x, y1.y);
                        *reinterpret_cast<float4*>(slot + g * kGroup + kPerLane * lane + 4) =
                            make_float4(y2.x, y2.y, y3.x, y3.y);
                    }
                }
                __syncwarp();
#pragma unroll
                for (int g = 0; g < Batch; ++g) {
#pragma unroll
                    for (int t = 0; t < kPerLane; ++t) {
                        const int idx = base + g * kGroup + lane + 32 * t;
                        const float wv = slot[g * kGroup + lane + 32 * t];
#pragma unroll
                        for (int s = 0; s < Tokens; ++s) {
                            partial[s] += wv * sx[s * k + idx];
                        }
                    }
                }
                __syncwarp();
            }

#pragma unroll
            for (int s = 0; s < Tokens; ++s) {
                const float sum = warp_sum(partial[s]);
                if (lane == 0) out[static_cast<std::int64_t>(s) * n + row] = sum;
            }
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
        const unsigned last = gridDim.x - 1u;
        s_win = (atomicInc(&g_c14_router_arrive, last) == last) ? 1 : 0;
    }
    __syncthreads();
    if (!s_win) return;
    __threadfence();

    // Last-arriving CTA: exact moe_prefill_topk_kernel math (softmax + top-8 + sigmoid) from L2.
    for (int t = warp; t < Tokens; t += Warps) {
        const volatile float* row = out + static_cast<std::int64_t>(t) * 256;
        float v[8];
        float vmax = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = row[lane + 32 * i];
            vmax = fmaxf(vmax, v[i]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor(vmax, o));

        float p[8];
        float psum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = expf(v[i] - vmax);
            psum += p[i];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) psum += __shfl_xor(psum, o);
        const float inv_sum = 1.0f / psum;

        float prob[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) prob[i] = p[i] * inv_sum;

        int sel_e[8];
        float sel_w[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            float best = -INFINITY;
            int best_id = 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int id = lane + 32 * i;
                if (prob[i] > best || (prob[i] == best && id < best_id)) {
                    best = prob[i];
                    best_id = id;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor(best, o);
                const int oi   = __shfl_xor(best_id, o);
                if (ob > best || (ob == best && oi < best_id)) {
                    best = ob;
                    best_id = oi;
                }
            }
            sel_e[kk] = best_id;
            sel_w[kk] = best;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + 32 * i == best_id) prob[i] = -INFINITY;
            }
        }
        if (lane == 0) {
            float wsum = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) wsum += sel_w[kk];
            const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                idx_out[t * 8 + kk] = sel_e[kk];
                wts_out[t * 8 + kk] = sel_w[kk] * inv_w;
            }
            const volatile float* gp = gate_out;
            const float gv           = gp[t];
            sh_gate_out[t]           = 1.0f / (1.0f + expf(-gv));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill: dequantize-to-BF16 tiles + 16x16x16 WMMA, FP32 accumulate.

inline constexpr int kPrefillWarps = 4;
inline constexpr int kPrefillKStep = 64;   // K values staged per iteration
inline constexpr int kPrefillThreads = kPrefillWarps * 32;

static_assert(kPrefillThreads <= 1024);
static_assert(kPrefillWarps * 16 * kPrefillKStep * 2 * 2 < 64 * 1024,
              "prefill LDS staging must stay under the 64 KB workgroup budget");

template <ggml::GgmlType T>
__launch_bounds__(kPrefillThreads) __global__
    void gemm_q_wmma_kernel(const std::uint8_t* __restrict__ w,
                            const hip_bfloat16* __restrict__ x, std::int32_t k, std::int32_t n,
                            std::int32_t tokens, std::uint32_t row_bytes,
                            float* __restrict__ raw) {
    __shared__ hip_bfloat16 sA[kPrefillWarps][16][kPrefillKStep];
    __shared__ hip_bfloat16 sB[kPrefillWarps][16][kPrefillKStep];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    const int row_tiles = (n + 15) / 16;
    const int tok_tiles = (tokens + 15) / 16;
    const int row_tile  = static_cast<int>(blockIdx.x) * kPrefillWarps + warp;
    const int tok_tile  = static_cast<int>(blockIdx.y);

    const bool active = row_tile < row_tiles && tok_tile < tok_tiles;
    const int row0    = (active ? row_tile : 0) * 16;
    const int tok0    = (active ? tok_tile : 0) * 16;

    constexpr ggml::Traits<T> tr;
    wmma::FragmentC acc{};

    for (int k0 = 0; k0 < k; k0 += kPrefillKStep) {
        // A tile: 16 rows x 64 K values, 2 chunks of 32 per lane.
        {
            const int row    = lane & 15;
            const int half   = lane >> 4;  // 0 or 1
            const int wr     = row0 + row;
            const int base_c = (k0 + half * 32) / 32;
            const int blk    = base_c / tr.kChunksPerBlock;
            const int ch     = base_c % tr.kChunksPerBlock;
            float y[32];
            if (wr < n) {
                ggml::dequant_chunk<T>(w + static_cast<std::int64_t>(wr) * row_bytes +
                                           static_cast<std::int64_t>(blk) * tr.kBytesPerBlock,
                                       ch, y);
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) y[j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                sA[warp][row][half * 32 + j] = bf16_from_float(y[j]);
            }
        }
        // B tile: 16 tokens x 64 K values (RDNA3 WMMA takes B as [N=16][K=16] row-major).
        for (int idx = lane; idx < 16 * kPrefillKStep; idx += 32) {
            const int nn = idx / kPrefillKStep;
            const int kk = idx % kPrefillKStep;
            const int t  = tok0 + nn;
            sB[warp][nn][kk] =
                t < tokens ? x[static_cast<std::int64_t>(t) * k + k0 + kk] : bf16_from_float(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kPrefillKStep; kk += 16) {
            wmma::FragmentAB<hip_bfloat16> a;
            wmma::FragmentAB<hip_bfloat16> b;
            wmma::load_ldmatrix(a, &sA[warp][0][kk], kPrefillKStep);
            wmma::load_ldmatrix(b, &sB[warp][0][kk], kPrefillKStep);
            wmma::mma_f32(acc, a, b);
        }
        __syncthreads();
    }

    if (!active) return;

    const int col_base = tok0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int row = row0 + wmma::c_col(l, lane);
        const int col = col_base + wmma::c_row(lane);
        if (row < n && col < tokens) {
            raw[static_cast<std::int64_t>(col) * n + row] = acc.x[l];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill for unquantized weights (F32/F16/BF16), StoreF32 only: same 16x16 WMMA tiling as the
// quantized prefill. The generic float path is a warp-per-row SIMT dot that is fine at T<=8 but
// 30-80x slower than the tensor cores at T=512 (the router alone cost 4-8 ms/layer).
template <ggml::GgmlType T, bool OutBf16 = false>
__launch_bounds__(kPrefillThreads) __global__
    void gemm_float_wmma_kernel(const void* __restrict__ w, const hip_bfloat16* __restrict__ x,
                                std::int32_t k, std::int32_t n, std::int32_t tokens,
                                void* __restrict__ out) {
    __shared__ __half sA[kPrefillWarps][16][kPrefillKStep];
    __shared__ __half sAlo[kPrefillWarps][16][kPrefillKStep];
    __shared__ __half sB[kPrefillWarps][16][kPrefillKStep];
    constexpr bool kSplit = (T == GgmlType::F32);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kPrefillWarps + warp) * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * 16;

    const bool active = row0 < n && tok0 < tokens;
    wmma::FragmentC acc{};

    const bool vec_a = (reinterpret_cast<std::uintptr_t>(w) & 15u) == 0;
    for (int k0 = 0; k0 < k; k0 += kPrefillKStep) {
        if constexpr (T == GgmlType::F16) {
            // Lane owns row (lane&15) and the half*32..+31 chunk: four uint4s straight from
            // global to LDS (bit-identical to the scalar load + float2half roundtrip below).
            if (vec_a) {
                const int row  = lane & 15;
                const int half = lane >> 4;
                const int wr   = row0 + row;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint4 h = make_uint4(0, 0, 0, 0);
                    if (wr < n) {
                        h = *reinterpret_cast<const uint4*>(
                            static_cast<const __half*>(w) +
                            static_cast<std::int64_t>(wr) * k + k0 + half * 32 + u * 8);
                    }
                    *reinterpret_cast<uint4*>(&sA[warp][row][half * 32 + u * 8]) = h;
                }
            } else {
                const int row  = lane & 15;
                const int half = lane >> 4;
                const int wr   = row0 + row;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int kk = k0 + half * 32 + j;
                    sA[warp][row][half * 32 + j] =
                        wr < n ? static_cast<const __half*>(w)[static_cast<std::int64_t>(wr) * k + kk]
                               : __float2half_rn(0.0f);
                }
            }
        } else {
            const int row  = lane & 15;
            const int half = lane >> 4;
            const int wr   = row0 + row;
            float y[32];
            if (wr < n) {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int kk = k0 + half * 32 + j;
                    if constexpr (T == GgmlType::F32) {
                        y[j] = static_cast<const float*>(w)[static_cast<std::int64_t>(wr) * k + kk];
                    } else if constexpr (T == GgmlType::BF16) {
                        y[j] = bf16_to_float_d(
                            static_cast<const hip_bfloat16*>(w)[static_cast<std::int64_t>(wr) * k + kk]);
                    } else {
                        y[j] = __half2float(
                            static_cast<const __half*>(w)[static_cast<std::int64_t>(wr) * k + kk]);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) y[j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const __half hi = __float2half_rn(y[j]);
                sA[warp][row][half * 32 + j] = hi;
                if constexpr (kSplit) {
                    sAlo[warp][row][half * 32 + j] =
                        __float2half_rn(y[j] - __half2float(hi));
                }
            }
        }
        for (int idx = lane; idx < 16 * kPrefillKStep; idx += 32) {
            const int nn = idx / kPrefillKStep;
            const int kk = idx % kPrefillKStep;
            const int t  = tok0 + nn;
            sB[warp][nn][kk] =
                t < tokens ? __float2half_rn(bf16_to_float_d(x[static_cast<std::int64_t>(t) * k + k0 + kk]))
                           : __float2half_rn(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kPrefillKStep; kk += 16) {
            wmma::FragmentAB<_Float16> a;
            wmma::FragmentAB<_Float16> b;
            wmma::load_ldmatrix(a, reinterpret_cast<const _Float16*>(&sA[warp][0][kk]), kPrefillKStep);
            wmma::load_ldmatrix(b, reinterpret_cast<const _Float16*>(&sB[warp][0][kk]), kPrefillKStep);
            wmma::mma_f32(acc, a, b);
            if constexpr (kSplit) {
                wmma::FragmentAB<_Float16> alo;
                wmma::load_ldmatrix(alo, reinterpret_cast<const _Float16*>(&sAlo[warp][0][kk]),
                                    kPrefillKStep);
                wmma::mma_f32(acc, alo, b);
            }
        }
        __syncthreads();
    }

    if (!active) return;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int row = row0 + wmma::c_col(l, lane);
        const int col = tok0 + wmma::c_row(lane);
        if (row < n && col < tokens) {
            if constexpr (OutBf16) {
                static_cast<hip_bfloat16*>(out)[static_cast<std::int64_t>(col) * n + row] =
                    bf16_from_float(acc.x[l]);
            } else {
                static_cast<float*>(out)[static_cast<std::int64_t>(col) * n + row] = acc.x[l];
            }
        }
    }
}

// F16 weight-stationary prefill GEMM (StoreF32, e.g. the v2 GR low-rank pair).
// One CTA owns 64 output rows x (16*TokTiles) tokens. Weights are staged once per k step and
// reused across all token tiles in the CTA, and activations are shared by all four warps.
// Numerics are identical to gemm_float_wmma_kernel<T=F16>: F16 weights copied bit-exactly,
// BF16 activations rounded to F16 with __float2half_rn, and the same k-ascending 16-wide WMMA
// accumulation per output element.
template <int TokTiles>
__launch_bounds__(128) __global__ void gemm_f16_ws_kernel(
    const __half* __restrict__ w, const hip_bfloat16* __restrict__ x, std::int32_t k,
    std::int32_t n, std::int32_t tokens, float* __restrict__ out, std::int32_t out_ld) {
    constexpr int kRows    = 64;
    constexpr int kStride  = kPrefillKStep + 8;  // 72 halves, 16-B aligned
    constexpr int kTokRows = TokTiles * 16;
    __shared__ __align__(16) __half sW[kRows][kStride];
    __shared__ __align__(16) __half sX[kTokRows][kStride];

    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int row0  = static_cast<int>(blockIdx.x) * kRows;
    const int tok0  = static_cast<int>(blockIdx.y) * kTokRows;
    const int ld    = out_ld > 0 ? out_ld : n;

    wmma::FragmentC acc[TokTiles];
#pragma unroll
    for (int nt = 0; nt < TokTiles; ++nt) acc[nt] = wmma::FragmentC{};

    for (int k0 = 0; k0 < k; k0 += kPrefillKStep) {
        // Coalesced 16-byte weight loads: 8 uint4 chunks per row, linear over [row][chunk].
        constexpr int kChunks = kPrefillKStep / 8;
#pragma unroll
        for (int it = 0; it < (kRows * kChunks) / 128; ++it) {
            const int idx = tid + it * 128;
            const int r   = idx / kChunks;
            const int c   = (idx % kChunks) * 8;
            const int wr  = row0 + r;
            uint4 v       = make_uint4(0, 0, 0, 0);
            if (wr < n) {
                v = *reinterpret_cast<const uint4*>(
                    w + static_cast<std::int64_t>(wr) * k + k0 + c);
            }
            *reinterpret_cast<uint4*>(&sW[r][c]) = v;
        }
        // Activation stage: BF16 -> F16 with the same per-element rounding as the scalar path.
        constexpr int kXChunks = kPrefillKStep / 8;
#pragma unroll
        for (int it = 0; it < (kTokRows * kXChunks) / 128; ++it) {
            const int idx = tid + it * 128;
            const int r   = idx / kXChunks;
            const int c   = (idx % kXChunks) * 8;
            const int tr  = tok0 + r;
            __half h[8]   = {__float2half_rn(0.0f), __float2half_rn(0.0f),
                             __float2half_rn(0.0f), __float2half_rn(0.0f),
                             __float2half_rn(0.0f), __float2half_rn(0.0f),
                             __float2half_rn(0.0f), __float2half_rn(0.0f)};
            if (tr < tokens) {
                const uint4 raw = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(tr) * k + k0 + c);
                const std::uint32_t ww[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = bf16x2_bits_to_float2(ww[j]);
                    h[2 * j]       = __float2half_rn(f.x);
                    h[2 * j + 1]   = __float2half_rn(f.y);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) sX[r][c + j] = h[j];
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kPrefillKStep; kk += 16) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sW[warp * 16][kk]),
                                kStride);
#pragma unroll
            for (int nt = 0; nt < TokTiles; ++nt) {
                wmma::FragmentAB<_Float16> fb;
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sX[nt * 16][kk]),
                                    kStride);
                wmma::mma_f32(acc[nt], fa, fb);
            }
        }
        __syncthreads();
    }

    const int row_base = row0 + warp * 16;
#pragma unroll
    for (int nt = 0; nt < TokTiles; ++nt) {
        const int tok_base = tok0 + nt * 16;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row = row_base + wmma::c_col(l, lane);
            const int tok = tok_base + wmma::c_row(lane);
            if (row < n && tok < tokens) {
                out[static_cast<std::int64_t>(tok) * ld + row] = acc[nt].x[l];
            }
        }
    }
}

// QWR_F16_WS_OPT=1 (default ON; =0 restores the 128-thread single-buffer kernel above):
// prefetched K=64 panel F16 prefill GEMM for the GR low-rank pair. Three exact changes:
//   * RowWarps=8 on the wide up projection (n > 512): one CTA owns 128 output rows instead of
//     64, so each activation panel is staged once and reused across 128 rows (halving the
//     activation loads and BF16->F16 conversions); 256 threads keep the same output work per
//     warp and 27 KiB LDS still fits two CTAs per CU.
//   * TokGroups=2 on the skinny down projection (n <= 512, 64 CTAs at T=512 and only 16 at
//     T=97): each CTA doubles to 8 waves, the second group of four warps owning the other
//     16-token tile, so the two token tiles run concurrently instead of serially in every warp
//     while the shared weight panel is still staged once per CTA.
//   * Every panel is loaded into registers one K=64 step ahead of the WMMA that consumes the
//     current panel, hiding the global load latency across the 128-iteration down K loop (and
//     the four-panel up loop). The BF16->F16 rounding and store stay after the barrier, and the
//     accumulation order per output element is unchanged, so the result is bit-identical.
template <int RowWarps, int TokGroups, int TokTiles>
__launch_bounds__(RowWarps * TokGroups * 32) __global__ void gemm_f16_ws_opt_kernel(
    const __half* __restrict__ w, const hip_bfloat16* __restrict__ x, std::int32_t k,
    std::int32_t n, std::int32_t tokens, float* __restrict__ out, std::int32_t out_ld) {
    constexpr int kThreads = RowWarps * TokGroups * 32;
    constexpr int kRows    = RowWarps * 16;
    constexpr int kTokRows = TokGroups * TokTiles * 16;
    constexpr int kStride  = kPrefillKStep + 8;
    constexpr int kChunks  = kPrefillKStep / 8;
    constexpr int kWLoads  = (kRows * kChunks) / kThreads;
    constexpr int kXLoads  = (kTokRows * kChunks) / kThreads;
    static_assert((kRows * kChunks) % kThreads == 0);
    static_assert((kTokRows * kChunks) % kThreads == 0);
    __shared__ __align__(16) __half sW[kRows][kStride];
    __shared__ __align__(16) __half sX[kTokRows][kStride];

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int row_warp = warp % RowWarps;
    const int tok_grp  = warp / RowWarps;
    const int blk_row0 = static_cast<int>(blockIdx.x) * kRows;
    const int tok0     = static_cast<int>(blockIdx.y) * kTokRows;
    const int ld       = out_ld > 0 ? out_ld : n;

    wmma::FragmentC acc[TokTiles];
#pragma unroll
    for (int nt = 0; nt < TokTiles; ++nt) acc[nt] = wmma::FragmentC{};

    uint4 wbuf[kWLoads];
    uint4 xbuf[kXLoads];

    auto issue_panel = [&](int k0) {
#pragma unroll
        for (int it = 0; it < kWLoads; ++it) {
            const int idx = tid + it * kThreads;
            const int r   = idx / kChunks;
            const int c   = (idx % kChunks) * 8;
            const int wr  = blk_row0 + r;
            wbuf[it]      = make_uint4(0, 0, 0, 0);
            if (wr < n) {
                wbuf[it] = *reinterpret_cast<const uint4*>(
                    w + static_cast<std::int64_t>(wr) * k + k0 + c);
            }
        }
#pragma unroll
        for (int it = 0; it < kXLoads; ++it) {
            const int idx = tid + it * kThreads;
            const int r   = idx / kChunks;
            const int c   = (idx % kChunks) * 8;
            const int tr  = tok0 + r;
            xbuf[it]      = make_uint4(0, 0, 0, 0);
            if (tr < tokens) {
                xbuf[it] = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(tr) * k + k0 + c);
            }
        }
    };
    auto store_panel = [&]() {
#pragma unroll
        for (int it = 0; it < kWLoads; ++it) {
            const int idx = tid + it * kThreads;
            const int r   = idx / kChunks;
            const int c   = (idx % kChunks) * 8;
            *reinterpret_cast<uint4*>(&sW[r][c]) = wbuf[it];
        }
#pragma unroll
        for (int it = 0; it < kXLoads; ++it) {
            const int idx = tid + it * kThreads;
            const int r   = idx / kChunks;
            const int c   = (idx % kChunks) * 8;
            const std::uint32_t ww[4] = {xbuf[it].x, xbuf[it].y, xbuf[it].z, xbuf[it].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf16x2_bits_to_float2(ww[j]);
                *reinterpret_cast<__half2*>(&sX[r][c + 2 * j]) =
                    __floats2half2_rn(f.x, f.y);
            }
        }
    };

    issue_panel(0);
    store_panel();
    __syncthreads();

    for (int k0 = 0; k0 < k; k0 += kPrefillKStep) {
        const bool has_next = (k0 + kPrefillKStep) < k;
        if (has_next) issue_panel(k0 + kPrefillKStep);
#pragma unroll
        for (int kk = 0; kk < kPrefillKStep; kk += 16) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sW[row_warp * 16][kk]),
                                kStride);
#pragma unroll
            for (int nt = 0; nt < TokTiles; ++nt) {
                wmma::FragmentAB<_Float16> fb;
                const int xr = (tok_grp * TokTiles + nt) * 16;
                wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(&sX[xr][kk]), kStride);
                wmma::mma_f32(acc[nt], fa, fb);
            }
        }
        if (!has_next) break;
        __syncthreads();
        store_panel();
        __syncthreads();
    }

    const int row_base = blk_row0 + row_warp * 16;
    const int tok_base = tok0 + tok_grp * TokTiles * 16;
#pragma unroll
    for (int nt = 0; nt < TokTiles; ++nt) {
        const int tok_tile = tok_base + nt * 16;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row = row_base + wmma::c_col(l, lane);
            const int tok = tok_tile + wmma::c_row(lane);
            if (row < n && tok < tokens) {
                out[static_cast<std::int64_t>(tok) * ld + row] = acc[nt].x[l];
            }
        }
    }
}

// QWR_C14_FLOAT_WMMA=1 (default OFF): coalesced uint4 + shared-sB WMMA for BF16/F32 prefill
// projections (40x router = 15.14 ms, 30x GDN ab = 7.72 ms). Loads weights cooperatively with
// 16-byte coalesced vectors, stages the activation tile once per CTA instead of 4x per warp, and
// tiles 32 tokens per CTA when n >= 128 (halving weight traffic while keeping 64 CTAs on router).
template <ggml::GgmlType T, int kTileT, bool OutBf16 = false>
__launch_bounds__(kPrefillThreads) __global__
    void gemm_float_wmma_fast_kernel(const void* __restrict__ w, const hip_bfloat16* __restrict__ x,
                                     std::int32_t k, std::int32_t n, std::int32_t tokens,
                                     void* __restrict__ out) {
    static_assert(kTileT == 16 || kTileT == 32);
    constexpr int kTileM   = kPrefillWarps * 16;  // 64
    constexpr int kStride  = kPrefillKStep + 8;   // 72 halves (144 B, 16-B aligned, bank-conflict free)
    constexpr bool kSplit  = (T == GgmlType::F32);
    __shared__ __align__(16) __half sA[kTileM][kStride];
    __shared__ __align__(16) __half sAlo[kSplit ? kTileM : 1][kSplit ? kStride : 1];
    __shared__ __align__(16) __half sB[kTileT][kStride];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int blk_row0 = static_cast<int>(blockIdx.x) * kTileM;
    const int row0     = blk_row0 + warp * 16;
    const int tok0     = static_cast<int>(blockIdx.y) * kTileT;

    wmma::FragmentC acc[kTileT / 16];
#pragma unroll
    for (int tt = 0; tt < kTileT / 16; ++tt) acc[tt] = wmma::FragmentC{};

    auto pack_h4 = [](float a, float b, float c, float d) -> uint2 {
        __half2 h0 = __floats2half2_rn(a, b);
        __half2 h1 = __floats2half2_rn(c, d);
        uint2 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        return u;
    };

    for (int k0 = 0; k0 < k; k0 += kPrefillKStep) {
        if constexpr (T == GgmlType::BF16) {
            // 64 rows x (64 / 8) uint4s = 512 vecs -> 4 vecs/thread, 100% coalesced.
            constexpr int kVecsPerRow = kPrefillKStep / 8;  // 8
#pragma unroll
            for (int it = 0; it < (kTileM * kVecsPerRow) / kPrefillThreads; ++it) {
                const int idx  = tid + it * kPrefillThreads;
                const int r    = idx / kVecsPerRow;
                const int c8   = (idx % kVecsPerRow) * 8;
                const int wr   = blk_row0 + r;
                uint4 h8       = make_uint4(0, 0, 0, 0);
                if (wr < n) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        static_cast<const hip_bfloat16*>(w) + static_cast<std::int64_t>(wr) * k + k0 + c8);
                    const float2 f0 = bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = bf16x2_bits_to_float2(raw.w);
                    const uint2 lo  = pack_h4(f0.x, f0.y, f1.x, f1.y);
                    const uint2 hi  = pack_h4(f2.x, f2.y, f3.x, f3.y);
                    h8              = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
                *reinterpret_cast<uint4*>(&sA[r][c8]) = h8;
            }
        } else if constexpr (T == GgmlType::F32) {
            // 64 rows x (64 / 4) float4s = 1024 vecs -> 8 vecs/thread, 100% coalesced.
            constexpr int kVecsPerRow = kPrefillKStep / 4;  // 16
#pragma unroll
            for (int it = 0; it < (kTileM * kVecsPerRow) / kPrefillThreads; ++it) {
                const int idx = tid + it * kPrefillThreads;
                const int r   = idx / kVecsPerRow;
                const int c4  = (idx % kVecsPerRow) * 4;
                const int wr  = blk_row0 + r;
                uint2 hi_p    = make_uint2(0, 0);
                uint2 lo_p    = make_uint2(0, 0);
                if (wr < n) {
                    const float4 fv = *reinterpret_cast<const float4*>(
                        static_cast<const float*>(w) + static_cast<std::int64_t>(wr) * k + k0 + c4);
                    const __half h0 = __float2half_rn(fv.x);
                    const __half h1 = __float2half_rn(fv.y);
                    const __half h2 = __float2half_rn(fv.z);
                    const __half h3 = __float2half_rn(fv.w);
                    hi_p = pack_h4(fv.x, fv.y, fv.z, fv.w);
                    lo_p = pack_h4(fv.x - __half2float(h0), fv.y - __half2float(h1),
                                   fv.z - __half2float(h2), fv.w - __half2float(h3));
                }
                *reinterpret_cast<uint2*>(&sA[r][c4])   = hi_p;
                *reinterpret_cast<uint2*>(&sAlo[r][c4]) = lo_p;
            }
        } else {
            constexpr int kVecsPerRow = kPrefillKStep / 8;
#pragma unroll
            for (int it = 0; it < (kTileM * kVecsPerRow) / kPrefillThreads; ++it) {
                const int idx = tid + it * kPrefillThreads;
                const int r   = idx / kVecsPerRow;
                const int c8  = (idx % kVecsPerRow) * 8;
                const int wr  = blk_row0 + r;
                uint4 h8      = make_uint4(0, 0, 0, 0);
                if (wr < n) {
                    h8 = *reinterpret_cast<const uint4*>(
                        static_cast<const __half*>(w) + static_cast<std::int64_t>(wr) * k + k0 + c8);
                }
                *reinterpret_cast<uint4*>(&sA[r][c8]) = h8;
            }
        }
        // Cooperative coalesced load of shared activation tile sB[kTileT][64] (once per CTA!).
        {
            constexpr int kVecsPerRow = kPrefillKStep / 8;  // 8
#pragma unroll
            for (int it = 0; it < (kTileT * kVecsPerRow) / kPrefillThreads; ++it) {
                const int idx = tid + it * kPrefillThreads;
                const int r   = idx / kVecsPerRow;
                const int c8  = (idx % kVecsPerRow) * 8;
                const int tr  = tok0 + r;
                uint4 h8      = make_uint4(0, 0, 0, 0);
                if (tr < tokens) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(tr) * k + k0 + c8);
                    const float2 f0 = bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = bf16x2_bits_to_float2(raw.w);
                    const uint2 lo  = pack_h4(f0.x, f0.y, f1.x, f1.y);
                    const uint2 hi  = pack_h4(f2.x, f2.y, f3.x, f3.y);
                    h8              = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
                *reinterpret_cast<uint4*>(&sB[r][c8]) = h8;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kPrefillKStep; kk += 16) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sA[warp * 16][kk]), kStride);
            wmma::FragmentAB<_Float16> fb[kTileT / 16];
#pragma unroll
            for (int tt = 0; tt < kTileT / 16; ++tt) {
                wmma::load_ldmatrix(fb[tt], reinterpret_cast<const _Float16*>(&sB[tt * 16][kk]),
                                    kStride);
                wmma::mma_f32(acc[tt], fa, fb[tt]);
            }
            if constexpr (kSplit) {
                wmma::FragmentAB<_Float16> falo;
                wmma::load_ldmatrix(falo, reinterpret_cast<const _Float16*>(&sAlo[warp * 16][kk]),
                                    kStride);
#pragma unroll
                for (int tt = 0; tt < kTileT / 16; ++tt) {
                    wmma::mma_f32(acc[tt], falo, fb[tt]);
                }
            }
        }
        __syncthreads();
    }

    if (row0 >= n) return;
#pragma unroll
    for (int tt = 0; tt < kTileT / 16; ++tt) {
        const int col = tok0 + tt * 16 + wmma::c_row(lane);
        if (col >= tokens) continue;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row = row0 + wmma::c_col(l, lane);
            if (row < n) {
                if constexpr (OutBf16) {
                    static_cast<hip_bfloat16*>(out)[static_cast<std::int64_t>(col) * n + row] =
                        bf16_from_float(acc[tt].x[l]);
                } else {
                    static_cast<float*>(out)[static_cast<std::int64_t>(col) * n + row] =
                        acc[tt].x[l];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Launch helpers per weight type

// Q8_1 decode path: one launch quantizes `tokens` activation rows, one launch runs the GEMV.
// UnitRows (the epilogue's row group) and, for T > 1, the token count are compile-time so the
// accumulator array stays in VGPRs and the epilogue never materializes unused units.
template <ggml::GgmlType T, int MaxTokens>
void launch_gemv_q8_1(const std::uint8_t* wbytes, const ggml::block_q8_1* acts, std::int32_t k,
                      std::int32_t n, std::int32_t tokens, std::uint32_t row_bytes,
                      const LinearEpilogueParams& ep, int unit_rows, hipStream_t stream) {
    const int units = n / unit_rows;
    if constexpr (MaxTokens == 1) {
        const unsigned grid = static_cast<unsigned>((units + kGemvWarps - 1) / kGemvWarps);
        switch (unit_rows) {
        case 4:
            detail::gemv_q_kernel<T, 4><<<grid, kGemvBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, row_bytes, ep);
            break;
        case 2:
            detail::gemv_q_kernel<T, 2><<<grid, kGemvBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, row_bytes, ep);
            break;
        default:
            detail::gemv_q_kernel<T, 1><<<grid, kGemvBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, row_bytes, ep);
            break;
        }
    } else {
        const unsigned grid = static_cast<unsigned>((units + kBatchWarps - 1) / kBatchWarps);
        switch (unit_rows) {
        case 4:
            detail::gemv_q_batch_kernel<T, MaxTokens, 4><<<grid, kBatchBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, tokens, row_bytes, ep);
            break;
        case 2:
            detail::gemv_q_batch_kernel<T, MaxTokens, 2><<<grid, kBatchBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, tokens, row_bytes, ep);
            break;
        default:
            detail::gemv_q_batch_kernel<T, MaxTokens, 1><<<grid, kBatchBlockThreads, 0, stream>>>(
                wbytes, acts, k, n, tokens, row_bytes, ep);
            break;
        }
    }
}

template <ggml::GgmlType T>
void launch_quantized(const hip_bfloat16* x, std::int32_t tokens, const QWeight& w,
                      const LinearEpilogueParams& ep, void* workspace, std::size_t workspace_bytes,
                      hipStream_t stream) {
    const auto* wbytes = static_cast<const std::uint8_t*>(w.data);
    if (tokens <= 8) {
        const std::size_t need = q8_1_activation_bytes(tokens, w.k);
        if (workspace == nullptr || workspace_bytes < need) {
            throw std::invalid_argument("linear_q: Q8_1 workspace too small");
        }
        auto* acts = static_cast<ggml::block_q8_1*>(workspace);
        quantize_activations_q8_1(x, tokens, w.k, acts, stream);
        const int unit_rows = epilogue_units(ep.kind);
        if (tokens == 1) {
            launch_gemv_q8_1<T, 1>(wbytes, acts, w.k, w.n, tokens, w.row_bytes, ep, unit_rows,
                                   stream);
        } else {
            launch_gemv_q8_1<T, 8>(wbytes, acts, w.k, w.n, tokens, w.row_bytes, ep, unit_rows,
                                   stream);
        }
        return;
    }

    // Prefill: FP32 tile in the workspace (StoreF32 writes the caller's buffer directly).
    const bool direct = ep.kind == LinearEpilogue::StoreF32;
    float* raw        = direct ? static_cast<float*>(ep.out) : static_cast<float*>(workspace);
    if (!direct) {
        const std::size_t need = static_cast<std::size_t>(tokens) * w.n * sizeof(float);
        if (workspace == nullptr || workspace_bytes < need) {
            throw std::invalid_argument("linear_q: prefill workspace too small");
        }
    }
    if ((w.k % kPrefillKStep) != 0) {
        throw std::invalid_argument("linear_q: prefill requires k % 64 == 0");
    }

    const unsigned gx = static_cast<unsigned>(((w.n + 15) / 16 + kPrefillWarps - 1) / kPrefillWarps);
    const unsigned gy = static_cast<unsigned>((tokens + 15) / 16);
    gemm_q_wmma_kernel<T><<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
        wbytes, x, w.k, w.n, tokens, w.row_bytes, raw);

    if (!direct) {
        const int units = w.n / epilogue_units(ep.kind);
        const std::int64_t total = static_cast<std::int64_t>(units) * tokens;
        const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(
            (total + 255) / 256, 4096));
        detail::apply_epilogue_kernel<256><<<grid, 256, 0, stream>>>(raw, w.n, tokens, ep);
    }
}

void launch_f16_vec(const __half* wp, const Bf16* x, std::int32_t tokens, std::int32_t k,
                    std::int32_t n, std::int32_t ld, void* out, bool out_bf16,
                    std::int32_t split, hipStream_t stream) {
    const unsigned grid = static_cast<unsigned>((n + (8 / split) - 1) / (8 / split));
#define QWR_F16_VEC_LAUNCH(TOK, OB)                                                            \
    gemv_f16_vec_kernel<TOK, OB><<<grid, 256, 0, stream>>>(wp, x, k, n, ld, out, split)
    if (out_bf16) {
        switch (tokens) {
        case 1: QWR_F16_VEC_LAUNCH(1, true); break;
        case 2: QWR_F16_VEC_LAUNCH(2, true); break;
        case 3: QWR_F16_VEC_LAUNCH(3, true); break;
        case 4: QWR_F16_VEC_LAUNCH(4, true); break;
        case 5: QWR_F16_VEC_LAUNCH(5, true); break;
        case 6: QWR_F16_VEC_LAUNCH(6, true); break;
        case 7: QWR_F16_VEC_LAUNCH(7, true); break;
        default: QWR_F16_VEC_LAUNCH(8, true); break;
        }
    } else {
        switch (tokens) {
        case 1: QWR_F16_VEC_LAUNCH(1, false); break;
        case 2: QWR_F16_VEC_LAUNCH(2, false); break;
        case 3: QWR_F16_VEC_LAUNCH(3, false); break;
        case 4: QWR_F16_VEC_LAUNCH(4, false); break;
        case 5: QWR_F16_VEC_LAUNCH(5, false); break;
        case 6: QWR_F16_VEC_LAUNCH(6, false); break;
        case 7: QWR_F16_VEC_LAUNCH(7, false); break;
        default: QWR_F16_VEC_LAUNCH(8, false); break;
        }
    }
#undef QWR_F16_VEC_LAUNCH
}

void launch_f16_gr_down_impl(const __half* wp, const Bf16* x, std::int32_t tokens,
                             std::int32_t k, std::int32_t n, float* lo, Bf16* lo_bf16,
                             std::int32_t ld, hipStream_t stream) {
    std::int32_t split = 1;
    while (split < 8 && std::int64_t(n) * split < 2048 && split * 2 * 256 <= k) split *= 2;
    const unsigned grid = static_cast<unsigned>((n + (8 / split) - 1) / (8 / split));
#define QWR_F16_GR_DN(TOK)                                                                     \
    gemv_f16_vec_kernel<TOK, false, true><<<grid, 256, 0, stream>>>(                           \
        wp, x, k, n, ld, lo, split, lo_bf16)
    switch (tokens) {
    case 1: QWR_F16_GR_DN(1); break;
    case 2: QWR_F16_GR_DN(2); break;
    case 3: QWR_F16_GR_DN(3); break;
    case 4: QWR_F16_GR_DN(4); break;
    case 5: QWR_F16_GR_DN(5); break;
    case 6: QWR_F16_GR_DN(6); break;
    case 7: QWR_F16_GR_DN(7); break;
    default: QWR_F16_GR_DN(8); break;
    }
#undef QWR_F16_GR_DN
}

void launch_f16_gr_up_mix_impl(const __half* wp, const Bf16* lo, const float* xn,
                               std::int32_t tokens, Bf16* mix_out, std::int32_t ld,
                               hipStream_t stream) {
    const unsigned grid = 2048u / 8u;
#define QWR_F16_GR_UP(TOK)                                                                     \
    gr_up_mix_f16_kernel<TOK><<<grid, 256, 0, stream>>>(wp, lo, xn, mix_out, ld)
    switch (tokens) {
    case 1: QWR_F16_GR_UP(1); break;
    case 2: QWR_F16_GR_UP(2); break;
    case 3: QWR_F16_GR_UP(3); break;
    case 4: QWR_F16_GR_UP(4); break;
    case 5: QWR_F16_GR_UP(5); break;
    case 6: QWR_F16_GR_UP(6); break;
    case 7: QWR_F16_GR_UP(7); break;
    default: QWR_F16_GR_UP(8); break;
    }
#undef QWR_F16_GR_UP
}

template <ggml::GgmlType T>
void launch_float(const hip_bfloat16* x, std::int32_t tokens, const QWeight& w,
                  const LinearEpilogueParams& ep, hipStream_t stream) {
    // Fast WMMA stays opt-in via QWR_C14_FLOAT_WMMA=1 (WMMA paths produced wrong logits for
    // F16 PLE in testing). F16 instead takes the token-blocked vectorized GEMV below for
    // T>8: without it, StoreBf16 fell into the per-token GEMV loop, re-reading the whole
    // weight once per token (PLE key ~33 ms at T=512).
    static const int c14_env = [] {
        const char* v = std::getenv("QWR_C14_FLOAT_WMMA");
        return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    const bool fast_wmma = c14_env > 0;
    const int wmma_min_tokens = 16;
    // F16 large-T StoreBf16 (PLE key/value): token-blocked vectorized GEMV (8 tokens per
    // weight sweep, exact F32 math). WMMA paths round activations BF16->F16, which corrupted
    // PLE (large-range E activations) in testing; GEMV numerics match the known-good
    // per-token loop. StoreF32 keeps the scalar WMMA path below (proven tokens for GR).
    // QWR_C14_FLOAT_WMMA=1 restores the fast-WMMA experiment path below.
    if constexpr (T == GgmlType::F16) {
        const bool store_ok = ep.kind == LinearEpilogue::StoreBf16;
        if (!fast_wmma && store_ok && tokens > 8 &&
            w.row_bytes == static_cast<std::uint32_t>(w.k) * 2u &&
            (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) {
            const auto* wp           = static_cast<const __half*>(w.data);
            const std::int32_t ld    = ep.out_ld > 0 ? ep.out_ld : w.n;
            const bool out_bf16      = ep.kind == LinearEpilogue::StoreBf16;
            const std::int32_t split = 1;  // PLE shapes have n>=2048 rows; split-K unneeded here
            auto* out_b = static_cast<std::uint8_t*>(ep.out);
            const std::size_t ld_bytes = static_cast<std::size_t>(ld) * (out_bf16 ? 2 : 4);
            for (std::int32_t t0 = 0; t0 < tokens; t0 += 8) {
                const std::int32_t blk = std::min<std::int32_t>(8, tokens - t0);
                launch_f16_vec(wp, x + static_cast<std::int64_t>(t0) * w.k, blk, w.k, w.n, ld,
                               out_b + static_cast<std::size_t>(t0) * ld_bytes, out_bf16, split,
                               stream);
            }
            return;
        }
    }
    if constexpr (T == GgmlType::F16) {
        static const bool f16_ws = [] {
            const char* v = std::getenv("QWR_F16_WS");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (!fast_wmma && f16_ws && ep.kind == LinearEpilogue::StoreF32 &&
            tokens >= wmma_min_tokens && (w.k % kPrefillKStep) == 0 &&
            (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) {
            const auto* wp = static_cast<const __half*>(w.data);
            static const bool ws_opt = [] {
                const char* v = std::getenv("QWR_F16_WS_OPT");
                return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
            }();
            if (ws_opt) {
                if (w.n <= 512) {
                    const dim3 grid(static_cast<unsigned>((w.n + 63) / 64),
                                    static_cast<unsigned>((tokens + 31) / 32));
                    gemm_f16_ws_opt_kernel<4, 2, 1><<<grid, 256, 0, stream>>>(
                        wp, x, w.k, w.n, tokens, static_cast<float*>(ep.out), ep.out_ld);
                } else {
                    const dim3 grid(static_cast<unsigned>((w.n + 127) / 128),
                                    static_cast<unsigned>((tokens + 63) / 64));
                    gemm_f16_ws_opt_kernel<8, 1, 4><<<grid, 256, 0, stream>>>(
                        wp, x, w.k, w.n, tokens, static_cast<float*>(ep.out), ep.out_ld);
                }
                return;
            }
            if (w.n <= 512) {
                const dim3 grid(static_cast<unsigned>((w.n + 63) / 64),
                                static_cast<unsigned>((tokens + 31) / 32));
                gemm_f16_ws_kernel<2><<<grid, 128, 0, stream>>>(
                    wp, x, w.k, w.n, tokens, static_cast<float*>(ep.out), ep.out_ld);
            } else {
                const dim3 grid(static_cast<unsigned>((w.n + 63) / 64),
                                static_cast<unsigned>((tokens + 63) / 64));
                gemm_f16_ws_kernel<4><<<grid, 128, 0, stream>>>(
                    wp, x, w.k, w.n, tokens, static_cast<float*>(ep.out), ep.out_ld);
            }
            return;
        }
    }
    if (tokens >= wmma_min_tokens &&
        (ep.kind == LinearEpilogue::StoreF32 || ep.kind == LinearEpilogue::StoreBf16) &&
        (w.k % kPrefillKStep) == 0 && (w.n % 16) == 0 &&
        (ep.out_ld == 0 || ep.out_ld == w.n)) {
        if (fast_wmma && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) {
            const unsigned gx =
                static_cast<unsigned>(((w.n + 15) / 16 + kPrefillWarps - 1) / kPrefillWarps);
            const bool out_bf16 = (ep.kind == LinearEpilogue::StoreBf16);
            if (w.n >= 128 && tokens >= 32) {
                const unsigned gy = static_cast<unsigned>((tokens + 31) / 32);
                if (out_bf16) {
                    gemm_float_wmma_fast_kernel<T, 32, true>
                        <<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
                            w.data, x, w.k, w.n, tokens, ep.out);
                } else {
                    gemm_float_wmma_fast_kernel<T, 32, false>
                        <<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
                            w.data, x, w.k, w.n, tokens, ep.out);
                }
            } else {
                const unsigned gy = static_cast<unsigned>((tokens + 15) / 16);
                if (out_bf16) {
                    gemm_float_wmma_fast_kernel<T, 16, true>
                        <<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
                            w.data, x, w.k, w.n, tokens, ep.out);
                } else {
                    gemm_float_wmma_fast_kernel<T, 16, false>
                        <<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
                            w.data, x, w.k, w.n, tokens, ep.out);
                }
            }
            return;
        }
        if (ep.kind == LinearEpilogue::StoreF32) {
            const unsigned gx =
                static_cast<unsigned>(((w.n + 15) / 16 + kPrefillWarps - 1) / kPrefillWarps);
            const unsigned gy = static_cast<unsigned>((tokens + 15) / 16);
            gemm_float_wmma_kernel<T><<<dim3(gx, gy), kPrefillThreads, 0, stream>>>(
                w.data, x, w.k, w.n, tokens, ep.out);
            return;
        }
    }
    // F16 small-T: vectorized GEMV with in-CTA split-K (see gemv_f16_vec_kernel).
    if constexpr (T == GgmlType::F16) {
        if ((ep.kind == LinearEpilogue::StoreF32 || ep.kind == LinearEpilogue::StoreBf16) &&
            tokens >= 1 && tokens <= 8 && w.row_bytes == static_cast<std::uint32_t>(w.k) * 2u &&
            (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) {
            const auto* wp = static_cast<const __half*>(w.data);
            const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : w.n;
            std::int32_t split = 1;
            while (split < 8 && std::int64_t(w.n) * split < 2048 && split * 2 * 256 <= w.k)
                split *= 2;
            launch_f16_vec(wp, x, tokens, w.k, w.n, ld, ep.out,
                           ep.kind == LinearEpilogue::StoreBf16, split, stream);
            return;
        }
    }
    const int units = w.n / epilogue_units(ep.kind);
    const unsigned grid = static_cast<unsigned>((units + kGemvWarps - 1) / kGemvWarps);
    if constexpr (T == GgmlType::F32 || T == GgmlType::BF16) {
        static const bool float_batch = [] {
            const char* v = std::getenv("QWR_SUP2_FLOAT_BATCH");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (float_batch && ep.kind == LinearEpilogue::StoreF32 && tokens >= 2 && tokens <= 6 &&
            (w.k % 256) == 0 && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) {
            constexpr int kSwFloats = kGemvWarps * 256;
            const std::size_t smem =
                (static_cast<std::size_t>(tokens) * w.k + kSwFloats) * sizeof(float);
            if (smem <= 60u * 1024u) {
                auto* out_f32 = static_cast<float*>(ep.out);
                const std::int32_t out_ld = (ep.out_ld > 0) ? ep.out_ld : w.n;
                if (tokens == 2) {
                    gemv_float_wide_batch_kernel<T, 2><<<grid, kGemvBlockThreads, smem, stream>>>(
                        w.data, x, w.k, w.n, out_f32, out_ld);
                    return;
                }
                if (tokens == 3) {
                    gemv_float_wide_batch_kernel<T, 3><<<grid, kGemvBlockThreads, smem, stream>>>(
                        w.data, x, w.k, w.n, out_f32, out_ld);
                    return;
                }
                if (tokens == 4) {
                    gemv_float_wide_batch_kernel<T, 4><<<grid, kGemvBlockThreads, smem, stream>>>(
                        w.data, x, w.k, w.n, out_f32, out_ld);
                    return;
                }
                if (tokens == 5) {
                    gemv_float_wide_batch_kernel<T, 5><<<grid, kGemvBlockThreads, smem, stream>>>(
                        w.data, x, w.k, w.n, out_f32, out_ld);
                    return;
                }
                if (tokens == 6) {
                    gemv_float_wide_batch_kernel<T, 6><<<grid, kGemvBlockThreads, smem, stream>>>(
                        w.data, x, w.k, w.n, out_f32, out_ld);
                    return;
                }
            }
        }
    }
    static const bool ilp = [] {
        const char* v = std::getenv("QWR_GEMV_FLOAT_ILP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // Only the single-token decode form takes the load-hoisted loop; T = 2..8 (verify) keeps the
    // original kernel byte for byte.
    const bool ilp_on = ilp && tokens <= 1;
    if constexpr (T == GgmlType::F32) {
        const auto* wp = static_cast<const float*>(w.data);
        if (ilp_on) gemv_float_kernel<T, kGemvWarps, true><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
        else gemv_float_kernel<T, kGemvWarps, false><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
    } else if constexpr (T == GgmlType::BF16) {
        const auto* wp = static_cast<const hip_bfloat16*>(w.data);
        if (ilp_on) gemv_float_kernel<T, kGemvWarps, true><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
        else gemv_float_kernel<T, kGemvWarps, false><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
    } else {
        const auto* wp = static_cast<const __half*>(w.data);
        if (ilp_on) gemv_float_kernel<T, kGemvWarps, true><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
        else gemv_float_kernel<T, kGemvWarps, false><<<grid, kGemvBlockThreads, 0, stream>>>(
            wp, x, w.k, w.n, tokens, ep);
    }
}

}  // namespace

const char* linear_epilogue_name(LinearEpilogue epilogue) {
    switch (epilogue) {
    case LinearEpilogue::StoreBf16: return "store_bf16";
    case LinearEpilogue::StoreF32: return "store_f32";
    case LinearEpilogue::GrWrite: return "gr_write";
    case LinearEpilogue::SwiGlu: return "swiglu";
    case LinearEpilogue::SharedScale: return "shared_scale";
    case LinearEpilogue::SiluQuarter: return "silu_quarter";
    case LinearEpilogue::GrMix: return "gr_mix";
    case LinearEpilogue::TopKTiles: return "topk_tiles";
    }
    return "unknown";
}

std::size_t linear_workspace_bytes(const QWeight& weight, std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    switch (weight.type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16: return 0;
    default: break;
    }
    const std::size_t gemv = q8_1_activation_bytes(std::min(max_tokens, 8), weight.k);
    const std::size_t prefill =
        max_tokens > 8 ? static_cast<std::size_t>(max_tokens) * weight.n * sizeof(float) : 0;
    return std::max(gemv, prefill);
}

void linear_q(const hip_bfloat16* x, std::int32_t tokens, const QWeight& weight,
              const LinearEpilogueParams& epilogue, void* workspace, std::size_t workspace_bytes,
              hipStream_t stream) {
    if (tokens <= 0) return;
    if (weight.n <= 0 || weight.k <= 0 || weight.data == nullptr) {
        throw std::invalid_argument("linear_q: empty weight");
    }
    if ((weight.k % 32) != 0) {
        throw std::invalid_argument("linear_q: k must be a multiple of 32");
    }
    if (weight.row_bytes == 0) {
        throw std::invalid_argument("linear_q: row_bytes must be set");
    }

    switch (weight.type) {
    case GgmlType::Q4_K: launch_quantized<GgmlType::Q4_K>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::Q5_K: launch_quantized<GgmlType::Q5_K>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::Q2_K: launch_quantized<GgmlType::Q2_K>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::Q8_0: launch_quantized<GgmlType::Q8_0>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::Q4_0: launch_quantized<GgmlType::Q4_0>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::IQ4_NL: launch_quantized<GgmlType::IQ4_NL>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::IQ2_XXS: launch_quantized<GgmlType::IQ2_XXS>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::IQ2_XS: launch_quantized<GgmlType::IQ2_XS>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::IQ2_S: launch_quantized<GgmlType::IQ2_S>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::IQ3_XXS: launch_quantized<GgmlType::IQ3_XXS>(x, tokens, weight, epilogue, workspace, workspace_bytes, stream); break;
    case GgmlType::BF16: launch_float<GgmlType::BF16>(x, tokens, weight, epilogue, stream); break;
    case GgmlType::F16: launch_float<GgmlType::F16>(x, tokens, weight, epilogue, stream); break;
    case GgmlType::F32: launch_float<GgmlType::F32>(x, tokens, weight, epilogue, stream); break;
    default:
        throw std::invalid_argument(std::string("linear_q: unsupported ggml type ") +
                                    std::to_string(static_cast<std::uint32_t>(weight.type)));
    }
}

void linear_f16_gr_down(const void* w, const Bf16* x, std::int32_t tokens, std::int32_t k,
                        std::int32_t n, float* lo, Bf16* lo_bf16, std::int32_t ld,
                        hipStream_t stream) {
    if (tokens <= 0 || tokens > 8 || w == nullptr || x == nullptr || lo == nullptr ||
        lo_bf16 == nullptr) {
        throw std::invalid_argument("linear_f16_gr_down: bad arguments");
    }
    launch_f16_gr_down_impl(static_cast<const __half*>(w), x, tokens, k, n, lo, lo_bf16, ld,
                            stream);
}

void linear_f16_gr_up_mix(const void* w, const Bf16* lo, const float* xn, std::int32_t tokens,
                          std::int32_t out_ld, Bf16* mix_out, hipStream_t stream) {
    if (tokens <= 0 || tokens > 8 || w == nullptr || lo == nullptr || xn == nullptr ||
        mix_out == nullptr) {
        throw std::invalid_argument("linear_f16_gr_up_mix: bad arguments");
    }
    launch_f16_gr_up_mix_impl(static_cast<const __half*>(w), lo, xn, tokens, mix_out, out_ld,
                              stream);
}

bool router_gemv_wide(const QWeight& weight, const Bf16* x, float* out, hipStream_t stream) {
    if (weight.data == nullptr || x == nullptr || out == nullptr) return false;
    if (weight.n <= 0 || weight.k <= 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(weight.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) & 15u) != 0) {
        return false;
    }
    const unsigned grid =
        static_cast<unsigned>((weight.n + kGemvWarps - 1) / kGemvWarps);
    if (weight.type == GgmlType::F32) {
        // Batch 4: four 128-element transpose slots per warp + the widened activation row.
        if ((weight.k % (4 * 128)) != 0) return false;
        const std::size_t smem =
            static_cast<std::size_t>(weight.k) * sizeof(float) +
            std::size_t(kGemvWarps) * 4 * 128 * sizeof(float);
        gemv_float_wide_kernel<GgmlType::F32><<<grid, kGemvBlockThreads, smem, stream>>>(
            weight.data, x, weight.k, weight.n, out);
        return true;
    }
    if (weight.type == GgmlType::BF16) {
        // Batch 4: four 256-element transpose slots per warp + the widened activation row.
        if ((weight.k % (4 * 256)) != 0) return false;
        const std::size_t smem =
            static_cast<std::size_t>(weight.k) * sizeof(float) +
            std::size_t(kGemvWarps) * 4 * 256 * sizeof(float);
        gemv_float_wide_kernel<GgmlType::BF16><<<grid, kGemvBlockThreads, smem, stream>>>(
            weight.data, x, weight.k, weight.n, out);
        return true;
    }
    return false;
}

bool router_gate_batch(const QWeight& router_w, const float* shared_gate_w, const Bf16* x,
                       std::int32_t tokens, float* router_out, float* shexp_gate_out,
                       hipStream_t stream) {
    if (shared_gate_w == nullptr || router_out == nullptr || shexp_gate_out == nullptr ||
        x == nullptr || tokens < 2 || tokens > 6) {
        return false;
    }
    if (router_w.type != GgmlType::F32 && router_w.type != GgmlType::BF16) return false;
    if ((router_w.k % 256) != 0 || (reinterpret_cast<std::uintptr_t>(router_w.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) & 15u) != 0) {
        return false;
    }
    constexpr int kSwFloats = kGemvWarps * 256;
    const std::size_t smem =
        (static_cast<std::size_t>(tokens) * router_w.k + kSwFloats) * sizeof(float);
    if (smem > 60u * 1024u) return false;
    const unsigned grid =
        static_cast<unsigned>((router_w.n + kGemvWarps - 1) / kGemvWarps) + 1u;
#define QWR_SUP7_RG(GT, Tok)                                                                   \
    gemv_float_wide_batch_kernel<GT, Tok><<<grid, kGemvBlockThreads, smem, stream>>>(          \
        router_w.data, x, router_w.k, router_w.n, router_out, router_w.n, shared_gate_w,       \
        shexp_gate_out)
    if (router_w.type == GgmlType::BF16) {
        switch (tokens) {
        case 2: QWR_SUP7_RG(GgmlType::BF16, 2); break;
        case 3: QWR_SUP7_RG(GgmlType::BF16, 3); break;
        case 4: QWR_SUP7_RG(GgmlType::BF16, 4); break;
        case 5: QWR_SUP7_RG(GgmlType::BF16, 5); break;
        default: QWR_SUP7_RG(GgmlType::BF16, 6); break;
        }
    } else {
        switch (tokens) {
        case 2: QWR_SUP7_RG(GgmlType::F32, 2); break;
        case 3: QWR_SUP7_RG(GgmlType::F32, 3); break;
        case 4: QWR_SUP7_RG(GgmlType::F32, 4); break;
        case 5: QWR_SUP7_RG(GgmlType::F32, 5); break;
        default: QWR_SUP7_RG(GgmlType::F32, 6); break;
        }
    }
#undef QWR_SUP7_RG
    return true;
}

bool router_gate_topk_batch(const QWeight& router_w, const float* shared_gate_w, const Bf16* x,
                            std::int32_t tokens, float* router_out, float* shexp_gate_out,
                            std::int32_t* idx_out, float* wts_out, float* sh_gate_out,
                            hipStream_t stream) {
    if (shared_gate_w == nullptr || router_out == nullptr || shexp_gate_out == nullptr ||
        idx_out == nullptr || wts_out == nullptr || sh_gate_out == nullptr || x == nullptr ||
        tokens < 2 || tokens > 6 || router_w.n != 256) {
        return false;
    }
    if (router_w.type != GgmlType::F32 && router_w.type != GgmlType::BF16) return false;
    if ((router_w.k % 256) != 0 || (reinterpret_cast<std::uintptr_t>(router_w.data) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) & 15u) != 0) {
        return false;
    }
    constexpr int kSwFloats = kGemvWarps * 256;
    const std::size_t smem =
        (static_cast<std::size_t>(tokens) * router_w.k + kSwFloats) * sizeof(float);
    if (smem > 60u * 1024u) return false;
    const unsigned grid =
        static_cast<unsigned>((router_w.n + kGemvWarps - 1) / kGemvWarps) + 1u;
#define QWR_C14_RGT(GT, Tok)                                                                   \
    router_gate_topk_batch_kernel<GT, Tok><<<grid, kGemvBlockThreads, smem, stream>>>(         \
        router_w.data, x, router_w.k, router_w.n, router_out, shared_gate_w, shexp_gate_out,    \
        idx_out, wts_out, sh_gate_out)
    if (router_w.type == GgmlType::BF16) {
        switch (tokens) {
        case 2: QWR_C14_RGT(GgmlType::BF16, 2); break;
        case 3: QWR_C14_RGT(GgmlType::BF16, 3); break;
        case 4: QWR_C14_RGT(GgmlType::BF16, 4); break;
        case 5: QWR_C14_RGT(GgmlType::BF16, 5); break;
        default: QWR_C14_RGT(GgmlType::BF16, 6); break;
        }
    } else {
        switch (tokens) {
        case 2: QWR_C14_RGT(GgmlType::F32, 2); break;
        case 3: QWR_C14_RGT(GgmlType::F32, 3); break;
        case 4: QWR_C14_RGT(GgmlType::F32, 4); break;
        case 5: QWR_C14_RGT(GgmlType::F32, 5); break;
        default: QWR_C14_RGT(GgmlType::F32, 6); break;
        }
    }
#undef QWR_C14_RGT
    return true;
}

}  // namespace qwr::kernels

