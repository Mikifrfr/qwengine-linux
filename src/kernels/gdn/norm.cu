// GDN gating launcher and the gated output norm (qwen4exp `ssm_norm` + `ssm_z` gate).

#include "kernels/gdn/gating.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/gdn/common.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace gdn;  // geometry, bf16 / math helpers of this area

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

constexpr int kNormWarps = 8;  // one wave per (token, value head)

// One wave per (token, value head); each lane owns 4 consecutive dims.
static __global__ void __launch_bounds__(kNormWarps* gdn::kWaveSize)
    gdn_out_norm_kernel(const hip_bfloat16* __restrict__ core, const hip_bfloat16* __restrict__ z,
                        std::int64_t z_ld, const float* __restrict__ w,
                        hip_bfloat16* __restrict__ out, std::int64_t rows) {
    pdl_trigger();
    const int lane         = static_cast<int>(threadIdx.x) & (gdn::kWaveSize - 1);
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * kNormWarps + threadIdx.x / gdn::kWaveSize;
    if (row >= rows) return;
    const std::int64_t t = row / gdn_dims::kValueHeads;
    const std::int64_t h = row - t * gdn_dims::kValueHeads;
    const int d          = lane * 4;

    const std::int64_t core_offset = t * gdn_dims::kValueDim + h * gdn_dims::kHeadDim + d;
    const float4 weight            = load_vec<float4>(w + d);
    pdl_wait();
    const float c0 = bf16_to_f32(pdl_coherent(core)[core_offset + 0]);
    const float c1 = bf16_to_f32(pdl_coherent(core)[core_offset + 1]);
    const float c2 = bf16_to_f32(pdl_coherent(core)[core_offset + 2]);
    const float c3 = bf16_to_f32(pdl_coherent(core)[core_offset + 3]);
    const float z0 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 0]);
    const float z1 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 1]);
    const float z2 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 2]);
    const float z3 = bf16_to_f32(pdl_coherent(z)[t * z_ld + h * gdn_dims::kHeadDim + d + 3]);

    float sum = c0 * c0;
    sum       = fmaf(c1, c1, sum);
    sum       = fmaf(c2, c2, sum);
    sum       = fmaf(c3, c3, sum);
    sum       = gdn::warp_sum(sum);
    const float inv = rsqrtf(sum * (1.0f / gdn_dims::kHeadDim) + dims::kRmsEps);

    const auto gated = [&](float c, float wd, float zv) {
        const float n = round_bf16(c * inv);
        return n * wd * sigmoid(zv);
    };
    out[core_offset + 0] = to_bf16(gated(c0, weight.x, z0));
    out[core_offset + 1] = to_bf16(gated(c1, weight.y, z1));
    out[core_offset + 2] = to_bf16(gated(c2, weight.z, z2));
    out[core_offset + 3] = to_bf16(gated(c3, weight.w, z3));
}

// QWR_SUP12_GDN_NORM_ROT=1: fused gdn_out_norm + EXL3 H128 input rotation for w.out.
// Each wave already owns exactly one 128-dim head = one 128-element Hadamard chunk.
// QWR_W18_MIXER=1: for small token widths the same kernel runs one wave per workgroup (grid = rows),
// spreading the 128 rows of a T = 4 GDN layer over all 60 CUs instead of 16 CTA slots.
template <int kWarpsPerCta>
static __global__ void __launch_bounds__(kWarpsPerCta* gdn::kWaveSize)
    gdn_out_norm_rot_exl3_kernel(const hip_bfloat16* __restrict__ core,
                                 const hip_bfloat16* __restrict__ z, std::int64_t z_ld,
                                 const float* __restrict__ w, const __half* __restrict__ out_suh,
                                 std::uint16_t* __restrict__ xr_out, std::int64_t rows) {
    pdl_trigger();
    const int lane         = static_cast<int>(threadIdx.x) & (gdn::kWaveSize - 1);
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * kWarpsPerCta + threadIdx.x / gdn::kWaveSize;
    if (row >= rows) return;
    const std::int64_t t = row / gdn_dims::kValueHeads;
    const std::int64_t h = row - t * gdn_dims::kValueHeads;
    const int d          = lane * 4;

    const std::int64_t col         = h * gdn_dims::kHeadDim + d;
    const std::int64_t core_offset = t * gdn_dims::kValueDim + col;
    const float4 weight            = load_vec<float4>(w + d);
    const __half* su               = out_suh + col;
    pdl_wait();
    const float c0 = bf16_to_f32(pdl_coherent(core)[core_offset + 0]);
    const float c1 = bf16_to_f32(pdl_coherent(core)[core_offset + 1]);
    const float c2 = bf16_to_f32(pdl_coherent(core)[core_offset + 2]);
    const float c3 = bf16_to_f32(pdl_coherent(core)[core_offset + 3]);
    const float z0 = bf16_to_f32(pdl_coherent(z)[t * z_ld + col + 0]);
    const float z1 = bf16_to_f32(pdl_coherent(z)[t * z_ld + col + 1]);
    const float z2 = bf16_to_f32(pdl_coherent(z)[t * z_ld + col + 2]);
    const float z3 = bf16_to_f32(pdl_coherent(z)[t * z_ld + col + 3]);

    float sum = c0 * c0;
    sum       = fmaf(c1, c1, sum);
    sum       = fmaf(c2, c2, sum);
    sum       = fmaf(c3, c3, sum);
    sum       = gdn::warp_sum(sum);
    const float inv = rsqrtf(sum * (1.0f / gdn_dims::kHeadDim) + dims::kRmsEps);

    const auto gated_bf16 = [&](float c, float wd, float zv) {
        const float n = round_bf16(c * inv);
        return round_bf16(n * wd * sigmoid(zv));
    };
    float v[4];
    v[0] = gated_bf16(c0, weight.x, z0) * __half2float(su[0]);
    v[1] = gated_bf16(c1, weight.y, z1) * __half2float(su[1]);
    v[2] = gated_bf16(c2, weight.z, z2) * __half2float(su[2]);
    v[3] = gated_bf16(c3, weight.w, z3) * __half2float(su[3]);
    exl3::had128_wave_scaled(v, lane);
    __half* dst = reinterpret_cast<__half*>(xr_out + core_offset);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

}  // namespace

void gdn_gating(const float* ab, const float* ssm_a, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_gating";
    require(aligned(ab, 4) && aligned(ssm_a, 4) && aligned(dt_bias, 4) && aligned(g, 4) &&
                aligned(beta, 4),
            kOp, "invalid tensor pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    constexpr int kThreads = 256;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    gdn::gating_kernel<<<dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)), dim3(kThreads),
                         0, stream>>>(ab, ssm_a, dt_bias, g, beta, n);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_out_norm(const hip_bfloat16* core, const hip_bfloat16* z, std::int32_t z_ld,
                  const float* w, hip_bfloat16* out, std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_out_norm";
    require(aligned(core, 16) && aligned(z, 16) && aligned(w, 16) && aligned(out, 16), kOp,
            "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim && z_ld % 4 == 0, kOp, "invalid z row stride");
    require(tokens >= 1, kOp, "tokens must be positive");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    gdn_out_norm_kernel<<<dim3(static_cast<unsigned>((rows + kNormWarps - 1) / kNormWarps)),
                               dim3(kNormWarps * gdn::kWaveSize), 0, stream>>>(
        core, z, std::int64_t(z_ld), w, out, rows);
    QWR_HIP_CHECK(hipGetLastError());
}

void gdn_out_norm_rot_exl3(const hip_bfloat16* core, const hip_bfloat16* z, std::int32_t z_ld,
                           const float* w, const void* out_suh, std::uint16_t* xr_out,
                           std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gdn_out_norm_rot_exl3";
    require(aligned(core, 16) && aligned(z, 16) && aligned(w, 16) && out_suh != nullptr &&
                aligned(xr_out, 16),
            kOp, "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim && z_ld % 4 == 0, kOp, "invalid z row stride");
    require(tokens >= 1, kOp, "tokens must be positive");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    if ((gdn::mixer_enabled() || gdn::d18_gdn_enabled()) && tokens <= 8) {
        // QWR_D18_GDN=1: one wave per CTA spreads the T=4 layer's 128 wave-rows across all CUs
        // instead of 16 eight-warp CTAs; same per-row arithmetic and output layout.
        gdn_out_norm_rot_exl3_kernel<1><<<dim3(static_cast<unsigned>(rows)),
                                           dim3(gdn::kWaveSize), 0, stream>>>(
            core, z, std::int64_t(z_ld), w, static_cast<const __half*>(out_suh), xr_out, rows);
    } else {
        gdn_out_norm_rot_exl3_kernel<kNormWarps>
            <<<dim3(static_cast<unsigned>((rows + kNormWarps - 1) / kNormWarps)),
               dim3(kNormWarps * gdn::kWaveSize), 0, stream>>>(
                core, z, std::int64_t(z_ld), w, static_cast<const __half*>(out_suh), xr_out, rows);
    }
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
