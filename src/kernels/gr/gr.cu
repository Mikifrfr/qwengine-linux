#include "kernels/gr/gr.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/gdn/hip_common.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using hip::BlockQ4K;
using hip::load_vec;
using hip::store_vec;

constexpr int kHidden     = dims::kHidden;           // 2048
constexpr int kStreams    = dims::kStreams;          // 4
constexpr int kWidth      = dims::kStreamHidden;     // 8192
constexpr int kLowRank    = dims::kGrLowRank;        // 256
constexpr int kInjectRows = dims::kGrInjectRows;     // 4
constexpr int kDownRows   = dims::kGrDownInjectRows; // 260

constexpr int kGrThreads = 1024;
constexpr int kGrWaves   = kGrThreads / hip::kWaveSize;  // 32
constexpr int kPerStream = kHidden / kGrThreads;         // 2 values per thread per stream
constexpr int kBlocksPerRow = kWidth / hip::kQkK;        // 32 Q4_K super-blocks per row
constexpr int kRowsPerWave  = 2;                         // two 16-lane rows per wave
constexpr int kRowsPerPass  = kGrWaves * kRowsPerWave;   // 64 rows per pass

// ---------------------------------------------------------------------------------------------
// dp4a activation staging
//
// The fused kernels stage the normalized 8192-value stream as a pair of Q8_1 int8 codes per
// 32-value block instead of 32 FP32 lanes (72 B per block = 18 KiB for the whole row, against the
// 32 KiB a FP32 stage needs). `q1` is the ordinary Q8_1 code (scale `d` = amax/127); `q2` is the
// rounding residual, quantized at the fixed scale `d/128`, so
//
//     x[j] == d * (q1[j] + q2[j] / 128)          to within amax / (127 * 256)
//
// and a 4-value group dot becomes two `V_DOT4_I32_IU8` instead of four scalar FMAs. The residual
// term costs one extra dp4a per group and keeps the projection error two orders of magnitude below
// a single-term Q8_1 stage (which loses ~5e-3 relative), so the GR read path stays well inside the
// 5e-3 budget the decoder is held to.
// ---------------------------------------------------------------------------------------------
struct alignas(8) GrQ8Block {
    int   q[8][2];  // q[j][0] = high-term codes of values 4j..4j+3, q[j][1] = residual codes
    float d;        // amax / 127 of this block
    float sum;      // exact FP32 sum of the 32 values (Q4_K/Q4_0 min term); adjacent to `d`
};

constexpr int kActBlockValues = 32;
constexpr int kActBlocks      = kWidth / kActBlockValues;  // 256 blocks per 8192-value row

__device__ __forceinline__ int gr_rni(float v) { return static_cast<int>(rintf(v)); }

// Bit view of an fp16 value (exl3 rot_rows stores through h_bits(__float2half_rn(v))).
__device__ __forceinline__ std::uint16_t gr_f16_bits(__half h) {
    std::uint16_t b;
    __builtin_memcpy(&b, &h, sizeof(b));
    return b;
}

// Quantize `v` into the Q8_1 pair (`q1` at scale d, `q2` at scale d/128) for a block of scale `inv`.
__device__ __forceinline__ void gr_quant_pair(float v, float inv, int& q1, int& q2) {
    const float u = v * inv;
    q1            = gr_rni(u);
    q2            = gr_rni((u - static_cast<float>(q1)) * 128.0f);
}

// Both Q8_1 terms of one 32-value block: the two values of this thread land in bytes
// `2 * half` / `2 * half + 1` of the code words, written as one 16-bit store per term.
__device__ __forceinline__ void gr_store_pair(GrQ8Block& blk, int half, int a1, int a2, int b1,
                                              int b2) {
    const int j     = half >> 1;   // dword of the 32-value block
    const int sub16 = half & 1;
    auto* q1        = reinterpret_cast<std::uint16_t*>(&blk.q[j][0]);
    auto* q2        = reinterpret_cast<std::uint16_t*>(&blk.q[j][1]);
    q1[sub16]       = static_cast<std::uint16_t>((a1 & 0xFF) | ((a2 & 0xFF) << 8));
    q2[sub16]       = static_cast<std::uint16_t>((b1 & 0xFF) | ((b2 & 0xFF) << 8));
}

static_assert(kHidden % kGrThreads == 0);
static_assert(kWidth % kGrThreads == 0);
static_assert(kWidth % hip::kQkK == 0);
static_assert(kGrThreads <= 1024);
static_assert(kGrWaves * kRowsPerWave == kRowsPerPass);

void require(bool condition, const char* op, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(op) + ": " + message);
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

// QWR_W12_OV2_GR=1 (default OFF): T = 2..4 batch/vector GR path. Every kernel it selects runs the
// same per-value FP32 expression in the same order as the master kernel it replaces (see the notes
// at each kernel), so the decoded tokens are bit-identical. Unset or 0 leaves every master launch
// exactly as it is.
bool ov2_gr_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_W12_OV2_GR");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

bool ov2_gr_rows(std::int32_t tokens) {
    return tokens >= 2 && tokens <= 4 && ov2_gr_enabled();
}

// QWR_W18_RESIDUAL=1 (default OFF): bit-identical decode GR residual path. The kernels selected
// below keep the active ordered reductions and FP expressions, but remove redundant barriers,
// LDS round-trips and global weight reloads. Unset or 0 leaves every launch untouched.
bool w18_residual_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_W18_RESIDUAL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

// Phase A: group RMSNorm of the four streams into `dst` (global FP32 for the standalone kernel or
// the owning fused workgroup) and, when `stage` is non-null, the same values quantized into the
// Q8_1 pair LDS blocks. Per stream: 2048 values over 1024 threads, one deterministic block sum.
// The FP32 form is always the value that is written out; the int8 pair is only what the fused dot
// consumes, so `xn` stays exactly what the standalone kernel produces.
__device__ __forceinline__ void norm_streams(const float* __restrict__ xt,
                                             const float* __restrict__ hc_norm,
                                             float* __restrict__ dst,
                                             GrQ8Block* __restrict__ stage, float* s_red, int tid,
                                             hip_bfloat16* __restrict__ dst_bf16 = nullptr,
                                             hip_bfloat16* __restrict__ s_bf16 = nullptr) {
    const int half     = tid & 15;   // 16 lanes share one 32-value block, two values each
    const int blk_free = tid >> 4;   // block index inside one stream (0..63)
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int d0 = tid * kPerStream;
        const float a = xt[s * kHidden + d0];
        const float b = xt[s * kHidden + d0 + 1];
        const float ss = hip::block_sum<kGrWaves>(fmaf(a, a, b * b), s_red);
        const float r  = rsqrtf(ss * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);
        const float n0 = a * r * hc_norm[s * kHidden + d0];
        const float n1 = b * r * hc_norm[s * kHidden + d0 + 1];
        if (dst != nullptr) {   // only the owning row group writes the FP32 `xn`
            dst[s * kHidden + d0]     = n0;
            dst[s * kHidden + d0 + 1] = n1;
            if (dst_bf16 != nullptr) {
                dst_bf16[s * kHidden + d0]     = hip_bfloat16(n0);
                dst_bf16[s * kHidden + d0 + 1] = hip_bfloat16(n1);
            }
        }
        if (s_bf16 != nullptr) {   // same BF16 values staged for the fused EXL3 rotate
            s_bf16[s * kHidden + d0]     = hip_bfloat16(n0);
            s_bf16[s * kHidden + d0 + 1] = hip_bfloat16(n1);
        }
        if (stage == nullptr) continue;

        // Block amax and exact sum over the 16 lanes that own the block (xor tree, offsets 1..8 stay
        // inside the aligned 16-lane group).
        float mx = fmaxf(fabsf(n0), fabsf(n1));
        float sx = n0 + n1;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(hip::kWaveMask, mx, off));
            sx += __shfl_xor_sync(hip::kWaveMask, sx, off);
        }
        const bool  live = mx >= 1e-20f;   // a denormal or zero block contributes nothing
        const float inv  = live ? (127.0f / mx) : 0.0f;
        const float d1   = live ? (mx * (1.0f / 127.0f)) : 0.0f;
        int a1 = 0, a2 = 0, b1 = 0, b2 = 0;
        gr_quant_pair(n0, inv, a1, b1);
        gr_quant_pair(n1, inv, a2, b2);
        GrQ8Block& blk = stage[s * (kHidden / kActBlockValues) + blk_free];
        gr_store_pair(blk, half, a1, a2, b1, b2);
        if (half == 0) {
            blk.d   = d1;
            blk.sum = sx;
        }
    }
}

// Lane dot of one Q4_K row against the LDS-staged Q8_1 pair. 16 lanes per row, each lane owns 4
// consecutive values of every 64-value chunk, so one dp4a per (4 values, term) replaces the four
// scalar FMAs the FP32 stage needed, and the packed code bytes of a 32-value half are still one
// coalesced 4-byte load per lane per chunk.
__device__ __forceinline__ float q4k_row_dot(const BlockQ4K* __restrict__ row,
                                             const GrQ8Block* __restrict__ xs, int lane_in_row) {
    const int sub                = lane_in_row & 7;
    const bool hi                = lane_in_row >= 8;
    const std::uint32_t half_sel = hi ? 1u : 0u;
    const float d2scale          = 1.0f / 128.0f;
    float acc = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < kBlocksPerRow; ++sb) {
        const BlockQ4K& b = row[sb];
        const float dall  = hip::f16_to_f32(b.d);
        const float dmin  = hip::f16_to_f32(b.dmin);
        const GrQ8Block* a0 = xs + sb * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            std::uint8_t sc = 0;
            std::uint8_t mn = 0;
            const int j     = 2 * c + static_cast<int>(half_sel);
            hip::get_scale_min_k4(j, b.scales, sc, mn);
            const GrQ8Block* a = a0 + j;
            const std::uint32_t raw =
                load_vec<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(b.qs + 32 * c + 4 * sub));
            const std::uint32_t packed = hi ? ((raw >> 4) & 0x0f0f0f0fu) : (raw & 0x0f0f0f0fu);
            // One 8-byte LDS read yields both dp4a operands, one more yields (scale, block sum).
            const int2   qq = load_vec<int2>(&a->q[sub][0]);
            const float2 ds = load_vec<float2>(&a->d);
            const int i1 = __builtin_amdgcn_sudot4(true, static_cast<int>(packed), true, qq.x, 0,
                                                   false);
            const int i2 = __builtin_amdgcn_sudot4(true, static_cast<int>(packed), true, qq.y, 0,
                                                   false);
            const float codes = static_cast<float>(i1) + d2scale * static_cast<float>(i2);
            acc               = fmaf(dall * static_cast<float>(sc) * ds.x, codes, acc);
            // The K-quant min term is per 32-value sub-block and `sum` is that block's exact FP32
            // sum, so exactly one of the eight lanes that share the block may subtract it (the
            // lane-level reduction then yields the block sum, not eight times it).
            if (sub == 0) acc = fmaf(-dmin * static_cast<float>(mn), ds.y, acc);
        }
    }
    return acc;
}

// 4-lane quad sum, then the four quads of the 16-lane row (offsets 4 and 8 stay inside the half
// wave, so the two rows of a wave never mix).
__device__ __forceinline__ float reduce_row_16(float acc) {
    acc = hip::warp_sum_n<4>(acc);
    acc += __shfl_xor_sync(hip::kWaveMask, acc, 4);
    acc += __shfl_xor_sync(hip::kWaveMask, acc, 8);
    return acc;
}

// ---------------------------------------------------------------------------------------------
// Standalone grouped RMSNorm (prefill / diagnostics). grid = tokens.
// ---------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                   float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16) {
    __shared__ float s_red[kGrWaves];
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    norm_streams(x + static_cast<std::int64_t>(t) * kWidth, hc_norm,
                 xn + static_cast<std::int64_t>(t) * kWidth, nullptr, s_red, tid,
                 xn_bf16 ? xn_bf16 + static_cast<std::int64_t>(t) * kWidth : nullptr);
}

// Fused grouped RMSNorm + inject dot for the dense-f16 GR path. norm_streams stages the same
// BF16 copy in LDS; warps 0..3 then compute the four inject logits with the exact lane-strided
// FMA chain and xor tree of gr_inject_bf16_kernel (one warp per inject row, 32 lanes stepping by
// 32 over the 8192-wide row).
static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_inject_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                          float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16,
                          const hip_bfloat16* __restrict__ inject, float* __restrict__ inj_raw,
                          float* __restrict__ inj_final) {
    __shared__ float s_red[kGrWaves];
    __shared__ hip_bfloat16 s_xn[kWidth];
    const int tid  = static_cast<int>(threadIdx.x);
    const int t    = static_cast<int>(blockIdx.x);
    norm_streams(x + static_cast<std::int64_t>(t) * kWidth, hc_norm,
                 xn + static_cast<std::int64_t>(t) * kWidth, nullptr, s_red, tid,
                 xn_bf16 + static_cast<std::int64_t>(t) * kWidth, s_xn);
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (warp < kInjectRows) {
        const hip_bfloat16* w = inject + static_cast<std::int64_t>(warp) * kWidth;
        float acc             = 0.0f;
        for (int i = lane; i < kWidth; i += 32) {
            acc = fmaf(bf16_to_float_d(s_xn[i]), bf16_to_float_d(w[i]), acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
        if (lane == 0) {
            const std::int64_t at = static_cast<std::int64_t>(t) * kInjectRows + warp;
            inj_raw[at]           = acc;
            const float v         = acc * 0.25f;
            inj_final[at]         = 2.0f / (1.0f + __expf(-v));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused grouped RMSNorm + 260-row Q4_K down GEMV with the split epilogue. Single 1024-thread
// workgroup per (token, row group); the normalized row is staged once as a Q8_1 int8 pair
// (18 KiB, against 32 KiB of FP32) and reused by every row, and the FP32 copy goes straight to
// `xn` while it is computed.
// ---------------------------------------------------------------------------------------------
template <bool Inject>
static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_down_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                        const BlockQ4K* __restrict__ w, int rows, int row_groups,
                        float* __restrict__ xn, float* __restrict__ lo, float* __restrict__ inj) {
    __shared__ GrQ8Block s_act[kActBlocks];
    __shared__ float s_red[kGrWaves];

    static_assert(sizeof(s_act) + sizeof(s_red) < 64 * 1024, "gr fused LDS budget");

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & (hip::kWaveSize - 1);
    const int wave        = tid >> 5;
    const int lane_in_row = lane & 15;
    const int slot        = (wave * kRowsPerWave) + (lane >> 4);
    const int t           = static_cast<int>(blockIdx.x);
    const int group       = static_cast<int>(blockIdx.y);
    const int lo_rows     = rows - (Inject ? kInjectRows : 0);

    // Only the first row group owns the FP32 `xn` write; every group stages its own int8 copy.
    float* xn_dst = (group == 0) ? (xn + static_cast<std::int64_t>(t) * kWidth) : nullptr;
    norm_streams(x + static_cast<std::int64_t>(t) * kWidth, hc_norm, xn_dst, s_act, s_red, tid);
    __syncthreads();

    const int my_rows = (rows - group + row_groups - 1) / row_groups;
    for (int base = 0; base < my_rows; base += kRowsPerPass) {
        const int idx   = base + slot;
        const bool valid = idx < my_rows;
        float acc        = 0.0f;
        int row          = 0;
        if (valid) {
            row = group + idx * row_groups;
            acc = q4k_row_dot(w + static_cast<std::int64_t>(row) * kBlocksPerRow, s_act,
                              lane_in_row);
        }
        acc = reduce_row_16(acc);
        if (valid && lane_in_row == 0) {
            if (row < lo_rows) {
                lo[static_cast<std::int64_t>(t) * lo_rows + row] = hip::silu(acc * 0.25f);
            } else if constexpr (Inject) {
                inj[static_cast<std::int64_t>(t) * kInjectRows + (row - lo_rows)] =
                    2.0f * hip::sigmoid(acc * 0.25f);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_OV2_GR=1 (default OFF): two tokens per workgroup. The decode mixer re-reads the whole
// 260-row Q4_K down matrix once per token, so at T = 2..4 the 1.06 MB weight stream is issued T
// times from only 10-20 CTAs (the 147-338 GB/s part of the DRAM knee). This CTA stages BOTH tokens
// of a pair (2 x 18 KiB Q8_1 pair, inside the 64 KiB LDS budget) and dots every row against both
// before advancing, so a row's 144 B super-block is fetched once for two tokens. Each token keeps
// its own accumulator, its own k-ascending dp4a order and the same reduce_row_16 tree, and the
// epilogue is the same silu/sigmoid expression, so `lo`/`inj` are bit-identical to
// gr_norm_down_kernel.
template <bool Inject>
static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_down_ov2_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                            const BlockQ4K* __restrict__ w, int rows, int row_groups, int tokens,
                            float* __restrict__ xn, float* __restrict__ lo,
                            float* __restrict__ inj) {
    __shared__ GrQ8Block s_act[2][kActBlocks];
    __shared__ float s_red[kGrWaves];

    static_assert(sizeof(s_act) + sizeof(s_red) < 64 * 1024, "gr ov2 LDS budget");

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & (hip::kWaveSize - 1);
    const int wave        = tid >> 5;
    const int lane_in_row = lane & 15;
    const int slot        = (wave * kRowsPerWave) + (lane >> 4);
    const int t0          = static_cast<int>(blockIdx.x) * 2;
    const int group       = static_cast<int>(blockIdx.y);
    const int lo_rows     = rows - (Inject ? kInjectRows : 0);
    const bool has1       = t0 + 1 < tokens;

    // Both tokens of the pair are staged once; only row group 0 owns the FP32 `xn` copy. The loop
    // bound is CTA-uniform, so the block reduction barriers inside norm_streams stay convergent.
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        const int t = t0 + i;
        if (t >= tokens) break;
        float* xn_dst = (group == 0) ? (xn + static_cast<std::int64_t>(t) * kWidth) : nullptr;
        norm_streams(x + static_cast<std::int64_t>(t) * kWidth, hc_norm, xn_dst, s_act[i], s_red,
                     tid);
    }
    __syncthreads();

    const int my_rows = (rows - group + row_groups - 1) / row_groups;
    for (int base = 0; base < my_rows; base += kRowsPerPass) {
        const int idx    = base + slot;
        const bool valid = idx < my_rows;
        int row          = 0;
        float acc0       = 0.0f;
        float acc1       = 0.0f;
        if (valid) {
            row                = group + idx * row_groups;
            const BlockQ4K* rp = w + static_cast<std::int64_t>(row) * kBlocksPerRow;
            acc0               = q4k_row_dot(rp, s_act[0], lane_in_row);
            if (has1) acc1 = q4k_row_dot(rp, s_act[1], lane_in_row);
        }
        acc0 = reduce_row_16(acc0);
        acc1 = reduce_row_16(acc1);
        if (valid && lane_in_row == 0) {
            if (row < lo_rows) {
                lo[static_cast<std::int64_t>(t0) * lo_rows + row] = hip::silu(acc0 * 0.25f);
                if (has1) {
                    lo[static_cast<std::int64_t>(t0 + 1) * lo_rows + row] =
                        hip::silu(acc1 * 0.25f);
                }
            } else if constexpr (Inject) {
                inj[static_cast<std::int64_t>(t0) * kInjectRows + (row - lo_rows)] =
                    2.0f * hip::sigmoid(acc0 * 0.25f);
                if (has1) {
                    inj[static_cast<std::int64_t>(t0 + 1) * kInjectRows + (row - lo_rows)] =
                        2.0f * hip::sigmoid(acc1 * 0.25f);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q4_K up projection + GrMix. One block per (token, dim group): 32 groups of 8 lanes, one lane per
// 32-value sub-block of the single Q4_K super-block that forms a K = 256 row. `lo` (K = 256) is
// quantized once per block into the Q8_1 pair in LDS (8 blocks, 576 B) and every row reuses it, so
// a lane's 32-value dot is 16 dp4a instead of 32 scalar FMAs.
// ---------------------------------------------------------------------------------------------
constexpr int kUpThreads      = 256;
constexpr int kUpLanesPerRow  = 8;
constexpr int kUpDimsPerBlock = kUpThreads / kUpLanesPerRow;  // 32 dims in flight per block
constexpr int kUpBlocks       = kLowRank / kActBlockValues;   // 8 Q8_1 pair blocks

// Stage one 32-value block `w` of `lo` as a Q8_1 pair: lane `l` owns value w * 32 + l.
static __device__ __forceinline__ void gr_stage_lo_block(const float* __restrict__ lo_t,
                                                         GrQ8Block* __restrict__ s_lo, int w,
                                                         int l) {
    const int   idx = w * kActBlockValues + l;
    const float v   = lo_t[idx];
    float mx = fabsf(v);
    float sx = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(hip::kWaveMask, mx, off));
        sx += __shfl_xor_sync(hip::kWaveMask, sx, off);
    }
    const bool  live = mx >= 1e-20f;
    const float inv  = live ? (127.0f / mx) : 0.0f;
    int q1 = 0, q2 = 0;
    gr_quant_pair(v, inv, q1, q2);
    auto* p1 = reinterpret_cast<std::int8_t*>(&s_lo[w].q[l >> 2][0]) + (l & 3);
    auto* p2 = reinterpret_cast<std::int8_t*>(&s_lo[w].q[l >> 2][1]) + (l & 3);
    *p1 = static_cast<std::int8_t>(q1);
    *p2 = static_cast<std::int8_t>(q2);
    if (l == 0) {
        s_lo[w].d   = live ? (mx * (1.0f / 127.0f)) : 0.0f;
        s_lo[w].sum = sx;
    }
}

// Stage `lo` (256 values) as Q8_1 pairs: warp w owns block w, one lane per value.
static __device__ __forceinline__ void gr_stage_lo(const float* __restrict__ lo_t,
                                                   GrQ8Block* __restrict__ s_lo, int tid) {
    const int w = tid >> 5;
    const int l = tid & 31;
    if (w >= kUpBlocks) return;
    gr_stage_lo_block(lo_t, s_lo, w, l);
}

static __global__ void __launch_bounds__(kUpThreads)
    gr_up_mix_kernel(const BlockQ4K* __restrict__ up, const float* __restrict__ lo,
                     const float* __restrict__ xn, float* __restrict__ mix) {
    __shared__ GrQ8Block s_lo[kUpBlocks];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane8  = tid & (kUpLanesPerRow - 1);
    const int group  = tid / kUpLanesPerRow;
    const int c      = lane8 >> 1;
    const bool hi    = (lane8 & 1) != 0;
    const int sub    = 2 * c + (hi ? 1 : 0);
    const int t      = static_cast<int>(blockIdx.x);
    const int stride = kUpDimsPerBlock * static_cast<int>(gridDim.y);
    const float* lo_t = lo + static_cast<std::int64_t>(t) * kLowRank;
    const float* xn_t = xn + static_cast<std::int64_t>(t) * kWidth;

    gr_stage_lo(lo_t, s_lo, tid);
    __syncthreads();

    for (int d = static_cast<int>(blockIdx.y) * kUpDimsPerBlock + group; d < kHidden;
         d += stride) {
        float gate[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const BlockQ4K& b = up[static_cast<std::int64_t>(s) * kHidden + d];
            const float dall  = hip::f16_to_f32(b.d);
            const float dmin  = hip::f16_to_f32(b.dmin);
            std::uint8_t sc   = 0;
            std::uint8_t mn   = 0;
            hip::get_scale_min_k4(sub, b.scales, sc, mn);
            const GrQ8Block& a = s_lo[sub];
            const std::uint32_t* qw = reinterpret_cast<const std::uint32_t*>(b.qs + 32 * c);
            int i1 = 0;
            int i2 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t raw = load_vec<std::uint32_t>(qw + j);
                const int codes = static_cast<int>(hi ? ((raw >> 4) & 0x0f0f0f0fu)
                                                      : (raw & 0x0f0f0f0fu));
                const int2 qq = load_vec<int2>(&a.q[j][0]);
                i1 = __builtin_amdgcn_sudot4(true, codes, true, qq.x, i1, false);
                i2 = __builtin_amdgcn_sudot4(true, codes, true, qq.y, i2, false);
            }
            const float ds    = dall * static_cast<float>(sc) * a.d;
            const float ms    = dmin * static_cast<float>(mn);
            const float codes = static_cast<float>(i1) + (1.0f / 128.0f) * static_cast<float>(i2);
            gate[s] = hip::warp_sum_n<kUpLanesPerRow>(fmaf(ds, codes, -ms * a.sum));
        }
        if (lane8 == 0) {
            float mixed = 0.0f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                mixed = fmaf(hip::sigmoid(gate[s]), xn_t[s * kHidden + d], mixed);
            }
            mix[static_cast<std::int64_t>(t) * kHidden + d] = mixed * 0.25f;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_OV2_GR=1 (default OFF): T = 2..4 batched up projection + GrMix. The master geometry
// launches one workgroup per (token, dim group), so every token re-decodes the same 4 x 144 B
// super-blocks of one output dim. This variant stages every token's `lo` (256 Q8_1 pair values,
// Tokens x 576 B of LDS) and dots the dim's four decoded weight streams against all of them before
// advancing, cutting the up-mixer read T-fold. Per token the dp4a order (j ascending), the
// warp_sum_n<8> tree and the GrMix expression are identical, so `mix` is bit-identical to
// gr_up_mix_kernel.
template <int Tokens>
static __global__ void __launch_bounds__(kUpThreads)
    gr_up_mix_ov2_kernel(const BlockQ4K* __restrict__ up, const float* __restrict__ lo,
                         const float* __restrict__ xn, float* __restrict__ mix) {
    static_assert(Tokens >= 2 && Tokens <= 4, "gr ov2 up: tokens 2..4");
    __shared__ GrQ8Block s_lo[Tokens][kUpBlocks];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane8  = tid & (kUpLanesPerRow - 1);
    const int group  = tid / kUpLanesPerRow;
    const int c      = lane8 >> 1;
    const bool hi    = (lane8 & 1) != 0;
    const int sub    = 2 * c + (hi ? 1 : 0);
    const int stride = kUpDimsPerBlock * static_cast<int>(gridDim.y);
    const int w      = tid >> 5;
    const int l      = tid & 31;

    if (w < kUpBlocks) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            gr_stage_lo_block(lo + static_cast<std::int64_t>(t) * kLowRank, &s_lo[t][0], w, l);
        }
    }
    __syncthreads();

    for (int d = static_cast<int>(blockIdx.y) * kUpDimsPerBlock + group; d < kHidden;
         d += stride) {
        float gate[Tokens][kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const BlockQ4K& b = up[static_cast<std::int64_t>(s) * kHidden + d];
            const float dall  = hip::f16_to_f32(b.d);
            const float dmin  = hip::f16_to_f32(b.dmin);
            std::uint8_t sc   = 0;
            std::uint8_t mn   = 0;
            hip::get_scale_min_k4(sub, b.scales, sc, mn);
            const std::uint32_t* qw = reinterpret_cast<const std::uint32_t*>(b.qs + 32 * c);
            int i1[Tokens], i2[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) i1[t] = i2[t] = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t raw = load_vec<std::uint32_t>(qw + j);
                const int codes = static_cast<int>(hi ? ((raw >> 4) & 0x0f0f0f0fu)
                                                      : (raw & 0x0f0f0f0fu));
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const int2 qq = load_vec<int2>(&s_lo[t][sub].q[j][0]);
                    i1[t] = __builtin_amdgcn_sudot4(true, codes, true, qq.x, i1[t], false);
                    i2[t] = __builtin_amdgcn_sudot4(true, codes, true, qq.y, i2[t], false);
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float ds    = dall * static_cast<float>(sc) * s_lo[t][sub].d;
                const float ms    = dmin * static_cast<float>(mn);
                const float codes = static_cast<float>(i1[t]) + (1.0f / 128.0f) *
                                                                   static_cast<float>(i2[t]);
                gate[t][s] =
                    hip::warp_sum_n<kUpLanesPerRow>(fmaf(ds, codes, -ms * s_lo[t][sub].sum));
            }
        }
        if (lane8 == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float* xn_t = xn + static_cast<std::int64_t>(t) * kWidth;
                float mixed       = 0.0f;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    mixed = fmaf(hip::sigmoid(gate[t][s]), xn_t[s * kHidden + d], mixed);
                }
                mix[static_cast<std::int64_t>(t) * kHidden + d] = mixed * 0.25f;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Residual write of one block output into all four streams.
// ---------------------------------------------------------------------------------------------
constexpr int kPostThreads = 256;
constexpr int kPostPerThread = kHidden / kPostThreads;  // 8

static __global__ void __launch_bounds__(kPostThreads)
    gr_post_kernel(const float* __restrict__ block_out, const float* __restrict__ residual,
                   const float* __restrict__ inject, float* __restrict__ dst) {
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    const float w = inject[static_cast<std::int64_t>(t) * kStreams + s];
    const float* b = block_out + static_cast<std::int64_t>(t) * kHidden;
    const std::int64_t off = (static_cast<std::int64_t>(t) * kStreams + s) * kHidden;
    const float* r         = residual + off;
    float* o               = dst + off;
#pragma unroll
    for (int j = 0; j < kPostPerThread; j += 4) {
        const int d0   = tid * kPostPerThread + j;
        const float4 bv = hip::ld_f4(b + d0);
        const float4 rv = hip::ld_f4(r + d0);
        hip::st_f4(o + d0, make_float4(rv.x + bv.x * w, rv.y + bv.y * w, rv.z + bv.z * w,
                                       rv.w + bv.w * w));
    }
}

// ---------------------------------------------------------------------------------------------
// EXL3 split epilogue: raw 256-row down output + 4-row BF16 inject output -> lo / inj.
// ---------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(256)
    gr_split_exl3_kernel(const float* __restrict__ down_raw, const float* __restrict__ inject_raw,
                         float* __restrict__ lo, float* __restrict__ inj,
                         hip_bfloat16* __restrict__ lo_bf16,
                         const hip_bfloat16* __restrict__ inject = nullptr,
                         const hip_bfloat16* __restrict__ xn = nullptr) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int r    = static_cast<int>(blockIdx.y) * 256 + tid;
    if (inject != nullptr && xn != nullptr && inj != nullptr) {
        // Same lane-strided FMA chain and warp xor tree as gr_inject_bf16_kernel (warps 0..3,
        // one inject row per warp, lane stepping by 32 over the 8192 values).
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (warp < kInjectRows) {
            const hip_bfloat16* w = inject + static_cast<std::int64_t>(warp) * kWidth;
            const hip_bfloat16* x = xn + static_cast<std::int64_t>(t) * kWidth;
            float acc = 0.0f;
            for (int i = lane; i < kWidth; i += 32) {
                acc = fmaf(bf16_to_float_d(x[i]), bf16_to_float_d(w[i]), acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
            if (lane == 0) {
                const float v = acc * 0.25f;
                inj[static_cast<std::int64_t>(t) * kInjectRows + warp] =
                    2.0f / (1.0f + __expf(-v));
            }
        }
    } else if (r < kInjectRows && inject_raw != nullptr && inj != nullptr) {
        const float v = inject_raw[static_cast<std::int64_t>(t) * kInjectRows + r] * 0.25f;
        inj[static_cast<std::int64_t>(t) * kInjectRows + r] = 2.0f / (1.0f + __expf(-v));
    }
    if (r < kLowRank) {
        const float v = down_raw[static_cast<std::int64_t>(t) * kLowRank + r] * 0.25f;
        const float y = v / (1.0f + __expf(-v));
        lo[static_cast<std::int64_t>(t) * kLowRank + r] = y;
        if (lo_bf16 != nullptr) {
            lo_bf16[static_cast<std::int64_t>(t) * kLowRank + r] = hip_bfloat16(y);
        }
    }
}

static __global__ void __launch_bounds__(128)
    gr_inject_bf16_kernel(const hip_bfloat16* __restrict__ inject,
                          const hip_bfloat16* __restrict__ xn, float* __restrict__ y) {
    __shared__ hip_bfloat16 sxn[kWidth];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int t    = static_cast<int>(blockIdx.x);
    for (int i = static_cast<int>(threadIdx.x); i < kWidth; i += 128) {
        sxn[i] = xn[static_cast<std::int64_t>(t) * kWidth + i];
    }
    __syncthreads();
    if (warp < kInjectRows) {
        const hip_bfloat16* w = inject + static_cast<std::int64_t>(warp) * kWidth;
        float acc = 0.0f;
        for (int i = lane; i < kWidth; i += 32) {
            acc = fmaf(bf16_to_float_d(sxn[i]), bf16_to_float_d(w[i]), acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
        if (lane == 0) y[static_cast<std::int64_t>(t) * kStreams + warp] = acc;
    }
}

// Keep each lane's original stride-32 FMA chain, but distribute four
// different tokens across the waves and share each activation across the
// four projections in registers. No shared-memory staging or CTA barrier.
static __global__ void __launch_bounds__(128)
    gr_inject_ordered_kernel(const hip_bfloat16* __restrict__ inject,
                             const hip_bfloat16* __restrict__ xn, int tokens,
                             float* __restrict__ y) {
    static_assert(kInjectRows == 4 && kStreams == 4);
    const int lane = int(threadIdx.x) & 31;
    const int t = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (t >= tokens) return;
    const auto* x = xn + std::size_t(t) * kWidth;
    float acc[4] = {};
#pragma unroll 8
    for (int i = lane; i < kWidth; i += 32) {
        const float a = bf16_to_float_d(x[i]);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] = fmaf(a, bf16_to_float_d(inject[r * kWidth + i]), acc[r]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += __shfl_xor(acc[r], o);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) y[t * kStreams + r] = acc[r];
    }
}

// QWR_C14_GR_PREFILL=1 (default OFF): 8-token-per-CTA uint4 vectorized gr_inject_bf16 for prefill.
static __global__ void __launch_bounds__(128)
    gr_inject_bf16_prefill_kernel(const hip_bfloat16* __restrict__ inject,
                                  const hip_bfloat16* __restrict__ xn, std::int32_t tokens,
                                  float* __restrict__ y) {
    constexpr int kTileT = 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int t0   = static_cast<int>(blockIdx.x) * kTileT;
    if (warp >= kInjectRows) return;

    const hip_bfloat16* w = inject + static_cast<std::int64_t>(warp) * kWidth;
    float acc[kTileT];
#pragma unroll
    for (int r = 0; r < kTileT; ++r) acc[r] = 0.0f;

    for (int base = lane * 8; base < kWidth; base += 256) {
        const uint4 wv  = load_vec<uint4>(w + base);
        const float2 w0 = bf16x2_bits_to_float2(wv.x);
        const float2 w1 = bf16x2_bits_to_float2(wv.y);
        const float2 w2 = bf16x2_bits_to_float2(wv.z);
        const float2 w3 = bf16x2_bits_to_float2(wv.w);
#pragma unroll
        for (int r = 0; r < kTileT; ++r) {
            const int tr = t0 + r;
            if (tr < tokens) {
                const uint4 xv  = load_vec<uint4>(xn + static_cast<std::int64_t>(tr) * kWidth + base);
                const float2 x0 = bf16x2_bits_to_float2(xv.x);
                const float2 x1 = bf16x2_bits_to_float2(xv.y);
                const float2 x2 = bf16x2_bits_to_float2(xv.z);
                const float2 x3 = bf16x2_bits_to_float2(xv.w);
                acc[r] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[r]));
                acc[r] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[r]));
                acc[r] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[r]));
                acc[r] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[r]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kTileT; ++r) {
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor(acc[r], o);
        const int tr = t0 + r;
        if (lane == 0 && tr < tokens) {
            y[static_cast<std::int64_t>(tr) * kStreams + warp] = acc[r];
        }
    }
}

// QWR_C14_GR_PREFILL=1: fused float4 gr_mix + f32_to_bf16 (skips ws.mix FP32 DRAM round-trip).
static __global__ void __launch_bounds__(256)
    gr_mix_to_bf16_kernel(const float* __restrict__ gr_up, const float* __restrict__ xn,
                          hip_bfloat16* __restrict__ mix_out) {
    const int t  = static_cast<int>(blockIdx.y);
    const int d0 = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
    const float* ub = gr_up + static_cast<std::int64_t>(t) * kWidth + d0;
    const float* xb = xn + static_cast<std::int64_t>(t) * kWidth + d0;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 u4 = hip::ld_f4(ub + s * kHidden);
        const float4 x4 = hip::ld_f4(xb + s * kHidden);
        acc.x += (1.0f / (1.0f + __expf(-u4.x))) * x4.x;
        acc.y += (1.0f / (1.0f + __expf(-u4.y))) * x4.y;
        acc.z += (1.0f / (1.0f + __expf(-u4.z))) * x4.z;
        acc.w += (1.0f / (1.0f + __expf(-u4.w))) * x4.w;
    }
    const uint2 packed = make_uint2(pack_bf16x2(acc.x * 0.25f, acc.y * 0.25f),
                                    pack_bf16x2(acc.z * 0.25f, acc.w * 0.25f));
    store_vec<uint2>(mix_out + static_cast<std::int64_t>(t) * kHidden + d0, packed);
}

// ---------------------------------------------------------------------------------------------
// Fused EXL3 GR read (decode, T <= 8). See gr.h for the contract: each kernel below runs the
// arithmetic of the launches it replaces with the same operands and reduction order.
// ---------------------------------------------------------------------------------------------

// gr_norm + rot_rows(down): grid = tokens, 1024 threads. `norm_streams` keeps its blocking order;
// the BF16 copy it stages in LDS is what rot_rows would have read back, and the rotate writes the
// same f16 bits as rot_rows_kernel for every 128-wide chunk of the 8192-wide row.
static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_rot_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                       float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16,
                       const __half* __restrict__ suh, std::uint16_t* __restrict__ xr) {
    __shared__ float s_red[kGrWaves];
    __shared__ hip_bfloat16 s_xn[kWidth];
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    norm_streams(x + static_cast<std::int64_t>(t) * kWidth, hc_norm,
                 xn + static_cast<std::int64_t>(t) * kWidth, nullptr, s_red, tid,
                 xn_bf16 + static_cast<std::int64_t>(t) * kWidth, s_xn);
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int chunk = warp; chunk < kWidth / 128; chunk += kGrWaves) {
        const int idx = chunk * 128 + lane * 4;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = bf16_to_float_d(s_xn[idx + i]) * __half2float(suh[idx + i]);
        }
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr[static_cast<std::int64_t>(t) * kWidth + idx + i] = gr_f16_bits(__float2half_rn(v[i]));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// QWR_W12_RAIL_MIXBASE=1: the four residual streams of the decode norm+rotate are fully
// independent, but `gr_norm_rot_kernel` walks them serially inside ONE 1024-thread CTA (four block
// reductions, then one 8192-wide rotate over 32 warps), so a T = 1..8 GR read leaves all but
// `tokens` CUs idle for this stage. This variant keeps every per-stream reduction bit-identical
// (same 1024-thread CTA, same `norm_streams` mapping d0 = tid * 2 and the same `block_sum<kGrWaves>`
// tree) and splits the four streams over four CTAs, one per stream. The H128 rotate butterflies
// never cross a 128-value chunk and each stream is 2048 = 16 * 128 values wide, so a per-stream CTA
// rotates exactly the same chunks at the same global offsets: results are bit-identical.
__device__ __forceinline__ void norm_stream_one(const float* __restrict__ xt,
                                                const float* __restrict__ hc_norm,
                                                float* __restrict__ dst,
                                                hip_bfloat16* __restrict__ dst_bf16,
                                                hip_bfloat16* __restrict__ s_bf16, float* s_red,
                                                int tid) {
    const int d0 = tid * kPerStream;
    const float a = xt[d0];
    const float b = xt[d0 + 1];
    const float ss = hip::block_sum<kGrWaves>(fmaf(a, a, b * b), s_red);
    const float r  = rsqrtf(ss * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);
    const float n0 = a * r * hc_norm[d0];
    const float n1 = b * r * hc_norm[d0 + 1];
    dst[d0]          = n0;
    dst[d0 + 1]      = n1;
    dst_bf16[d0]     = hip_bfloat16(n0);
    dst_bf16[d0 + 1] = hip_bfloat16(n1);
    s_bf16[d0]       = hip_bfloat16(n0);
    s_bf16[d0 + 1]   = hip_bfloat16(n1);
}

static __global__ void __launch_bounds__(kGrThreads)
    gr_norm_rot_stream_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                              float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16,
                              const __half* __restrict__ suh, std::uint16_t* __restrict__ xr) {
    __shared__ float s_red[kGrWaves];
    __shared__ hip_bfloat16 s_xn[kHidden];
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    const std::int64_t off =
        static_cast<std::int64_t>(t) * kWidth + static_cast<std::int64_t>(s) * kHidden;
    norm_stream_one(x + off, hc_norm + static_cast<std::int64_t>(s) * kHidden, xn + off,
                    xn_bf16 + off, s_xn, s_red, tid);
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int c = warp; c < kHidden / 128; c += kGrWaves) {
        const int local = c * 128 + lane * 4;
        const int idx   = s * kHidden + local;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = bf16_to_float_d(s_xn[local + i]) * __half2float(suh[idx + i]);
        }
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr[static_cast<std::int64_t>(t) * kWidth + idx + i] = gr_f16_bits(__float2half_rn(v[i]));
        }
    }
}

// QWR_C14_GR_FAST=1 (default OFF): 256-thread (8-warp) float4-vectorized GR norm+rot kernel.
// Eliminates the 16 idle warps of the 1024-thread version, uses float4/uint4 coalesced accesses,
// and cuts LDS sync cost by 4x across all 80 GR blocks per round.
static __global__ void __launch_bounds__(256)
    gr_norm_rot_256_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                           float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16,
                           const __half* __restrict__ suh, std::uint16_t* __restrict__ xr) {
    __shared__ float s_red[8];
    __shared__ hip_bfloat16 s_xn[kHidden];
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    const std::int64_t off =
        static_cast<std::int64_t>(t) * kWidth + static_cast<std::int64_t>(s) * kHidden;
    const int d0 = tid * 8;
    const float* xt = x + off;
    const float* wn = hc_norm + static_cast<std::int64_t>(s) * kHidden;
    const float4 x0 = hip::ld_f4(xt + d0);
    const float4 x1 = hip::ld_f4(xt + d0 + 4);
    float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)));
    sq       = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, sq))));
    const float ss = hip::block_sum<8>(sq, s_red);
    const float r  = rsqrtf(ss * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);
    const float4 w0 = hip::ld_f4(wn + d0);
    const float4 w1 = hip::ld_f4(wn + d0 + 4);
    const float4 n0 = make_float4(x0.x * r * w0.x, x0.y * r * w0.y, x0.z * r * w0.z, x0.w * r * w0.w);
    const float4 n1 = make_float4(x1.x * r * w1.x, x1.y * r * w1.y, x1.z * r * w1.z, x1.w * r * w1.w);
    store_vec<float4>(xn + off + d0, n0);
    store_vec<float4>(xn + off + d0 + 4, n1);
    const uint4 b8 = make_uint4(pack_bf16x2(n0.x, n0.y), pack_bf16x2(n0.z, n0.w),
                                pack_bf16x2(n1.x, n1.y), pack_bf16x2(n1.z, n1.w));
    store_vec<uint4>(xn_bf16 + off + d0, b8);
    store_vec<uint4>(s_xn + d0, b8);
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int c = warp; c < kHidden / 128; c += 8) {
        const int local = c * 128 + lane * 4;
        const int idx   = s * kHidden + local;
        const uint2 xb  = load_vec<uint2>(s_xn + local);
        const uint2 sb  = load_vec<uint2>(suh + idx);
        const float2 xf0 = bf16x2_bits_to_float2(xb.x);
        const float2 xf1 = bf16x2_bits_to_float2(xb.y);
        const __half2 sh0 = *reinterpret_cast<const __half2*>(&sb.x);
        const __half2 sh1 = *reinterpret_cast<const __half2*>(&sb.y);
        float v[4];
        v[0] = xf0.x * __half2float(__low2half(sh0));
        v[1] = xf0.y * __half2float(__high2half(sh0));
        v[2] = xf1.x * __half2float(__low2half(sh1));
        v[3] = xf1.y * __half2float(__high2half(sh1));
        exl3::had128_wave_scaled(v, lane);
        const std::uint32_t p0 =
            static_cast<std::uint32_t>(gr_f16_bits(__float2half_rn(v[0]))) |
            (static_cast<std::uint32_t>(gr_f16_bits(__float2half_rn(v[1]))) << 16);
        const std::uint32_t p1 =
            static_cast<std::uint32_t>(gr_f16_bits(__float2half_rn(v[2]))) |
            (static_cast<std::uint32_t>(gr_f16_bits(__float2half_rn(v[3]))) << 16);
        store_vec<uint2>(xr + static_cast<std::int64_t>(t) * kWidth + idx, make_uint2(p0, p1));
    }
}

// QWR_W18_RESIDUAL=1: 512-thread (16-warp) stream kernel, one 128-value chunk per warp. Each
// thread owns four consecutive values, i.e. two adjacent threads of the original 1024-thread
// mapping. The two partials replay the original xor butterfly offsets 16,8,4,2 on both halves and
// finish with the offset-1 pair add, giving the exact same per-warp sum before the same ordered
// 32-wave scratch accumulation. Because a warp now owns a full 128-value chunk, the BF16-rounded
// values are rotated directly from registers: no s_xn LDS fill and no second CTA barrier. The
// remaining writes (Xn, Xn_bf16, xr) are the same values at the same offsets.
static __global__ void __launch_bounds__(512)
    gr_norm_rot_stream_w18_kernel(const float* __restrict__ x, const float* __restrict__ hc_norm,
                                  float* __restrict__ xn, hip_bfloat16* __restrict__ xn_bf16,
                                  const __half* __restrict__ suh, std::uint16_t* __restrict__ xr) {
    __shared__ float s_red[kGrWaves];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t    = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y);
    const int d0   = tid * 4;
    const std::int64_t off =
        static_cast<std::int64_t>(t) * kWidth + static_cast<std::int64_t>(s) * kHidden;
    const float4 xv = load_vec<float4>(x + off + d0);
    const float4 wv = load_vec<float4>(hc_norm + static_cast<std::int64_t>(s) * kHidden + d0);

    // c0/c1 are the original partials of threads 2j and 2j+1. Offsets 8,4,2,1 on lane bits
    // correspond to original offsets 16,8,4,2; c0+c1 is the original final offset-1 add.
    float c0 = fmaf(xv.x, xv.x, xv.y * xv.y);
    float c1 = fmaf(xv.z, xv.z, xv.w * xv.w);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        c0 += __shfl_xor_sync(hip::kWaveMask, c0, o);
        c1 += __shfl_xor_sync(hip::kWaveMask, c1, o);
    }
    if ((lane & 15) == 0) s_red[(warp << 1) + (lane >> 4)] = c0 + c1;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kGrWaves; ++w) total += s_red[w];
    const float r  = rsqrtf(total * (1.0f / static_cast<float>(kHidden)) + dims::kRmsEps);
    const float n0 = xv.x * r * wv.x;
    const float n1 = xv.y * r * wv.y;
    const float n2 = xv.z * r * wv.z;
    const float n3 = xv.w * r * wv.w;
    store_vec<float4>(xn + off + d0, make_float4(n0, n1, n2, n3));

    const std::uint16_t h0 = bf16_bits_of(n0);
    const std::uint16_t h1 = bf16_bits_of(n1);
    const std::uint16_t h2 = bf16_bits_of(n2);
    const std::uint16_t h3 = bf16_bits_of(n3);
    const std::uint32_t p01 =
        static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16);
    const std::uint32_t p23 =
        static_cast<std::uint32_t>(h2) | (static_cast<std::uint32_t>(h3) << 16);
    store_vec<uint2>(xn_bf16 + off + d0, make_uint2(p01, p23));

    const int idx = s * kHidden + d0;
    const uint2 sb  = load_vec<uint2>(suh + idx);
    const __half2 sh0 = *reinterpret_cast<const __half2*>(&sb.x);
    const __half2 sh1 = *reinterpret_cast<const __half2*>(&sb.y);
    float v[4];
    v[0] = bf16_to_float_d(bf16_dev_from_bits(h0)) * __half2float(__low2half(sh0));
    v[1] = bf16_to_float_d(bf16_dev_from_bits(h1)) * __half2float(__high2half(sh0));
    v[2] = bf16_to_float_d(bf16_dev_from_bits(h2)) * __half2float(__low2half(sh1));
    v[3] = bf16_to_float_d(bf16_dev_from_bits(h3)) * __half2float(__high2half(sh1));
    exl3::had128_wave_scaled(v, lane);
    const std::uint16_t o0 = gr_f16_bits(__float2half_rn(v[0]));
    const std::uint16_t o1 = gr_f16_bits(__float2half_rn(v[1]));
    const std::uint16_t o2 = gr_f16_bits(__float2half_rn(v[2]));
    const std::uint16_t o3 = gr_f16_bits(__float2half_rn(v[3]));
    const std::uint32_t q01 =
        static_cast<std::uint32_t>(o0) | (static_cast<std::uint32_t>(o1) << 16);
    const std::uint32_t q23 =
        static_cast<std::uint32_t>(o2) | (static_cast<std::uint32_t>(o3) << 16);
    store_vec<uint2>(xr + static_cast<std::int64_t>(t) * kWidth + idx, make_uint2(q01, q23));
}

// QWR_W18_RESIDUAL=1: one launch for the down epilogue + inject + up rotate. Lo warps keep the
// exact ASTRA_GR independent representation (one 128-wide chunk per warp). Inject warps are grouped
// by stream so all T token warps of a stream share that stream's BF16 weight rows through the same
// CTA L1; each warp walks the same lane-stride-32 FMA chain and xor tree as the ordered kernel.
static __global__ void __launch_bounds__(256)
    gr_split_exl3_rot_w18_kernel(const float* __restrict__ part, int slices,
                                 const __half* __restrict__ svh,
                                 const hip_bfloat16* __restrict__ inject,
                                 const hip_bfloat16* __restrict__ xn,
                                 const __half* __restrict__ suh_up, float* __restrict__ lo,
                                 hip_bfloat16* __restrict__ lo_bf16, float* __restrict__ inj_raw,
                                 float* __restrict__ inj, std::uint16_t* __restrict__ xr_up,
                                 int tokens) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid  = static_cast<int>(blockIdx.x);

    if (bid < 2 * tokens) {
        if (warp != 0) return;
        const int t     = bid >> 1;
        const int chunk = (bid & 1) * 128;
        float v[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int s = 0; s < slices; ++s) {
            const float* p = part + (static_cast<std::int64_t>(s) * tokens + t) * kLowRank +
                             chunk + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += p[i];
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + chunk;
        hip_bfloat16 bf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx  = chunk + lane * 4 + i;
            const float y  = v[i] * __half2float(sv[lane * 4 + i]);
            const float vv = y * 0.25f;
            const float s_val = vv / (1.0f + __expf(-vv));
            if (lo != nullptr) lo[static_cast<std::int64_t>(t) * kLowRank + idx] = s_val;
            bf[i] = hip_bfloat16(s_val);
            if (lo_bf16 != nullptr) {
                lo_bf16[static_cast<std::int64_t>(t) * kLowRank + idx] = bf[i];
            }
        }
        const int uidx = chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = bf16_to_float_d(bf[i]) * __half2float(suh_up[uidx + i]);
        }
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr_up[static_cast<std::int64_t>(t) * kLowRank + uidx + i] =
                gr_f16_bits(__float2half_rn(v[i]));
        }
        return;
    }

    const int group = tokens < 4 ? tokens : 4;
    const int ib    = bid - 2 * tokens;
    const int s     = ib % kStreams;
    const int g     = ib / kStreams;
    const int t     = g * group + warp;
    if (t >= tokens || warp >= group) return;
    const hip_bfloat16* xrow = xn + static_cast<std::int64_t>(t) * kWidth;
    const hip_bfloat16* w    = inject + static_cast<std::int64_t>(s) * kWidth;
    float acc                = 0.0f;
#pragma unroll 32
    for (int i = lane; i < kWidth; i += 32) {
        acc = fmaf(bf16_to_float_d(xrow[i]), bf16_to_float_d(w[i]), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) {
        if (inj_raw != nullptr) inj_raw[static_cast<std::int64_t>(t) * kStreams + s] = acc;
        const float vv = acc * 0.25f;
        inj[static_cast<std::int64_t>(t) * kStreams + s] = 2.0f / (1.0f + __expf(-vv));
    }
}

// QWR_W18_RESIDUAL=1: one 32-lane block per (token, 128-column chunk). A single warp now computes
// all four streams of its chunk, so the stream gate values stay in registers and are consumed in
// the exact 0..3 accumulation order of the original kernel. This removes the sy[4][128] LDS
// transpose, the CTA barrier, four-fold warp duplication, and vectorizes the part/xn loads; all FP
// operations and their order per mix element are unchanged.
static __global__ void __launch_bounds__(32)
    gr_mix_exl3_up_w18_kernel(const float* __restrict__ part, int slices,
                              const __half* __restrict__ svh, const float* __restrict__ xn,
                              float* __restrict__ gr_up, hip_bfloat16* __restrict__ mix,
                              int tokens) {
    const int t      = static_cast<int>(blockIdx.x);
    const int dchunk = static_cast<int>(blockIdx.y) * 128;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    float m[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int col = s * kHidden + dchunk;
        float v[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int sl = 0; sl < slices; ++sl) {
            const float* p =
                part + (static_cast<std::int64_t>(sl) * tokens + t) * kWidth + col + lane * 4;
            const float4 pv = load_vec<float4>(p);
            v[0] += pv.x;
            v[1] += pv.y;
            v[2] += pv.z;
            v[3] += pv.w;
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col;
        const float4 xv  = load_vec<float4>(xn + static_cast<std::int64_t>(t) * kWidth + col +
                                           lane * 4);
        const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c  = lane * 4 + i;
            const float y = v[i] * __half2float(sv[c]);
            if (gr_up != nullptr) gr_up[static_cast<std::int64_t>(t) * kWidth + col + c] = y;
            m[i] += (1.0f / (1.0f + __expf(-y))) * xs[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        mix[static_cast<std::int64_t>(t) * kHidden + dchunk + lane * 4 + i] =
            hip_bfloat16(0.25f * m[i]);
    }
}

// out_had(down) + gr_inject_bf16 + gr_split_exl3 + rot_rows(up): one 256-thread block per token.
// Warps 0-1 own the two 128-wide chunks of the 256-row down output (sum over slices, H128, svh,
// silu, BF16 round, then the up rotate of their own chunk), warps 4-7 own the four inject rows.
template <bool Vec, bool Independent = false, bool VecInject = false>
static __global__ void __launch_bounds__(256)
    gr_split_exl3_rot_kernel(const float* __restrict__ part, int slices,
                             const __half* __restrict__ svh,
                             const hip_bfloat16* __restrict__ inject,
                             const hip_bfloat16* __restrict__ xn, const __half* __restrict__ suh_up,
                             float* __restrict__ lo, hip_bfloat16* __restrict__ lo_bf16,
                             float* __restrict__ inj_raw, float* __restrict__ inj,
                             std::uint16_t* __restrict__ xr_up) {
    __shared__ hip_bfloat16 sxn[Independent ? 1 : kWidth];
    const int t      = static_cast<int>(blockIdx.x);
    const int tokens = static_cast<int>(gridDim.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = Independent ? int(blockIdx.y) + (blockIdx.y >= 2 ? 2 : 0) : tid >> 5;

    const hip_bfloat16* xrow = xn + static_cast<std::int64_t>(t) * kWidth;
    if constexpr (!Independent) {
        for (int i = tid; i < kWidth; i += 256) sxn[i] = xrow[i];
        __syncthreads();
    }

    if (warp < kLowRank / 128) {
        const int chunk = warp * 128;
        // out_had_kernel: fixed slice order partial sum, then H128 * svh (same 4-wide unroll: the
        // additions still run s = 0 .. slices-1 in order, only the loads overlap).
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Vec) {
            // QWR_W12_OV2_GR=1: the four slice partials of one lane are one 16 B aligned float4
            // (kLowRank = 256), so each slice is a single vector load. Add order unchanged.
            const float* p0 = part + static_cast<std::int64_t>(t) * kLowRank + chunk + lane * 4;
            const std::int64_t sstride = static_cast<std::int64_t>(tokens) * kLowRank;
            float4 a4                  = hip::ld_f4(p0);
            for (int s = 1; s < slices; ++s) {
                const float4 pv = hip::ld_f4(p0 + static_cast<std::int64_t>(s) * sstride);
                a4.x += pv.x;
                a4.y += pv.y;
                a4.z += pv.z;
                a4.w += pv.w;
            }
            v[0] = a4.x;
            v[1] = a4.y;
            v[2] = a4.z;
            v[3] = a4.w;
        } else {
#pragma unroll 4
            for (int s = 0; s < slices; ++s) {
                const float* p = part + (static_cast<std::int64_t>(s) * tokens + t) * kLowRank +
                                 chunk + lane * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += p[i];
            }
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + chunk;
        hip_bfloat16 bf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = chunk + lane * 4 + i;
            const float y = v[i] * __half2float(sv[lane * 4 + i]);
            // gr_split_exl3: silu(y / 4), exact same expression.
            const float vv = y * 0.25f;
            const float s  = vv / (1.0f + __expf(-vv));
            if (lo != nullptr) lo[static_cast<std::int64_t>(t) * kLowRank + idx] = s;
            bf[i] = hip_bfloat16(s);
            if (lo_bf16 != nullptr) {
                lo_bf16[static_cast<std::int64_t>(t) * kLowRank + idx] = bf[i];
            }
        }
        // rot_rows(up) on this lane's own four BF16 values (same chunk), then H128.
        const int uidx = chunk + lane * 4;   // kLowRank == 256, so the chunk offset is the k offset
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = bf16_to_float_d(bf[i]) * __half2float(suh_up[uidx + i]);
        }
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr_up[static_cast<std::int64_t>(t) * kLowRank + uidx + i] =
                gr_f16_bits(__float2half_rn(v[i]));
        }
    }

    if (warp >= 4) {
        const int s                             = warp - 4;
        const hip_bfloat16* w                   = inject + static_cast<std::int64_t>(s) * kWidth;
        float acc                               = 0.0f;
        if constexpr (VecInject) {
            // QWR_C14_GR_FAST=1: 16 B coalesced uint4 loads (8 BF16/iter -> 32 iters vs 256).
#pragma unroll 8
            for (int i = lane * 8; i < kWidth; i += 32 * 8) {
                const uint4 xv = load_vec<uint4>(xrow + i);
                const uint4 wv = load_vec<uint4>(w + i);
                const float2 x0 = bf16x2_bits_to_float2(xv.x), w0 = bf16x2_bits_to_float2(wv.x);
                const float2 x1 = bf16x2_bits_to_float2(xv.y), w1 = bf16x2_bits_to_float2(wv.y);
                const float2 x2 = bf16x2_bits_to_float2(xv.z), w2 = bf16x2_bits_to_float2(wv.z);
                const float2 x3 = bf16x2_bits_to_float2(xv.w), w3 = bf16x2_bits_to_float2(wv.w);
                acc = fmaf(x0.x, w0.x, acc);
                acc = fmaf(x0.y, w0.y, acc);
                acc = fmaf(x1.x, w1.x, acc);
                acc = fmaf(x1.y, w1.y, acc);
                acc = fmaf(x2.x, w2.x, acc);
                acc = fmaf(x2.y, w2.y, acc);
                acc = fmaf(x3.x, w3.x, acc);
                acc = fmaf(x3.y, w3.y, acc);
            }
        } else if constexpr (Independent) {
            // Same 256 FMAs per lane in the same order. Broadcast the hot
            // activation from cache, without a 16 KiB LDS fill or CTA barrier.
#pragma unroll 32
            for (int i = lane; i < kWidth; i += 32) {
                acc = fmaf(bf16_to_float_d(xrow[i]), bf16_to_float_d(w[i]), acc);
            }
        } else {
            for (int i = lane; i < kWidth; i += 32) {
                acc = fmaf(bf16_to_float_d(sxn[i]), bf16_to_float_d(w[i]), acc);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
        if (lane == 0) {
            if (inj_raw != nullptr) inj_raw[static_cast<std::int64_t>(t) * kStreams + s] = acc;
            const float vv = acc * 0.25f;
            inj[static_cast<std::int64_t>(t) * kStreams + s] = 2.0f / (1.0f + __expf(-vv));
        }
    }
}

// out_had(up) + dflash_gr_mix + f32_to_bf16: one 128-thread block per (token, 128 d-values).
// Warp s folds the four stream chunks of the up output, stages them, and 128 threads then run the
// exact GrMix expression (stream order 0..3) and store the BF16 result.
template <bool Vec>
static __global__ void __launch_bounds__(128)
    gr_mix_exl3_up_kernel(const float* __restrict__ part, int slices,
                          const __half* __restrict__ svh, const float* __restrict__ xn,
                          float* __restrict__ gr_up, hip_bfloat16* __restrict__ mix) {
    __shared__ float sy[kStreams][128];
    const int t      = static_cast<int>(blockIdx.x);
    const int tokens = static_cast<int>(gridDim.x);
    const int dchunk = static_cast<int>(blockIdx.y) * 128;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;   // stream
    const int col    = warp * kHidden + dchunk;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (Vec) {
        // QWR_W12_OV2_GR=1: one lane's four slice partials are a contiguous, 16 B aligned float4,
        // so the slice sum is one vector load per slice instead of four scalar loads. The additions
        // still run s = 0, 1, ... in order, element by element, so the value is unchanged.
        const float* p0 = part + static_cast<std::int64_t>(t) * kWidth + col + lane * 4;
        const std::int64_t sstride = static_cast<std::int64_t>(tokens) * kWidth;
        float4 a4                  = hip::ld_f4(p0);
        for (int s = 1; s < slices; ++s) {
            const float4 pv = hip::ld_f4(p0 + static_cast<std::int64_t>(s) * sstride);
            a4.x += pv.x;
            a4.y += pv.y;
            a4.z += pv.z;
            a4.w += pv.w;
        }
        v[0] = a4.x;
        v[1] = a4.y;
        v[2] = a4.z;
        v[3] = a4.w;
    } else {
        for (int s = 0; s < slices; ++s) {
            const float* p =
                part + (static_cast<std::int64_t>(s) * tokens + t) * kWidth + col + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += p[i];
        }
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c   = lane * 4 + i;
        const float y = v[i] * __half2float(sv[c]);
        if (gr_up != nullptr) gr_up[static_cast<std::int64_t>(t) * kWidth + col + c] = y;
        sy[warp][c] = y;
    }
    __syncthreads();

    const int d = dchunk + static_cast<int>(threadIdx.x);
    float m     = 0.0f;
    for (int s = 0; s < kStreams; ++s) {
        const int r   = s * kHidden + d;
        const float x = xn[static_cast<std::int64_t>(t) * kWidth + r];
        m += (1.0f / (1.0f + __expf(-sy[s][threadIdx.x]))) * x;
    }
    mix[static_cast<std::int64_t>(t) * kHidden + d] = hip_bfloat16(0.25f * m);
}

}  // namespace

void gr_inject_bf16(const hip_bfloat16* inject, const hip_bfloat16* xn, std::int32_t tokens,
                    float* y, hipStream_t stream) {
    constexpr const char* kOp = "gr_inject_bf16";
    require(tokens >= 1, kOp, "tokens must be positive");
    require(inject != nullptr && xn != nullptr && y != nullptr, kOp, "null pointer");
    static const bool c14_gr_prefill = [] {
        const char* v = std::getenv("QWR_C14_GR_PREFILL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    static const bool ordered = [] {
        const char* v = std::getenv("QWR_ASTRA_GR_ORDER");
        return v && std::atoi(v) == 1;
    }();
    if (ordered && tokens >= 16) {
        gr_inject_ordered_kernel<<<(tokens + 3) / 4, 128, 0, stream>>>(inject, xn, tokens, y);
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    if (c14_gr_prefill && tokens >= 16 && aligned(inject, 16) && aligned(xn, 16)) {
        const unsigned grid = static_cast<unsigned>((tokens + 7) / 8);
        gr_inject_bf16_prefill_kernel<<<grid, 128, 0, stream>>>(inject, xn, tokens, y);
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    gr_inject_bf16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(inject, xn, y);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_mix_to_bf16(const float* gr_up, const float* Xn, std::int32_t tokens,
                    hip_bfloat16* mix_out, hipStream_t stream) {
    constexpr const char* kOp = "gr_mix_to_bf16";
    require(tokens >= 1, kOp, "tokens must be positive");
    require(gr_up != nullptr && Xn != nullptr && mix_out != nullptr, kOp, "null pointer");
    const dim3 grid(static_cast<unsigned>(kHidden / (256 * 4)), static_cast<unsigned>(tokens));
    gr_mix_to_bf16_kernel<<<grid, 256, 0, stream>>>(gr_up, Xn, mix_out);
    QWR_HIP_CHECK(hipGetLastError());
}

static __global__ void __launch_bounds__(128)
    gr_gate_f32_kernel(const float* __restrict__ w, const hip_bfloat16* __restrict__ x,
                       float* __restrict__ y) {
    __shared__ hip_bfloat16 sxn[kHidden];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int t    = static_cast<int>(blockIdx.x);
    for (int i = static_cast<int>(threadIdx.x); i < kHidden; i += 128) {
        sxn[i] = x[static_cast<std::int64_t>(t) * kHidden + i];
    }
    __syncthreads();
    if (warp == 0) {
        float acc = 0.0f;
        for (int i = lane; i < kHidden; i += 32) {
            acc = fmaf(bf16_to_float_d(sxn[i]), w[i], acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
        if (lane == 0) y[t] = acc;
    }
}

void gr_gate_f32(const float* w, const hip_bfloat16* x, std::int32_t tokens, float* y,
                 hipStream_t stream) {
    constexpr const char* kOp = "gr_gate_f32";
    require(tokens >= 1, kOp, "tokens must be positive");
    require(w != nullptr && x != nullptr && y != nullptr, kOp, "null pointer");
    gr_gate_f32_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(w, x, y);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm, float* Xn,
             hipStream_t stream, hip_bfloat16* Xn_bf16) {
    constexpr const char* kOp = "gr_norm";
    require(tokens >= 1, kOp, "tokens must be positive");
    require(X != nullptr && hc_norm != nullptr && Xn != nullptr, kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16), kOp,
            "pointers must be 16-byte aligned");
    gr_norm_kernel<<<tokens, kGrThreads, 0, stream>>>(X, hc_norm, Xn, Xn_bf16);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const void* down_inject_q4k, std::int32_t down_rows, std::int32_t row_groups,
                  float* Xn, float* lo, float* inj, hipStream_t stream) {
    constexpr const char* kOp = "gr_norm_down";
    require(tokens >= 1 && tokens <= kGrMaxTokens, kOp, "tokens must be in [1, 16]");
    require(down_rows == kLowRank || down_rows == kDownRows, kOp,
            "down_rows must be 256 (head mixer) or 260 (trunk mixer)");
    require(X != nullptr && hc_norm != nullptr && down_inject_q4k != nullptr && Xn != nullptr &&
                lo != nullptr,
            kOp, "null pointer");
    require(down_rows != kDownRows || inj != nullptr, kOp, "the 260-row mixer writes inject");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(down_inject_q4k, 16) &&
                aligned(Xn, 16) && aligned(lo, 16) && (down_rows == kLowRank || aligned(inj, 16)),
            kOp, "pointers must be 16-byte aligned");
    if (row_groups <= 0) row_groups = tokens <= 2 ? 4 : 1;
    require(row_groups >= 1 && row_groups <= 4, kOp, "row_groups must be in [1, 4]");
    // A workgroup walks 64 rows per pass, so one group per 64 rows is the widest split that never
    // idles a lane: 260 rows -> 5 groups (one pass each) instead of 4 groups (two passes, the
    // second with a single live row). It also lifts T = 8 from 8 to 40 resident workgroups.
    const int groups = std::max(row_groups, (down_rows + kRowsPerPass - 1) / kRowsPerPass);
    const auto* w = static_cast<const BlockQ4K*>(down_inject_q4k);
    if (ov2_gr_rows(tokens)) {
        // QWR_W12_OV2_GR=1: two tokens per workgroup, so the 260-row Q4_K matrix is streamed
        // ceil(T/2) times instead of T times. The row split stays at >= 5 groups (one 64-row pass
        // each) and widens to 16 CTAs per token pair so the DRAM knee stays busy.
        const int pairs   = (tokens + 1) / 2;
        const int ogroups = std::max(5, 16 / pairs);
        const dim3 ogrid(static_cast<unsigned>(pairs), static_cast<unsigned>(ogroups));
        if (down_rows == kDownRows) {
            gr_norm_down_ov2_kernel<true><<<ogrid, kGrThreads, 0, stream>>>(
                X, hc_norm, w, down_rows, ogroups, tokens, Xn, lo, inj);
        } else {
            gr_norm_down_ov2_kernel<false><<<ogrid, kGrThreads, 0, stream>>>(
                X, hc_norm, w, down_rows, ogroups, tokens, Xn, lo, inj);
        }
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(groups));
    if (down_rows == kDownRows) {
        gr_norm_down_kernel<true><<<grid, kGrThreads, 0, stream>>>(X, hc_norm, w, down_rows, groups,
                                                                   Xn, lo, inj);
    } else {
        gr_norm_down_kernel<false><<<grid, kGrThreads, 0, stream>>>(X, hc_norm, w, down_rows, groups,
                                                                    Xn, lo, inj);
    }
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_up_mix(const void* up_q4k, const float* lo, const float* Xn, float* mix,
               std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gr_up_mix";
    require(tokens >= 1 && tokens <= kGrMaxTokens, kOp, "tokens must be in [1, 16]");
    require(up_q4k != nullptr && lo != nullptr && Xn != nullptr && mix != nullptr, kOp,
            "null pointer");
    require(aligned(up_q4k, 16) && aligned(lo, 16) && aligned(Xn, 16) && aligned(mix, 16), kOp,
            "pointers must be 16-byte aligned");
    // One workgroup per (token, dim group): 32 dims are in flight per block, so the default 8
    // workgroups at T = 8 only ever busied 8 of the 60 CUs. Widen the split to fill the device.
    if (ov2_gr_rows(tokens)) {
        // QWR_W12_OV2_GR=1: every token shares one weight stream per output dim (one workgroup now
        // covers all T rows) and the dim split is widened to the full 2048 / 32 = 64 groups.
        const int groups =
            std::min(kHidden / kUpDimsPerBlock, std::max(4, 128 / static_cast<int>(tokens)));
        const dim3 grid(1u, static_cast<unsigned>(groups));
        const auto* w = static_cast<const BlockQ4K*>(up_q4k);
        switch (tokens) {
        case 2: gr_up_mix_ov2_kernel<2><<<grid, kUpThreads, 0, stream>>>(w, lo, Xn, mix); break;
        case 3: gr_up_mix_ov2_kernel<3><<<grid, kUpThreads, 0, stream>>>(w, lo, Xn, mix); break;
        default: gr_up_mix_ov2_kernel<4><<<grid, kUpThreads, 0, stream>>>(w, lo, Xn, mix); break;
        }
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    const int groups = std::max(tokens <= 2 ? 4 : 1, std::min(16, 128 / tokens));
    const auto* w    = static_cast<const BlockQ4K*>(up_q4k);
    gr_up_mix_kernel<<<dim3(static_cast<unsigned>(tokens), static_cast<unsigned>(groups)),
                       kUpThreads, 0, stream>>>(w, lo, Xn, mix);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_post(const float* block_out, const float* residual, const float* inject, float* dst,
             std::int32_t tokens, hipStream_t stream) {
    constexpr const char* kOp = "gr_post";
    require(tokens >= 1 && tokens <= kGrMaxTokens, kOp, "tokens must be in [1, 16]");
    require(block_out != nullptr && residual != nullptr && inject != nullptr && dst != nullptr, kOp,
            "null pointer");
    require(aligned(block_out, 16) && aligned(residual, 16) && aligned(inject, 16) &&
                aligned(dst, 16),
            kOp, "pointers must be 16-byte aligned");
    gr_post_kernel<<<dim3(static_cast<unsigned>(tokens), kStreams), kPostThreads, 0, stream>>>(
        block_out, residual, inject, dst);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_split_exl3(const float* down_raw, const float* inject_raw, std::int32_t tokens, float* lo,
                   float* inj, hipStream_t stream, hip_bfloat16* lo_bf16) {
    constexpr const char* kOp = "gr_split_exl3";
    static const int limit = [] {
        const char* v = std::getenv("QWR_ASTRA_LONG_CHUNK");
        return v && std::atoi(v) == 1 ? 2048 : 512;
    }();
    require(tokens >= 1 && tokens <= limit, kOp, "tokens outside configured prefill range");
    require(down_raw != nullptr && lo != nullptr, kOp, "null pointer");
    require(inject_raw == nullptr || inj != nullptr, kOp, "inject output is required");
    const dim3 grid(static_cast<unsigned>(tokens), 1);
    gr_split_exl3_kernel<<<grid, 256, 0, stream>>>(down_raw, inject_raw, lo, inj, lo_bf16);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_split_exl3_inject(const float* down_raw, const hip_bfloat16* inject,
                          const hip_bfloat16* xn_bf16, std::int32_t tokens, float* lo, float* inj,
                          hip_bfloat16* lo_bf16, hipStream_t stream) {
    constexpr const char* kOp = "gr_split_exl3_inject";
    static const int limit = [] {
        const char* v = std::getenv("QWR_ASTRA_LONG_CHUNK");
        return v && std::atoi(v) == 1 ? 2048 : 512;
    }();
    require(tokens >= 1 && tokens <= limit, kOp, "tokens outside configured prefill range");
    require(down_raw != nullptr && inject != nullptr && xn_bf16 != nullptr && lo != nullptr &&
                inj != nullptr,
            kOp, "null pointer");
    const dim3 grid(static_cast<unsigned>(tokens), 1);
    gr_split_exl3_kernel<<<grid, 256, 0, stream>>>(down_raw, nullptr, lo, inj, lo_bf16, inject,
                                                   xn_bf16);
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_norm_inject_dense(const float* X, std::int32_t tokens, const float* hc_norm,
                          const hip_bfloat16* inject, float* Xn, hip_bfloat16* Xn_bf16,
                          float* inj_raw, float* inj_final, hipStream_t stream) {
    constexpr const char* kOp = "gr_norm_inject_dense";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(X != nullptr && hc_norm != nullptr && inject != nullptr && Xn != nullptr &&
                Xn_bf16 != nullptr && inj_raw != nullptr && inj_final != nullptr,
            kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16) && aligned(Xn_bf16, 16),
            kOp, "pointers must be 16-byte aligned");
    gr_norm_inject_kernel<<<static_cast<unsigned>(tokens), kGrThreads, 0, stream>>>(
        X, hc_norm, Xn, Xn_bf16, inject, inj_raw, inj_final);
    QWR_HIP_CHECK(hipGetLastError());
}

// QWR_W12_RAIL_MIXBASE=1 (default OFF): master opt-in for the w12/mix GR stream split + the
// deep-GEMV refill advance. Unset or 0 leaves every master launch untouched.
bool rail_mixbase_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_W12_RAIL_MIXBASE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

bool c14_gr_fast_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_C14_GR_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

void gr_norm_rot_exl3(const float* X, std::int32_t tokens, const float* hc_norm, float* Xn,
                      hip_bfloat16* Xn_bf16, const __half* down_suh, std::uint16_t* xr,
                      hipStream_t stream) {
    constexpr const char* kOp = "gr_norm_rot_exl3";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(X != nullptr && hc_norm != nullptr && Xn != nullptr && Xn_bf16 != nullptr &&
                down_suh != nullptr && xr != nullptr,
            kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16) && aligned(Xn_bf16, 2) &&
                aligned(down_suh, 2) && aligned(xr, 2),
            kOp, "pointers must be aligned");
    if (w18_residual_enabled() && aligned(Xn_bf16, 8) && aligned(down_suh, 8) &&
        aligned(xr, 8)) {
        gr_norm_rot_stream_w18_kernel<<<dim3(static_cast<unsigned>(tokens), kStreams), 512, 0,
                                        stream>>>(X, hc_norm, Xn, Xn_bf16, down_suh, xr);
    } else if (c14_gr_fast_enabled() && aligned(Xn_bf16, 16) && aligned(down_suh, 8) && aligned(xr, 8)) {
        gr_norm_rot_256_kernel<<<dim3(static_cast<unsigned>(tokens), kStreams), 256, 0, stream>>>(
            X, hc_norm, Xn, Xn_bf16, down_suh, xr);
    } else if (rail_mixbase_enabled()) {
        gr_norm_rot_stream_kernel<<<dim3(static_cast<unsigned>(tokens), kStreams), kGrThreads, 0,
                                    stream>>>(X, hc_norm, Xn, Xn_bf16, down_suh, xr);
    } else {
        gr_norm_rot_kernel<<<static_cast<unsigned>(tokens), kGrThreads, 0, stream>>>(
            X, hc_norm, Xn, Xn_bf16, down_suh, xr);
    }
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_split_exl3_rot(const float* part, std::int32_t slices, const __half* svh,
                       const hip_bfloat16* inject, const hip_bfloat16* Xn_bf16,
                       const __half* up_suh, std::int32_t tokens, float* lo,
                       hip_bfloat16* lo_bf16, float* inj_raw, float* inj, std::uint16_t* xr_up,
                       hipStream_t stream) {
    constexpr const char* kOp = "gr_split_exl3_rot";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(slices >= 1, kOp, "slices must be positive");
    require(part != nullptr && svh != nullptr && inject != nullptr && Xn_bf16 != nullptr &&
                up_suh != nullptr && lo != nullptr && inj_raw != nullptr && inj != nullptr &&
                xr_up != nullptr,
            kOp, "null pointer");
    static const bool gr_nowrite = [] {
        const char* v = std::getenv("QWR_SUP12_GR_NOWRITE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    float* lo_w      = gr_nowrite ? nullptr : lo;
    hip_bfloat16* lb = gr_nowrite ? nullptr : lo_bf16;
    float* ir_w      = gr_nowrite ? nullptr : inj_raw;
    static const bool independent = [] {
        const char* v = std::getenv("QWR_ASTRA_GR");
        return v && std::atoi(v) == 1;
    }();
    if (w18_residual_enabled()) {
        const int group    = tokens < 4 ? tokens : 4;
        const int ngroups  = (tokens + group - 1) / group;
        const int blocks   = tokens * 2 + kStreams * ngroups;
        const int threads  = group * 32;
        gr_split_exl3_rot_w18_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
            part, slices, svh, inject, Xn_bf16, up_suh, lo_w, lb, ir_w, inj, xr_up, tokens);
    } else if (c14_gr_fast_enabled() && aligned(part, 16) && aligned(inject, 16) && aligned(Xn_bf16, 16)) {
        gr_split_exl3_rot_kernel<true, true, true><<<dim3(static_cast<unsigned>(tokens), 6), 32, 0,
                                                     stream>>>(
            part, slices, svh, inject, Xn_bf16, up_suh, lo_w, lb, ir_w, inj, xr_up);
    } else if (independent && !ov2_gr_rows(tokens)) {
        gr_split_exl3_rot_kernel<false,true><<<dim3(tokens,6), 32, 0, stream>>>(
            part, slices, svh, inject, Xn_bf16, up_suh, lo_w, lb, ir_w, inj, xr_up);
    } else if (ov2_gr_rows(tokens)) {
        gr_split_exl3_rot_kernel<true><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            part, slices, svh, inject, Xn_bf16, up_suh, lo_w, lb, ir_w, inj, xr_up);
    } else {
        gr_split_exl3_rot_kernel<false><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            part, slices, svh, inject, Xn_bf16, up_suh, lo_w, lb, ir_w, inj, xr_up);
    }
    QWR_HIP_CHECK(hipGetLastError());
}

void gr_mix_exl3_up(const float* part, std::int32_t slices, const __half* svh, const float* Xn,
                    std::int32_t tokens, float* gr_up, hip_bfloat16* mix, hipStream_t stream) {
    constexpr const char* kOp = "gr_mix_exl3_up";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(slices >= 1, kOp, "slices must be positive");
    require(part != nullptr && svh != nullptr && Xn != nullptr && gr_up != nullptr && mix != nullptr,
            kOp, "null pointer");
    static const bool gr_nowrite = [] {
        const char* v = std::getenv("QWR_SUP12_GR_NOWRITE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    float* gu_w = gr_nowrite ? nullptr : gr_up;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kHidden / 128));
    if (w18_residual_enabled() && aligned(part, 16) && aligned(Xn, 16)) {
        gr_mix_exl3_up_w18_kernel<<<grid, 32, 0, stream>>>(part, slices, svh, Xn, gu_w, mix,
                                                          tokens);
    } else if (ov2_gr_rows(tokens) || (c14_gr_fast_enabled() && aligned(part, 16))) {
        gr_mix_exl3_up_kernel<true><<<grid, 128, 0, stream>>>(part, slices, svh, Xn, gu_w, mix);
    } else {
        gr_mix_exl3_up_kernel<false><<<grid, 128, 0, stream>>>(part, slices, svh, Xn, gu_w, mix);
    }
    QWR_HIP_CHECK(hipGetLastError());
}


// ---------------------------------------------------------------------------------------------
// Single-launch persistent fused dense-f16 GR read.
//
// Replaces the three decode launches (gr_norm_inject_dense + linear_f16_gr_down +
// linear_f16_gr_up_mix) with one CTA-resident grid:
//   phase 1: one task per (token, stream): exact 1024-thread virtual-wave RMSNorm reduction
//   grid barrier
//   phase 2: one block per token computes the 4 inject logits; all blocks stream 256 down rows
//            (8 warp slices per row, the split=8 arithmetic of gemv_f16_vec_kernel)
//   grid barrier
//   phase 3: all warps walk the 2048 up dimensions with the exact gr_up_mix_f16 arithmetic
//
// All arithmetic/reductions/rounding are those of the three standalone kernels; the persistent
// grid only removes launch boundaries. Grid size is capped by the queried occupancy so the
// software grid barrier is deadlock-free; the host falls back to the three launches otherwise.
__device__ unsigned int g_gr_fused_bar_count = 0u;
__device__ unsigned int g_gr_fused_bar_gen   = 0u;

__device__ __forceinline__ void gr_fused_grid_barrier() {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned int* genp = &g_gr_fused_bar_gen;
        const unsigned int gen      = *genp;
        const unsigned int old      = atomicAdd(&g_gr_fused_bar_count, 1u);
        if (old == gridDim.x - 1u) {
            atomicExch(&g_gr_fused_bar_count, 0u);
            __threadfence();
            atomicAdd(&g_gr_fused_bar_gen, 1u);
        } else {
            while (*genp == gen) {
                __threadfence_block();
            }
        }
    }
    __syncthreads();
    __threadfence();
}

// QWR_D18_GR (default ON, `QWR_D18_GR=0` selects the previous kernel body): structural exact
// decode cleanups in the dense-f16 GR read — paired down rows share activation decodes and halve
// the split-8 barriers, and the token epilogues run one token per lane instead of serially on
// lane 0. The optimized instantiations are restricted to Tokens == 4 and a 128-block grid; every
// other width/grid keeps the historical kernel body. All per-value FMA chains and reduction trees
// are unchanged, so outputs are bit-identical.
bool d18_gr_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_D18_GR");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return enabled;
}

template <int Tokens, bool SkipInject = false, bool RouterFuse = false, bool D18 = true>
__global__ __launch_bounds__(256) void gr_dense_f16_fused_kernel(
    const float* __restrict__ X, const float* __restrict__ hc_norm,
    const hip_bfloat16* __restrict__ inject, const __half* __restrict__ down_w,
    const __half* __restrict__ up_w, float* __restrict__ Xn,
    hip_bfloat16* __restrict__ Xn_bf16, float* __restrict__ lo,
    hip_bfloat16* __restrict__ lo_bf16, float* __restrict__ inj_raw,
    float* __restrict__ inj_final, hip_bfloat16* __restrict__ mix_out,
    std::int32_t out_ld, const hip_bfloat16* __restrict__ router_w,
    const float* __restrict__ shared_gate_w, float* __restrict__ router_out,
    float* __restrict__ gate_out) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    constexpr int kK       = 256;
    constexpr int kHid     = 2048;
    constexpr int kWidth   = 8192;
    constexpr int kStreams = 4;
    constexpr int kLowRank = 256;
    constexpr int kInjRows = 4;
    // Keep the exact original shared arrays/sizes; the D18 path is limited to Tokens == 4 and
    // grid = 128, so its paired second row reuses s_red as the second 8 x 4 split partial bank
    // after the phase-1 norm scratch is dead.
    __shared__ float s_red[32];
    __shared__ float s_dsum[8][Tokens];
    constexpr int kInjChunk = 1024;
    __shared__ __align__(16) union {
        hip_bfloat16 inj[kInjRows][2][kInjChunk];
        hip_bfloat16 lo[Tokens][kK];
        hip_bfloat16 p4x[4][kHid];
    } sm;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nblocks = static_cast<int>(gridDim.x);
    const int block   = static_cast<int>(blockIdx.x);

    // ---- phase 1: exact RMSNorm + BF16 copy, one (token, stream) task per block ----
    for (int task = block; task < Tokens * kStreams; task += nblocks) {
        const int t = task / kStreams;
        const int s = task - t * kStreams;
        const float* xt = X + static_cast<std::size_t>(t) * kWidth + s * kHid;
        float av[4], bv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int w    = warp * 4 + k;
            const int tidv = w * 32 + lane;
            const int d0   = tidv * 2;
            const float a  = xt[d0];
            const float b  = xt[d0 + 1];
            av[k]          = a;
            bv[k]          = b;
            float v        = fmaf(a, a, b * b);
            v              = hip::warp_sum(v);
            if (lane == 0) s_red[w] = v;
        }
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int w = 0; w < 32; ++w) ss += s_red[w];
        if constexpr (!D18) {
            __syncthreads();
        }
        const float r = rsqrtf(ss * (1.0f / static_cast<float>(kHid)) + dims::kRmsEps);
        float* xnd = Xn + static_cast<std::size_t>(t) * kWidth + s * kHid;
        hip_bfloat16* xnb = Xn_bf16 + static_cast<std::size_t>(t) * kWidth + s * kHid;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int w         = warp * 4 + k;
            const int d0        = (w * 32 + lane) * 2;
            const float n0      = av[k] * r * hc_norm[s * kHid + d0];
            const float n1      = bv[k] * r * hc_norm[s * kHid + d0 + 1];
            xnd[d0]             = n0;
            xnd[d0 + 1]         = n1;
            xnb[d0]             = hip_bfloat16(n0);
            xnb[d0 + 1]         = hip_bfloat16(n1);
        }
        if constexpr (!D18) {
            __syncthreads();
        }
    }

    gr_fused_grid_barrier();

    // ---- phase 2b: 256 down rows, split=8 warp slices, exact gemv_f16_vec arithmetic ----
    if constexpr (D18) {
        // D18 is instantiated only for Tokens == 4 and launched only with grid = 128, so each
        // block owns exactly two of the 256 down rows: row = block and row1 = block + 128.
        static_assert(Tokens == 4, "D18 GR path is T=4 only");
        constexpr int kSplit = 8;
        constexpr int kSeg   = ((kWidth + kSplit * 256 - 1) / (kSplit * 256)) * 256;
        const int slice      = warp;
        const int start      = slice * kSeg;
        const int end        = min(kWidth, start + kSeg);
        const int row        = block;
        const int row1       = block + nblocks;
        const __half* wrow0  = down_w + static_cast<std::size_t>(row) * kWidth;
        const __half* wrow1  = down_w + static_cast<std::size_t>(row1) * kWidth;
        float partial0[Tokens], partial1[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            partial0[t] = 0.0f;
            partial1[t] = 0.0f;
        }
        auto dot8p = [&](int idx) {
            const uint4 wv0 = *reinterpret_cast<const uint4*>(wrow0 + idx);
            const uint4 wv1 = *reinterpret_cast<const uint4*>(wrow1 + idx);
            const std::uint32_t ww0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            const std::uint32_t ww1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float wf0[8], wf1[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ww0[j]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ww1[j]));
                wf0[2 * j]      = f0.x;
                wf0[2 * j + 1]  = f0.y;
                wf1[2 * j]      = f1.x;
                wf1[2 * j + 1]  = f1.y;
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    Xn_bf16 + static_cast<std::size_t>(t) * kWidth + idx);
                const std::uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = bf16x2_bits_to_float2(xx[j]);
                    partial0[t]    = fmaf(wf0[2 * j], f.x, partial0[t]);
                    partial0[t]    = fmaf(wf0[2 * j + 1], f.y, partial0[t]);
                    partial1[t]    = fmaf(wf1[2 * j], f.x, partial1[t]);
                    partial1[t]    = fmaf(wf1[2 * j + 1], f.y, partial1[t]);
                }
            }
        };
        int i = start + lane * 8;
        for (; i + 264 <= end; i += 512) {
            dot8p(i);
            dot8p(i + 256);
        }
        for (; i + 8 <= end; i += 256) dot8p(i);
        for (; i < end; i += 8) {
            const int cnt = min(8, end - i);
            float wf0[8], wf1[8];
            for (int j = 0; j < cnt; ++j) {
                wf0[j] = __half2float(wrow0[i + j]);
                wf1[j] = __half2float(wrow1[i + j]);
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const hip_bfloat16* xt = Xn_bf16 + static_cast<std::size_t>(t) * kWidth;
                for (int j = 0; j < cnt; ++j) {
                    const float x = bf16_to_float_d(xt[i + j]);
                    partial0[t]   = fmaf(wf0[j], x, partial0[t]);
                    partial1[t]   = fmaf(wf1[j], x, partial1[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float t0 = hip::warp_sum(partial0[t]);
            if (lane == 0) s_dsum[slice][t] = t0;
            const float t1 = hip::warp_sum(partial1[t]);
            if (lane == 0) s_red[slice * Tokens + t] = t1;
        }
        __syncthreads();
        if (warp == 0 && lane < Tokens) {
            const int t = lane;
            float v0 = s_dsum[0][t];
#pragma unroll
            for (int sl = 1; sl < kSplit; ++sl) v0 += s_dsum[sl][t];
            const float vv0 = v0 * 0.25f;
            const float y0  = vv0 / (1.0f + __expf(-vv0));
            const std::int64_t at0 = static_cast<std::int64_t>(t) * kLowRank + row;
            lo[at0]                = y0;
            lo_bf16[at0]           = hip_bfloat16(y0);
            float v1 = s_red[t];
#pragma unroll
            for (int sl = 1; sl < kSplit; ++sl) v1 += s_red[sl * Tokens + t];
            const float vv1 = v1 * 0.25f;
            const float y1  = vv1 / (1.0f + __expf(-vv1));
            const std::int64_t at1 = static_cast<std::int64_t>(t) * kLowRank + row1;
            lo[at1]                = y1;
            lo_bf16[at1]           = hip_bfloat16(y1);
        }
    } else {
        constexpr int kSplit = 8;
        constexpr int kSeg   = ((kWidth + kSplit * 256 - 1) / (kSplit * 256)) * 256;
        for (int row = block; row < kLowRank; row += nblocks) {
            const int slice = warp;
            const int start = slice * kSeg;
            const int end   = min(kWidth, start + kSeg);
            const __half* wrow = down_w + static_cast<std::size_t>(row) * kWidth;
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
                        Xn_bf16 + static_cast<std::size_t>(t) * kWidth + idx);
                    const std::uint32_t xx[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = bf16x2_bits_to_float2(xx[j]);
                        partial[t]     = fmaf(wf[2 * j], f.x, partial[t]);
                        partial[t]     = fmaf(wf[2 * j + 1], f.y, partial[t]);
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
                    const hip_bfloat16* xt = Xn_bf16 + static_cast<std::size_t>(t) * kWidth;
                    for (int j = 0; j < cnt; ++j)
                        partial[t] = fmaf(wf[j], bf16_to_float_d(xt[i + j]), partial[t]);
                }
            }
            float total[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) total[t] = hip::warp_sum(partial[t]);
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) s_dsum[slice][t] = total[t];
            }
            __syncthreads();
            if (warp == 0 && lane == 0) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    float v = total[t];
#pragma unroll
                    for (int sl = 1; sl < kSplit; ++sl) v += s_dsum[sl][t];
                    const float vv = v * 0.25f;
                    const float y  = vv / (1.0f + __expf(-vv));
                    const std::int64_t at = static_cast<std::int64_t>(t) * kLowRank + row;
                    lo[at]                = y;
                    lo_bf16[at]           = hip_bfloat16(y);
                }
            }
            __syncthreads();
        }
    }
    gr_fused_grid_barrier();

    // ---- phase 3a: inject logits on blocks [0, Tokens), overlapped with phase 3b ----
    // Blocks 0..Tokens-1 skip the up/GrMix phase and compute the four inject logits for token
    // `block` instead. The inject weights + Xn_bf16 row are streamed in 1024-element chunks staged
    // in per-warp LDS with uint4 loads and wave-local sync; each lane keeps the exact ascending
    // i = lane + 32*k fmaf chain and xor tree of gr_inject_bf16_kernel, so inj_raw/inj are
    // bit-identical. Because inject only depends on Xn_bf16 from phase 1, it runs concurrently
    // with the up/GrMix phase on the remaining blocks.
    if constexpr (!SkipInject) {
        if (block < Tokens) {
            const int t = block;
            const hip_bfloat16* xrow = Xn_bf16 + static_cast<std::size_t>(t) * kWidth;
            if (warp < kInjRows) {
                const hip_bfloat16* wrow = inject + static_cast<std::size_t>(warp) * kWidth;
                hip_bfloat16* sx = sm.inj[warp][0];
                hip_bfloat16* sw = sm.inj[warp][1];
                auto* sxv = reinterpret_cast<uint4*>(sx);
                auto* swv = reinterpret_cast<uint4*>(sw);
                float acc = 0.0f;
                constexpr int kChunks = kWidth / kInjChunk;
                for (int c = 0; c < kChunks; ++c) {
                    const int base = c * kInjChunk;
                    const auto* gw = reinterpret_cast<const uint4*>(wrow + base);
                    const auto* gx = reinterpret_cast<const uint4*>(xrow + base);
                    uint4 wv[4], xv[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        wv[q] = gw[q * 32 + lane];
                        xv[q] = gx[q * 32 + lane];
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        swv[q * 32 + lane] = wv[q];
                        sxv[q * 32 + lane] = xv[q];
                    }
                    __syncwarp();
#pragma unroll
                    for (int kk = 0; kk < kInjChunk / 32; ++kk) {
                        const int idx = kk * 32 + lane;
                        acc = fmaf(bf16_to_float_d(sx[idx]), bf16_to_float_d(sw[idx]), acc);
                    }
                    __syncwarp();
                }
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
                if (lane == 0) {
                    const std::int64_t at = static_cast<std::int64_t>(t) * kInjRows + warp;
                    inj_raw[at]           = acc;
                    const float v         = acc * 0.25f;
                    inj_final[at]         = 2.0f / (1.0f + __expf(-v));
                }
            }
        }
    }

    // ---- phase 3b: up GEMV + GrMix, exact gr_up_mix_f16 arithmetic ----
    if (block >= (SkipInject ? 0 : Tokens)) {
    const int wblock = block - (SkipInject ? 0 : Tokens);
    const int wblocks = nblocks - (SkipInject ? 0 : Tokens);
    for (int i = tid; i < Tokens * kK; i += kThreads) {
        const int t = i / kK;
        const int k = i - t * kK;
        sm.lo[t][k] = lo_bf16[static_cast<std::int64_t>(t) * kLowRank + k];
    }
    __syncthreads();
    const int ld = out_ld > 0 ? out_ld : kHid;
    const int k0 = lane * 8;
    float xf[Tokens][8];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const uint4 xv = *reinterpret_cast<const uint4*>(&sm.lo[t][k0]);
        const std::uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = bf16x2_bits_to_float2(xx[j]);
            xf[t][2 * j] = f.x;
            xf[t][2 * j + 1] = f.y;
        }
    }
    if constexpr (D18) {
        // Interleave the warp ids across blocks so the extra third up-dimension of the first
        // (2048 % (wblocks * 8)) warps lands one per block instead of all eight warps of the
        // first few blocks. Each dim's arithmetic is lane-local and warp-id independent.
        const int up_gid = warp * wblocks + wblock;
        for (int d = up_gid; d < kHid; d += wblocks * kWarps) {
            float wf[kStreams][8];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const __half* wrow =
                    up_w + static_cast<std::int64_t>(s * kHid + d) * kK + k0;
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow);
                const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f =
                        __half22float2(*reinterpret_cast<const __half2*>(&ww[j]));
                    wf[s][2 * j]     = f.x;
                    wf[s][2 * j + 1] = f.y;
                }
            }
            // Each lane keeps the gate of the token it will write in the epilogue: the xor
            // butterfly leaves the same warp sum in every lane, so lane t selecting token t
            // is bit-identical and lets all Tokens epilogues run in one warp pass.
            float gsel[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const bool take = (lane == t);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(wf[s][j], xf[t][j], acc);
                    const float gw = hip::warp_sum(acc);
                    gsel[s]        = take ? gw : gsel[s];
                }
            }
            if (lane < Tokens) {
                const int t = lane;
                float m     = 0.0f;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    m += (1.0f / (1.0f + __expf(-gsel[s]))) *
                         Xn[static_cast<std::int64_t>(t) * kWidth + s * kHid + d];
                }
                mix_out[static_cast<std::int64_t>(t) * ld + d] =
                    bf16_from_float(0.25f * m);
            }
        }
    } else {
        for (int d = wblock * kWarps + warp; d < kHid; d += wblocks * kWarps) {
            float wf[kStreams][8];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const __half* wrow =
                    up_w + static_cast<std::int64_t>(s * kHid + d) * kK + k0;
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow);
                const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f =
                        __half22float2(*reinterpret_cast<const __half2*>(&ww[j]));
                    wf[s][2 * j]     = f.x;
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
                    gate[t][s] = hip::warp_sum(acc);
                }
            }
            if (lane != 0) continue;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    m += (1.0f / (1.0f + __expf(-gate[t][s]))) *
                         Xn[static_cast<std::int64_t>(t) * kWidth + s * kHid + d];
                }
                mix_out[static_cast<std::int64_t>(t) * ld + d] =
                    bf16_from_float(0.25f * m);
            }
        }
    }
    }

    // ---- phase 4: router + shared-expert gate over mix_bf16 (T=4 verify) ----
    // Requires a 128-block grid: each block owns two router rows and all four tokens, stages the
    // four BF16 mix rows in LDS once, and runs one warp per row (one weight sweep, four token
    // accumulators). The per-lane order i = lane + 32*k and xor button are those of
    // gemv_float_wide_batch_kernel<BF16, 4>, so router_out is bit-identical. Block 0's spare
    // warps compute the four shared-expert gate logits concurrently with gr_gate_f32's exact
    // ascending fmaf chain and butterfly.
    if constexpr (RouterFuse) {
        static_assert(Tokens == 4 && kWarps == 8);
        gr_fused_grid_barrier();
        {
            constexpr int kRouterRows = dims::kExperts;
            auto* dst = reinterpret_cast<uint4*>(sm.p4x);
            const auto* src = reinterpret_cast<const uint4*>(mix_out);
            constexpr int kVectors = (4 * kHid) / 8;
            for (int i = tid; i < kVectors; i += kThreads) dst[i] = src[i];
            __syncthreads();
            if (warp < 2) {
                const int row = block * 2 + warp;
                const hip_bfloat16* wrow = router_w + static_cast<std::size_t>(row) * kHid;
                float partial[4]         = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int base = 0; base < kHid; base += 512) {
                    float wv[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int idx = base + j * 32 + lane;
                        wv[j]         = bf16_to_float_d(wrow[idx]);
                    }
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int idx = base + j * 32 + lane;
                        const float w = wv[j];
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            partial[s] += w * bf16_to_float_d(sm.p4x[s][idx]);
                        }
                    }
                }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float sum = partial[s];
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
                    if (lane == 0)
                        router_out[static_cast<std::int64_t>(s) * kRouterRows + row] = sum;
                }
            } else if (block == 0 && warp < 6) {
                const int t = warp - 2;
                const hip_bfloat16* xrow = sm.p4x[t];
                float acc                = 0.0f;
                for (int base = 0; base < kHid; base += 512) {
                    float xv[16], wv[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int idx = base + j * 32 + lane;
                        xv[j]         = bf16_to_float_d(xrow[idx]);
                        wv[j]         = shared_gate_w[idx];
                    }
#pragma unroll
                    for (int j = 0; j < 16; ++j) acc = fmaf(xv[j], wv[j], acc);
                }
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
                if (lane == 0) gate_out[t] = acc;
            }
        }
    }
}

template <int Tokens, bool SkipInject, bool RouterFuse, bool D18>
int gr_dense_f16_fused_grid() {
    static const int blocks = [] {
        int dev   = 0;
        int cus   = 0;
        int occ   = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess)
            return 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &occ, (const void*)gr_dense_f16_fused_kernel<Tokens, SkipInject, RouterFuse, D18>,
                256, 0) != hipSuccess ||
            occ <= 0) {
            return 0;
        }
        int cap = occ * cus;
        if (cap > 128) cap = 128;
        return cap;
    }();
    return blocks;
}

template <int Tokens, bool SkipInject = false, bool RouterFuse = false, bool D18 = true>
bool launch_gr_dense_f16_fused(const float* X, const float* hc_norm,
                               const hip_bfloat16* inject, const __half* down_w,
                               const __half* up_w, float* Xn, hip_bfloat16* Xn_bf16,
                               float* lo, hip_bfloat16* lo_bf16, float* inj_raw,
                               float* inj_final, hip_bfloat16* mix_out, std::int32_t out_ld,
                               hipStream_t stream,
                               const hip_bfloat16* router_w = nullptr,
                               const float* shared_gate_w = nullptr,
                               float* router_out = nullptr, float* gate_out = nullptr) {
    static_assert(!D18 || Tokens == 4, "D18 GR path is T=4 only");
    const int blocks = gr_dense_f16_fused_grid<Tokens, SkipInject, RouterFuse, D18>();
    if (blocks <= (SkipInject ? 0 : Tokens)) return false;
    if constexpr (RouterFuse || D18) {
        if (blocks != 128) return false;
    }
    gr_dense_f16_fused_kernel<Tokens, SkipInject, RouterFuse, D18>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            X, hc_norm, inject, down_w, up_w, Xn, Xn_bf16, lo, lo_bf16, inj_raw, inj_final, mix_out,
            out_ld, router_w, shared_gate_w, router_out, gate_out);
    return hipGetLastError() == hipSuccess;
}

template <bool SkipInject>
bool gr_dense_f16_fused_dispatch(const float* X, std::int32_t tokens, const float* hc_norm,
                                 const hip_bfloat16* inject, const void* down_f16,
                                 const void* up_f16, float* Xn, hip_bfloat16* Xn_bf16, float* lo,
                                 hip_bfloat16* lo_bf16, float* inj_raw, float* inj_final,
                                 hip_bfloat16* mix_out, std::int32_t out_ld,
                                 hipStream_t stream) {
    const auto* dw = static_cast<const __half*>(down_f16);
    const auto* uw = static_cast<const __half*>(up_f16);
#define QWR_GR_DENSE_LAUNCH_HIST(N)                                                               \
    launch_gr_dense_f16_fused<N, SkipInject, false, false>(                                       \
        X, hc_norm, inject, dw, uw, Xn, Xn_bf16, lo, lo_bf16, inj_raw, inj_final, mix_out, out_ld, \
        stream)
    switch (tokens) {
    case 1: return QWR_GR_DENSE_LAUNCH_HIST(1);
    case 2: return QWR_GR_DENSE_LAUNCH_HIST(2);
    case 3: return QWR_GR_DENSE_LAUNCH_HIST(3);
    case 4:
        if (d18_gr_enabled() &&
            gr_dense_f16_fused_grid<4, SkipInject, false, true>() == 128) {
            return launch_gr_dense_f16_fused<4, SkipInject, false, true>(
                X, hc_norm, inject, dw, uw, Xn, Xn_bf16, lo, lo_bf16, inj_raw, inj_final,
                mix_out, out_ld, stream);
        }
        return QWR_GR_DENSE_LAUNCH_HIST(4);
    case 5: return QWR_GR_DENSE_LAUNCH_HIST(5);
    case 6: return QWR_GR_DENSE_LAUNCH_HIST(6);
    case 7: return QWR_GR_DENSE_LAUNCH_HIST(7);
    default: return QWR_GR_DENSE_LAUNCH_HIST(8);
    }
#undef QWR_GR_DENSE_LAUNCH_HIST
}

bool gr_dense_f16_fused(const float* X, std::int32_t tokens, const float* hc_norm,
                        const hip_bfloat16* inject, const void* down_f16, const void* up_f16,
                        float* Xn, hip_bfloat16* Xn_bf16, float* lo,
                        hip_bfloat16* lo_bf16, float* inj_raw, float* inj_final,
                        hip_bfloat16* mix_out, std::int32_t out_ld, hipStream_t stream) {
    constexpr const char* kOp = "gr_dense_f16_fused";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(X != nullptr && hc_norm != nullptr && inject != nullptr && down_f16 != nullptr &&
                up_f16 != nullptr && Xn != nullptr && Xn_bf16 != nullptr && lo != nullptr &&
                lo_bf16 != nullptr && inj_raw != nullptr && inj_final != nullptr &&
                mix_out != nullptr,
            kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16) && aligned(Xn_bf16, 16),
            kOp, "pointers must be 16-byte aligned");
    return gr_dense_f16_fused_dispatch<false>(X, tokens, hc_norm, inject, down_f16, up_f16, Xn,
                                              Xn_bf16, lo, lo_bf16, inj_raw, inj_final, mix_out,
                                              out_ld, stream);
}

bool gr_dense_f16_fused_router_gate(const float* X, std::int32_t tokens, const float* hc_norm,
                                    const hip_bfloat16* inject, const void* down_f16,
                                    const void* up_f16, float* Xn, hip_bfloat16* Xn_bf16,
                                    float* lo, hip_bfloat16* lo_bf16, float* inj_raw,
                                    float* inj_final, hip_bfloat16* mix_out, std::int32_t out_ld,
                                    const hip_bfloat16* router_w, const float* shared_gate_w,
                                    float* router_out, float* gate_out, hipStream_t stream) {
    constexpr const char* kOp = "gr_dense_f16_fused_router_gate";
    require(tokens == 4, kOp, "tokens must be 4");
    require(X != nullptr && hc_norm != nullptr && inject != nullptr && down_f16 != nullptr &&
                up_f16 != nullptr && Xn != nullptr && Xn_bf16 != nullptr && lo != nullptr &&
                lo_bf16 != nullptr && inj_raw != nullptr && inj_final != nullptr &&
                mix_out != nullptr && router_w != nullptr && shared_gate_w != nullptr &&
                router_out != nullptr && gate_out != nullptr,
            kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16) && aligned(Xn_bf16, 16) &&
                aligned(mix_out, 16) && aligned(router_w, 16),
            kOp, "pointers must be 16-byte aligned");
    require(out_ld <= 0 || out_ld == dims::kHidden, kOp, "out_ld must be 0 or kHidden");
    const auto* dw = static_cast<const __half*>(down_f16);
    const auto* uw = static_cast<const __half*>(up_f16);
    if (d18_gr_enabled() &&
        gr_dense_f16_fused_grid<4, false, true, true>() == 128) {
        return launch_gr_dense_f16_fused<4, false, true, true>(
            X, hc_norm, inject, dw, uw, Xn, Xn_bf16, lo, lo_bf16, inj_raw, inj_final, mix_out,
            out_ld, stream, router_w, shared_gate_w, router_out, gate_out);
    }
    return launch_gr_dense_f16_fused<4, false, true, false>(
        X, hc_norm, inject, dw, uw, Xn, Xn_bf16, lo, lo_bf16, inj_raw, inj_final, mix_out, out_ld,
        stream, router_w, shared_gate_w, router_out, gate_out);
}

bool gr_dense_f16_fused_mixer(const float* X, std::int32_t tokens, const float* hc_norm,
                              const void* down_f16, const void* up_f16, float* Xn,
                              hip_bfloat16* Xn_bf16, float* lo, hip_bfloat16* lo_bf16,
                              hip_bfloat16* mix_out, std::int32_t out_ld, hipStream_t stream) {
    constexpr const char* kOp = "gr_dense_f16_fused_mixer";
    require(tokens >= 1 && tokens <= 8, kOp, "tokens must be in [1, 8]");
    require(X != nullptr && hc_norm != nullptr && down_f16 != nullptr && up_f16 != nullptr &&
                Xn != nullptr && Xn_bf16 != nullptr && lo != nullptr && lo_bf16 != nullptr &&
                mix_out != nullptr,
            kOp, "null pointer");
    require(aligned(X, 16) && aligned(hc_norm, 16) && aligned(Xn, 16) && aligned(Xn_bf16, 16),
            kOp, "pointers must be 16-byte aligned");
    return gr_dense_f16_fused_dispatch<true>(X, tokens, hc_norm, nullptr, down_f16, up_f16, Xn,
                                             Xn_bf16, lo, lo_bf16, nullptr, nullptr, mix_out, out_ld,
                                             stream);
}

}  // namespace qwr::kernels
