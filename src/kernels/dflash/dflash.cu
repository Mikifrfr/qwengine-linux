// HIP/gfx1101 port of ext/qwengine/src/kernels/dflash/dflash.cu.
//
// Design notes (Q4 blueprint §3.5.8, §3.5.11):
//  * Pure HIP: <hip/hip_runtime.h>, <hip/hip_bfloat16.h>, <hip/hip_fp16.h>. No cuda* symbol.
//  * Wave32 shuffles without masks where the width is 32.
//  * Every __shared__ allocation is static_assert'ed below 64 KiB; every block <= 1024 threads.
//  * No allocation and no host synchronization anywhere: all launchers are hipGraph-capturable.
//  * The selector walk is one workgroup (1 CTA, 256 threads). No cross-CTA spin barrier exists.
//  * The drafter's own Q8_0/Q4_K/Q4_0 weights are decoded by the small self-contained
//    quantized mat-vec below, so the area never depends on another builder's linear kernels.

#include "kernels/dflash/dflash.h"

#include "core/device.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace qwr::kernels {
namespace {

constexpr int kLdsBudget = 64 * 1024;
constexpr int kMaxBlock  = 1024;
static_assert(kLdsBudget == 64 * 1024);
static_assert(kMaxBlock <= 1024);
static_assert(256 <= kMaxBlock && 64 <= kMaxBlock && 128 <= kMaxBlock);
static_assert(8 * int(sizeof(float)) < kLdsBudget, "rmsnorm LDS");
static_assert(2 * int(sizeof(float)) < kLdsBudget, "head norm LDS");

// ---------------------------------------------------------------------------------------------
// CITADEL I / Order II FUTURA: opt-in draft-engine fast path.
//
// QWR_W12_CITADEL_DFLASH=1 (or its alias QWR_W12_CD1_DFLASH_FAST=1) enables the two-row-per-warp
// dp4a GEMV, the one-sync batched selector walk and the threshold-pruned tile merge below. Unset/0
// keeps every legacy launch shape, grid and reduction order, so the default path stays
// bit-identical (0/96 golden drift). Read once per process like the other QWR_* kernel gates.
//
// ---------------------------------------------------------------------------------------------
// CITADEL I / Order II FUTURA (w12-ov1_df_accept): alpha-exact draft proposal.
//
// QWR_W12_OV1_DF_ACCEPT=1 (alias QWR_W12_OV1_DFACCEPT=1) replaces the legacy W5 q construction in
// select_candidates_kernel() with the acceptance-optimal one. The verifier is unchanged: the target
// p stays the exact temperature-1 (well, request-temperature) semantic top-20 and every acceptance
// test is still min(1, p(d)/q(d)), so the emitted marginal is bit-exactly the deployed sampler's.
// Only the PROPOSAL is built differently:
//
//   alpha(p, q) = sum_c min(p(c), q(c)) = 1 - TV(p, q) is maximised by q == p over p's support.
//   The legacy path built q from the selector scores and then truncated it twice:
//     * `kDflashDraftQCap` (20) -- harmless, it is the verifier's own support width;
//     * `cfg.min_p` THEN `cfg.top_p` (dflash.cu W5 block) -- destructive. Those two knobs describe
//       what the PLAIN sampler does to p; applying them again to q deletes proposal mass that p
//       still owns, so every deleted candidate contributes min(p_c, 0) = 0 to alpha. With the
//       chat defaults (min_p 0.05 / top_p 0.95) the draft throws away the exact tail it needs.
//   Under the flag q keeps all `min(nsel, 20)` candidates with their exact selector mass, and the
//   only remaining shaping knob is a temperature factor:
//     QWR_DF_DRAFT_TEMP        float, default 0.80 -- temperature factor applied to the selector
//                              scores RELATIVE to the request temperature (at the T=1.0 chats this
//                              is 0.80 absolute). The selector score is a chain score, not a
//                              calibrated logit, so its spread is mis-scaled; one knob recovers
//                              that without touching the target.
//     QWR_DF_DRAFT_TEMP_DECAY  float, default 0.0 -- slot i uses TEMP * (1 + DECAY * i). Deeper
//                              slots are conditioned on the walk's own (possibly wrong) prefix, so
//                              a positive decay flattens exactly those instead of sharpening them.
//     QWR_DF_DRAFT_MASS        float, default 1.0 -- coverage floor for the exported q. 1.0 keeps
//                              every candidate (no truncation at all); 0.2..0.999 is available for
//                              sweep experiments only. A floor can never add alpha back, it can
//                              only remove it, so the default is "keep all".
//
// A second fix rides along: the verifier's proposal contract requires ids distinct, probs strictly
// positive, descending and normalised (head.h). A chain score with a wide spread underflows a tail
// candidate to exactly 0.0f, which makes the whole slot's proposal a contract violation and throws
// the slot away -- and the spread is widest exactly at the deep slots. The warp sort below encodes
// prob in the key's high word, so `p > 0.0f` is filtered inside the key and a zero-probability
// candidate can never enter the exported list.
//
// The per-slot build also stops serialising: one candidate per lane, the existing exact
// warp_sort32_desc() (score descending, id ascending) replaces the thread-0 insertion sort, and
// only the <= 20-entry truncation + inverse-CDF draw stays scalar.
//
// Default off: every legacy launch shape, reduction order and token stays bit-identical.
inline float df_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
inline float df_env_float(const char* name, float fallback) {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') return fallback;
    char* end = nullptr;
    const float v = std::strtof(e, &end);
    if (end == e) return fallback;
    return v;
}

inline DfAcceptCfg df_accept_cfg() {
    static const DfAcceptCfg cfg = [] {
        auto flag = [](const char* e) { return e != nullptr && std::atoi(e) != 0; };
        DfAcceptCfg c{};
        c.on = flag(std::getenv("QWR_W12_OV1_DF_ACCEPT")) ||
               flag(std::getenv("QWR_W12_OV1_DFACCEPT"));
        c.temp       = 0.80f;
        c.temp_decay = 0.0f;
        c.mass       = 1.0f;
        if (c.on) {
            c.temp       = df_clampf(df_env_float("QWR_DF_DRAFT_TEMP", c.temp), 0.05f, 8.0f);
            c.temp_decay = df_clampf(df_env_float("QWR_DF_DRAFT_TEMP_DECAY", c.temp_decay), 0.0f, 4.0f);
            c.mass       = df_clampf(df_env_float("QWR_DF_DRAFT_MASS", c.mass), 0.2f, 1.0f);
        }
        return c;
    }();
    return cfg;
}

inline bool df_citadel_fast() {
    static const bool on = [] {
        auto enabled = [](const char* e) { return e != nullptr && std::atoi(e) != 0; };
        return enabled(std::getenv("QWR_W12_CITADEL_DFLASH")) ||
               enabled(std::getenv("QWR_W12_CD1_DFLASH_FAST")) ||
               // Order II FUTURA: the acceptance gate also unlocks the result-identical citadel
               // kernels (two-row dp4a GEMV, one-sync selector, pruned tile merge) so one flag
               // carries the whole draft-side package.
               df_accept_cfg().on;
    }();
    return on;
}
// Output rows per warp for the dp4a draft GEMV. Two rows halve the block count (and therefore the
// per-block activation re-quantisation) while keeping each lane's weight stream in flight. Small
// projection widths (k_proj/v_proj, n = 256) keep one row per warp so the grid still fills the CUs.
inline int df_gemv_rows_per_warp(const DFMat& w) {
    if (!df_citadel_fast()) return 1;
    return w.n >= 1024 ? 2 : 1;
}

// ---------------------------------------------------------------------------------------------
// BF16 / vector helpers.
__device__ __forceinline__ float bf2f(hip_bfloat16 v) { return float(v); }
__device__ __forceinline__ hip_bfloat16 f2bf(float v) { return hip_bfloat16(v); }

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}
__device__ __forceinline__ float df_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor(v, off);
        if (o > v) v = o;
    }
    return v;
}
__device__ __forceinline__ float block_sum_256(float v, float* warp_smem) {
    v                = df_warp_sum(v);
    const int lane   = int(threadIdx.x) & 31;
    const int warp   = int(threadIdx.x) >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? warp_smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
    return __shfl(tot, 0);
}

// RoPE table: 1 / 1e7^(2*i/128).
__device__ __constant__ float kDflashRopeInvFreq[64] = {
    1.00000000000000000e+00f, 7.77365030238775789e-01f, 6.04296390238132863e-01f,
    4.69758881670649164e-01f, 3.65174127254837722e-01f, 2.83873596475875456e-01f,
    2.20673406908458991e-01f, 1.71543789634287902e-01f, 1.33352143216332403e-01f,
    1.03663292843769794e-01f, 8.05842187761481865e-02f, 6.26433536656885587e-02f,
    4.86967525165863113e-02f, 3.78551524925863012e-02f, 2.94272717620928173e-02f,
    2.28757320031839559e-02f, 1.77827941003892293e-02f, 1.38237222735789964e-02f,
    1.07460782832131743e-02f, 8.35362546957826163e-03f, 6.49381631576211298e-03f,
    5.04806571666747105e-03f, 3.92418975848453627e-03f, 3.05052789026702539e-03f,
    2.37137370566165538e-03f, 1.84342299240911056e-03f, 1.43301257023696268e-03f,
    1.11397385999480246e-03f, 8.65964323360065387e-04f, 6.73170382414498242e-04f,
    5.23299114681494734e-04f, 4.06794432108304740e-04f, 3.16227766016837939e-04f,
    2.45824406892019762e-04f, 1.91095297497044048e-04f, 1.48550801717277505e-04f,
    1.15478198468945822e-04f, 8.97687132447314224e-05f, 6.97830584859866353e-05f,
    5.42469093701132573e-05f, 4.21696503428582224e-05f, 3.27812115139345850e-05f,
    2.54829674797934641e-05f, 1.98095677855033870e-05f, 1.53992652605949185e-05f,
    1.19708503049572999e-05f, 9.30572040929699043e-06f, 7.23394162736674728e-06f,
    5.62341325190349121e-06f, 4.37144481261108992e-06f, 3.39820832894255927e-06f,
    2.64164832038609264e-06f, 2.05352502645714607e-06f, 1.59633854428794220e-06f,
    1.24093776075171953e-06f, 9.64661619911199141e-07f, 7.49894209332455848e-07f,
    5.82941534713607427e-07f, 4.53158363760081793e-07f, 3.52269465147310129e-07f,
    2.73841963426436139e-07f, 2.12875166179637264e-07f, 1.65481709994318135e-07f,
    1.28639694493697462e-07f,
};

__device__ __forceinline__ void rope_sincos(std::int32_t pos, int pair, float& sine, float& cosn) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle         = double(pos) * double(kDflashRopeInvFreq[pair]);
    const double turns         = angle * kInvTwoPi;
    const float reduced        = float(angle - nearbyint(turns) * kTwoPi);
    sincosf(reduced, &sine, &cosn);
}

// ---------------------------------------------------------------------------------------------
// ggml block decoding (the files are the compute format).

__device__ __forceinline__ float df_half(const std::uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}
__device__ __forceinline__ float df_bf16_bits(const std::uint8_t* p) {
    const std::uint16_t b = *reinterpret_cast<const std::uint16_t*>(p);
    hip_bfloat16 v;
    __builtin_memcpy(&v, &b, sizeof(b));
    return float(v);
}

__device__ __forceinline__ void df_get_scale_min_k4(int j, const std::uint8_t* q,
                                                    std::uint8_t& sc, std::uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = std::uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m  = std::uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __constant__ signed char kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                  1,    13,   25,  38,  53,  69,  89,  113};

// One dequantized weight value. `row` is the row base, `k` the reduction length, `i` < k.
__device__ __forceinline__ float df_deq(DFType type, const std::uint8_t* row, int i) {
    switch (type) {
    case DFType::F32:
        return *reinterpret_cast<const float*>(row + std::size_t(i) * 4);
    case DFType::F16:
        return df_half(row + std::size_t(i) * 2);
    case DFType::BF16:
        return df_bf16_bits(row + std::size_t(i) * 2);
    case DFType::Q4_0: {
        const int b  = i >> 5;
        const int j  = i & 31;
        const auto* p = row + std::size_t(b) * 18;
        const float d = df_half(p);
        const std::uint8_t q = p[2 + (j & 15)];
        const int v          = (j < 16) ? (q & 0xF) : (q >> 4);
        return d * float(v - 8);
    }
    case DFType::Q8_0: {
        const int b   = i >> 5;
        const int j   = i & 31;
        const auto* p = row + std::size_t(b) * 34;
        const float d = df_half(p);
        return d * float(reinterpret_cast<const std::int8_t*>(p + 2)[j]);
    }
    case DFType::Q4_K: {
        const int b   = i >> 8;         // 256 values per block
        const int l   = i & 255;
        const int j   = l >> 5;         // 32-value chunk (2 chunks per 64-value group)
        const int sub = l & 31;         // index inside the chunk = qs byte index
        const auto* p = row + std::size_t(b) * 144;
        const float d = df_half(p);
        const float mn = df_half(p + 2);
        std::uint8_t sc, m;
        df_get_scale_min_k4(j, p + 4, sc, m);
        // ggml: qs[32*g + l] holds value 64*g + l in its low nibble and 64*g + 32 + l in the
        // high nibble, so a 32-value chunk j reads qs + 32*(j/2) and takes the (j & 1) nibble.
        const std::uint8_t qs = p[16 + 32 * (j >> 1) + sub];
        const int v           = (j & 1) ? (qs >> 4) : (qs & 0xF);
        return d * float(sc) * float(v) - mn * float(m);
    }
    case DFType::Q5_K: {
        const int b   = i >> 8;
        const int l   = i & 255;
        const int j   = l >> 5;
        const int sub = l & 31;
        const auto* p = row + std::size_t(b) * 176;
        const float d = df_half(p);
        const float mn = df_half(p + 2);
        std::uint8_t sc, m;
        df_get_scale_min_k4(j, p + 4, sc, m);
        const std::uint8_t* qh = p + 16;
        const std::uint8_t* ql = p + 48;
        // Same nibble layout as Q4_K; the 5th bit of value 32*j + sub is bit j of qh[sub].
        const std::uint8_t nib = ql[32 * (j >> 1) + sub];
        const int v            = (j & 1) ? (nib >> 4) : (nib & 0xF);
        const int hi_bit       = (qh[sub] >> j) & 1;
        return d * float(sc) * float(v + 16 * hi_bit) - mn * float(m);
    }
    case DFType::IQ4_NL: {
        const int b   = i >> 5;
        const int j   = i & 31;
        const auto* p = row + std::size_t(b) * 18;
        const float d = df_half(p);
        const std::uint8_t q = p[2 + (j & 15)];
        const int v          = (j < 16) ? (q & 0xF) : (q >> 4);
        return d * float(kIq4nl[v]);
    }
    }
    return 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Generic quantized GEMV. One block per output row; the weight row is read once and dotted with
// up to `rows` activation rows, so prefill reuses the weight stream.
enum class GemvEp : int { F32Out = 0, Bf16Out = 1, GrWrite = 2, GrMix = 3 };

template <bool BF16_OUT>
__global__ __launch_bounds__(256) void gemv_kernel(DFMat w, const hip_bfloat16* __restrict__ x,
                                                   int rows, hip_bfloat16* bf_out,
                                                   float* f_out, float* gr_write,
                                                   const float* inj, const hip_bfloat16* xn,
                                                   int out_stride) {
    const int row = int(blockIdx.x);
    if (row >= w.n) return;
    const std::uint8_t* wr = w.data + std::size_t(row) * w.row_bytes;
    __shared__ float red[256];

    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);
    const int begin = int((std::int64_t(w.k) * tid) / nthr);
    const int end   = int((std::int64_t(w.k) * (tid + 1)) / nthr);

    for (int t = 0; t < rows; ++t) {
        const hip_bfloat16* xr = x + std::size_t(t) * w.k;
        float acc = 0.0f;
        for (int i = begin; i < end; ++i) acc = fmaf(df_deq(w.type, wr, i), bf2f(xr[i]), acc);
        acc            = df_warp_sum(acc);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (nthr >> 5)) ? red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        const float total = red[0];
        __syncthreads();
        if (tid != 0) continue;

        const std::size_t o = std::size_t(t) * out_stride + row;
        if constexpr (BF16_OUT) {
            if (bf_out) bf_out[o] = f2bf(total);
        } else {
            if (f_out) f_out[o] = total;
        }
        (void)gr_write;
        (void)inj;
        (void)xn;
    }
}

__global__ __launch_bounds__(256) void gemv_epi_kernel(DFMat w, const hip_bfloat16* __restrict__ x,
                                                       int rows, int ep, void* out,
                                                       float* __restrict__ inj,
                                                       const hip_bfloat16* __restrict__ xn,
                                                       int out_stride) {
    const int row = int(blockIdx.x);
    if (row >= w.n) return;
    const std::uint8_t* wr = w.data + std::size_t(row) * w.row_bytes;
    __shared__ float red[256];
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);
    const int begin = int((std::int64_t(w.k) * tid) / nthr);
    const int end   = int((std::int64_t(w.k) * (tid + 1)) / nthr);

    for (int t = 0; t < rows; ++t) {
        const hip_bfloat16* xr = x + std::size_t(t) * w.k;
        float acc = 0.0f;
        for (int i = begin; i < end; ++i) acc = fmaf(df_deq(w.type, wr, i), bf2f(xr[i]), acc);
        acc            = df_warp_sum(acc);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (nthr >> 5)) ? red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0) red[0] = v;
        }
        __syncthreads();
        const float total = red[0];
        __syncthreads();

        if (tid == 0) {
            switch (static_cast<DFLinearEpilogue>(ep)) {
            case DFLinearEpilogue::StoreBf16:
                static_cast<hip_bfloat16*>(out)[std::size_t(t) * out_stride + row] = f2bf(total);
                break;
            case DFLinearEpilogue::StoreF32:
                static_cast<float*>(out)[std::size_t(t) * out_stride + row] = total;
                break;
            case DFLinearEpilogue::GrWrite: {
                float* X = static_cast<float*>(out);
                for (int s = 0; s < 4; ++s) {
                    X[(std::size_t(t) * 4 + s) * std::size_t(w.n) + row] +=
                        inj[std::size_t(t) * 4 + s] * total;
                }
                break;
            }
            case DFLinearEpilogue::GrDownInject: {
                if (row < 256) {
                    static_cast<hip_bfloat16*>(out)[std::size_t(t) * 384 + row] =
                        f2bf(total * 0.25f / (1.0f + __expf(-total * 0.25f)));
                } else {
                    inj[std::size_t(t) * 4 + (row - 256)] =
                        2.0f / (1.0f + __expf(-total * 0.25f));
                }
                break;
            }
            case DFLinearEpilogue::SharedScale: {
                static_cast<float*>(out)[std::size_t(t) * out_stride + row] =
                    total / (1.0f + __expf(-inj[t]));
                break;
            }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// dp4a GEMV for the verify path (2..8 token rows, Q8_0 / Q4_0).
//
// `gemv_kernel` walks one output row with a whole 256-thread block and decodes the weight bytes one
// at a time for every token, so the T = 8 draft block re-reads and re-decodes the same row eight
// times. This path instead puts one Wave32 warp on an output row (8 rows per 128... 256-thread
// block), stages BOTH Q8_1 int8 activation terms for the block's token set in LDS once, and dots
// them with `V_DOT4_I32_IU8` (__builtin_amdgcn_sudot4):
//
//     x[j] == d * (q1[j] + q2[j] / 128)     to within amax / (127 * 256)
//
// so a 4-value group is two dp4a (high + residual term) instead of four scalar FMAs over decoded
// bytes, and every weight byte is read exactly once per round. The residual term costs one extra
// dp4a and keeps the projection error at ~3e-5 relative; a single-term Q8_1 stage would lose ~5e-3
// and would no longer reproduce the exact Q8_0 reference the drafter's tests hold to.
//
// The stage is chunked: a pass keeps kFastBlocks 32-value blocks per token in LDS (20 KiB at eight
// tokens), so k >= 1024 rows stream through several passes.
// ---------------------------------------------------------------------------------------------
constexpr int kFastWarps   = 8;
constexpr int kFastThreads = kFastWarps * 32;
constexpr int kFastMaxRows = 8;
constexpr int kFastBlocks  = 32;  // 32-value blocks staged per pass (1024 values per token)
constexpr int kFastStride  = 9;   // ints per staged block: odd, so word j of block c is conflict free
constexpr int kFastLdsInts = kFastMaxRows * kFastBlocks * kFastStride;
static_assert(kFastBlocks <= 32, "df_pair_gemv processes one weight block per lane per pass");

struct DfFastLds {
    int   q1[kFastLdsInts];
    int   q2[kFastLdsInts];
    float d[kFastMaxRows * kFastBlocks];   // activation block scale (amax / 127)
    float s[kFastMaxRows * kFastBlocks];   // exact FP32 block sum (Q4_0 min term)
};
static_assert(sizeof(DfFastLds) <= 24 * 1024, "dflash dp4a staging LDS");

__device__ __forceinline__ int df_rni(float v) { return int(rintf(v)); }

__device__ __forceinline__ void df_unpack_bf16x8(const uint4& v, float* out) {
    const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = __uint_as_float(w[i] << 16);
        out[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

// Quantize `rows` x `nb` 32-value blocks (starting at value `c0`) into both Q8_1 terms. One thread
// per block: the block amax is thread local, so no cross-lane reduction is needed.
template <bool NeedSum>
__device__ __forceinline__ void df_stage_pair(const hip_bfloat16* __restrict__ x, int k, int rows,
                                              int c0, int nb, DfFastLds& s) {
    const int total = rows * nb;
    for (int idx = int(threadIdx.x); idx < total; idx += kFastThreads) {
        const int t     = idx / nb;
        const int b     = idx - t * nb;
        const auto* src = reinterpret_cast<const uint4*>(x + std::size_t(t) * k + (c0 + b * 32));
        float v[32];
        df_unpack_bf16x8(src[0], v + 0);
        df_unpack_bf16x8(src[1], v + 8);
        df_unpack_bf16x8(src[2], v + 16);
        df_unpack_bf16x8(src[3], v + 24);
        float mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) mx = fmaxf(mx, fabsf(v[i]));
        const bool  live = mx >= 1e-20f;   // denormal / zero block contributes nothing
        const float inv  = live ? (127.0f / mx) : 0.0f;
        int* w1 = s.q1 + idx * kFastStride;
        int* w2 = s.q2 + idx * kFastStride;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            int p1 = 0;
            int p2 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float u = v[4 * g + j] * inv;
                const int   h = df_rni(u);
                const int   r = df_rni((u - float(h)) * 128.0f);
                p1 |= (h & 0xFF) << (8 * j);
                p2 |= (r & 0xFF) << (8 * j);
            }
            w1[g] = p1;
            w2[g] = p2;
        }
        s.d[idx] = live ? (mx * (1.0f / 127.0f)) : 0.0f;
        if constexpr (NeedSum) {
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) sx += v[i];
            s.s[idx] = sx;
        }
    }
}

// One 32-value Q8_0 / Q4_0 / Q4_K chunk decoded into dp4a operands (the 4-bit types are split into
// their two nibble halves so `q[j]` always pairs with activation word j).
struct DfFastCodes {
    int   q[8];
    float d;      // fp16 block scale (Q8_0 / Q4_0) or the Q4_K super-block scale `d`
    float dmin;   // Q4_K super-block min scale
    float sc;     // Q4_K 6-bit sub-block scale
    float mn;     // Q4_K 6-bit sub-block min
};

template <DFType QT>
__device__ __forceinline__ DfFastCodes df_decode_fast(const std::uint8_t* __restrict__ wrow,
                                                      int c) {
    DfFastCodes out{};
    if constexpr (QT == DFType::Q8_0) {
        const std::uint8_t* blk = wrow + std::size_t(c) * 34u;
        out.d                   = df_half(blk);
        const auto* q           = reinterpret_cast<const int*>(blk + 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) out.q[j] = q[j];
    } else if constexpr (QT == DFType::Q4_0) {
        const std::uint8_t* blk = wrow + std::size_t(c) * 18u;
        out.d                   = df_half(blk);
        const auto* q           = reinterpret_cast<const std::uint32_t*>(blk + 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t raw = q[j];
            out.q[j]                = int(raw & 0x0F0F0F0Fu);
            out.q[j + 4]            = int((raw >> 4) & 0x0F0F0F0Fu);
        }
    } else {  // Q4_K: chunk c is sub-block c of the row's 256-value super-blocks.
        const int sb            = c >> 3;
        const int j             = c & 7;
        const std::uint8_t* blk = wrow + std::size_t(sb) * 144u;
        out.d                   = df_half(blk);
        out.dmin                = df_half(blk + 2);
        std::uint8_t sc         = 0;
        std::uint8_t mn         = 0;
        df_get_scale_min_k4(j, blk + 4, sc, mn);
        out.sc                  = float(sc);
        out.mn                  = float(mn);
        // qs + 32*(j/2): value 32*j + p is nibble (j & 1) of byte p of that 32-byte group, so four
        // consecutive values are one dp4a word in value order.
        const auto* q = reinterpret_cast<const std::uint32_t*>(blk + 16 + 32 * (j >> 1));
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const std::uint32_t raw = q[w];
            out.q[w] = int((j & 1) ? ((raw >> 4) & 0x0F0F0F0Fu) : (raw & 0x0F0F0F0Fu));
        }
    }
    return out;
}

// The two dp4a terms of one 4-value group, per weight type.
template <DFType QT>
__device__ __forceinline__ float df_pair_chunk(const DfFastCodes& w, const int* __restrict__ a1,
                                               const int* __restrict__ a2, float d1, float sx) {
    int i1 = 0;
    int i2 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        i1 = __builtin_amdgcn_sudot4(true, w.q[j], true, a1[j], i1, false);
        i2 = __builtin_amdgcn_sudot4(true, w.q[j], true, a2[j], i2, false);
    }
    const float codes = float(i1) + (1.0f / 128.0f) * float(i2);
    if constexpr (QT == DFType::Q4_0) {
        // x = d*(q - 8): the offset term is the exact activation block sum.
        return fmaf(-8.0f * w.d, sx, (w.d * d1) * codes);
    } else if constexpr (QT == DFType::Q4_K) {
        // w = d*sc*q - dmin*m: one fma for each half of the 6-bit scale/min pair.
        return fmaf(-(w.dmin * w.mn), sx, (w.d * w.sc * d1) * codes);
    } else {
        return (w.d * d1) * codes;
    }
}

// Shared body: stage pass, dot every token, reduce, then hand the totals to `sink` (which runs in
// lane 0 only) or store them. `RPW` output rows per warp: RPW == 1 is the legacy shape exactly;
// RPW == 2 halves the block count so the per-block activation re-quantisation is amortised over
// twice the weight stream (the dot/reduction order is unchanged, so results stay bit-identical).
template <DFType QT, int RPW>
__device__ __forceinline__ void df_pair_gemv(const std::uint8_t* __restrict__ w,
                                             const hip_bfloat16* __restrict__ x, int k, int n,
                                             int rows, std::uint32_t row_bytes, DfFastLds& s,
                                             float (&acc)[RPW][kFastMaxRows]) {
    static_assert(RPW == 1 || RPW == 2, "df_pair_gemv supports 1 or 2 rows per warp");
    const int lane   = int(threadIdx.x) & 31;
    const int warp   = int(threadIdx.x) >> 5;
    const int row0   = int(blockIdx.x) * (kFastWarps * RPW) + warp * RPW;
    const int chunks = k >> 5;
    bool live[RPW];
    const std::uint8_t* wrow[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        live[r] = (row0 + r) < n;
        wrow[r] = w + std::size_t(row0 + r) * row_bytes;
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int t = 0; t < kFastMaxRows; ++t) acc[r][t] = 0.0f;
    }

    // Decode the next weight chunk while the current one is dotted: each pass used to have exactly
    // one 32-byte weight load in flight per lane, so the 128 dp4a of the previous pass could not
    // hide its DRAM latency. The decode is pure loads (no LDS, no arithmetic reordering), so the
    // dot result is bit-identical.
    DfFastCodes q0[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        q0[r] = DfFastCodes{};
        if (live[r] && lane < chunks) q0[r] = df_decode_fast<QT>(wrow[r], lane);
    }

    for (int c0 = 0; c0 < chunks; c0 += kFastBlocks) {
        const int nb = min(kFastBlocks, chunks - c0);
        __syncthreads();
        DfFastCodes nq[RPW];
        const bool prefetch = c0 + kFastBlocks + lane < chunks;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            nq[r] = DfFastCodes{};
            if (live[r] && prefetch) nq[r] = df_decode_fast<QT>(wrow[r], c0 + kFastBlocks + lane);
        }
        df_stage_pair<(QT == DFType::Q4_0) || (QT == DFType::Q4_K)>(x, k, rows, c0 * 32, nb, s);
        __syncthreads();
        if (lane < nb) {
#pragma unroll
            for (int t = 0; t < kFastMaxRows; ++t) {
                if (t < rows) {
                    const int slot = (t * nb + lane) * kFastStride;
                    const float dd = s.d[t * nb + lane];
                    const float ss = s.s[t * nb + lane];
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        if (live[r]) {
                            acc[r][t] += df_pair_chunk<QT>(q0[r], s.q1 + slot, s.q2 + slot, dd, ss);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) q0[r] = nq[r];
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int t = 0; t < kFastMaxRows; ++t) {
            if (t < rows) acc[r][t] = df_warp_sum(acc[r][t]);
        }
    }
}

// `dflash_gemv` / `dflash_gemv_bf16` / `dflash_gemv_bf16_strided`.
template <DFType QT, bool BF16_OUT, int RPW>
__global__ __launch_bounds__(kFastThreads) void gemv_pair_kernel(
    const std::uint8_t* __restrict__ w, const hip_bfloat16* __restrict__ x, int k, int n,
    int rows, std::uint32_t row_bytes, hip_bfloat16* bf_out, float* f_out, int out_stride) {
    __shared__ DfFastLds s;
    float acc[RPW][kFastMaxRows];
    df_pair_gemv<QT, RPW>(w, x, k, n, rows, row_bytes, s, acc);
    const int lane = int(threadIdx.x) & 31;
    const int row0 = int(blockIdx.x) * (kFastWarps * RPW) + (int(threadIdx.x) >> 5) * RPW;
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + r;
        if (row >= n) continue;
#pragma unroll
        for (int t = 0; t < kFastMaxRows; ++t) {
            if (t < rows) {
                const std::size_t o = std::size_t(t) * out_stride + row;
                if constexpr (BF16_OUT) {
                    if (bf_out) bf_out[o] = f2bf(acc[r][t]);
                } else {
                    if (f_out) f_out[o] = acc[r][t];
                }
            }
        }
    }
}

// `dflash_gemv_epilogue` (the drafter's fused GR norm/down path). Kept at one row per warp: it is
// not on the DFlash2 draft hot loop.
template <DFType QT>
__global__ __launch_bounds__(kFastThreads) void gemv_pair_epi_kernel(
    const std::uint8_t* __restrict__ w, const hip_bfloat16* __restrict__ x, int k, int n,
    int rows, std::uint32_t row_bytes, int ep, void* out, float* __restrict__ inj,
    const hip_bfloat16* __restrict__ xn, int out_stride) {
    __shared__ DfFastLds s;
    float acc[1][kFastMaxRows];
    df_pair_gemv<QT, 1>(w, x, k, n, rows, row_bytes, s, acc);
    const int lane = int(threadIdx.x) & 31;
    const int row  = int(blockIdx.x) * kFastWarps + (int(threadIdx.x) >> 5);
    if (lane != 0 || row >= n) return;
    (void)xn;
#pragma unroll
    for (int t = 0; t < kFastMaxRows; ++t) {
        if (t >= rows) continue;
        const float total = acc[0][t];
        switch (static_cast<DFLinearEpilogue>(ep)) {
        case DFLinearEpilogue::StoreBf16:
            static_cast<hip_bfloat16*>(out)[std::size_t(t) * out_stride + row] = f2bf(total);
            break;
        case DFLinearEpilogue::StoreF32:
            static_cast<float*>(out)[std::size_t(t) * out_stride + row] = total;
            break;
        case DFLinearEpilogue::GrWrite: {
            float* X = static_cast<float*>(out);
            for (int s4 = 0; s4 < 4; ++s4) {
                X[(std::size_t(t) * 4 + s4) * std::size_t(n) + row] +=
                    inj[std::size_t(t) * 4 + s4] * total;
            }
            break;
        }
        case DFLinearEpilogue::GrDownInject:
            if (row < 256) {
                static_cast<hip_bfloat16*>(out)[std::size_t(t) * 384 + row] =
                    f2bf(total * 0.25f / (1.0f + __expf(-total * 0.25f)));
            } else {
                inj[std::size_t(t) * 4 + (row - 256)] = 2.0f / (1.0f + __expf(-total * 0.25f));
            }
            break;
        case DFLinearEpilogue::SharedScale:
            static_cast<float*>(out)[std::size_t(t) * out_stride + row] =
                total / (1.0f + __expf(-inj[t]));
            break;
        }
    }
}

// Dispatch: the dp4a path handles 2..8 token rows of a Q8_0 / Q4_0 / Q4_K matrix whose reduction is
// a multiple of 32 (256 for Q4_K). A single token row keeps the generic kernel: the activation stage
// is only worth it as a multiple-token weight reuse, and T = 1 stays bit-for-bit what it was.
inline bool df_fast_ok(const DFMat& w, std::int32_t rows) {
    static const bool force_generic = std::getenv("QWR_DFLASH_GENERIC") != nullptr;
    if (force_generic) return false;
    if (rows < 2 || rows > kFastMaxRows) return false;
    if (w.n < 1 || w.k < 32 || (w.k & 31) != 0) return false;
    if (w.type == DFType::Q8_0 || w.type == DFType::Q4_0) return true;
    return w.type == DFType::Q4_K && (w.k & 255) == 0;
}

template <bool BF16_OUT>
inline void df_launch_fast(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                           hip_bfloat16* bf_out, float* f_out, std::int32_t out_stride,
                           hipStream_t stream) {
    const int rpw     = df_gemv_rows_per_warp(w);
    const int per     = kFastWarps * rpw;
    const unsigned grid = unsigned((w.n + per - 1) / per);
    if (w.type == DFType::Q8_0) {
        if (rpw == 2) {
            gemv_pair_kernel<DFType::Q8_0, BF16_OUT, 2><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        } else {
            gemv_pair_kernel<DFType::Q8_0, BF16_OUT, 1><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        }
    } else if (w.type == DFType::Q4_K) {
        if (rpw == 2) {
            gemv_pair_kernel<DFType::Q4_K, BF16_OUT, 2><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        } else {
            gemv_pair_kernel<DFType::Q4_K, BF16_OUT, 1><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        }
    } else {
        if (rpw == 2) {
            gemv_pair_kernel<DFType::Q4_0, BF16_OUT, 2><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        } else {
            gemv_pair_kernel<DFType::Q4_0, BF16_OUT, 1><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, bf_out, f_out, out_stride);
        }
    }
    QWR_HIP_CHECK(hipGetLastError());
}

// Dedicated GrMix: the up projection writes all n=8192 rows to FP32 staging, then this kernel
// folds 4*sigmoid + Xn into mix [T][2048].

__global__ __launch_bounds__(256) void gr_mix_kernel(const float* __restrict__ y, int rows,
                                                     const float* __restrict__ xn,
                                                     float* __restrict__ mix,
                                                     int width) {
    const int t = int(blockIdx.x);
    const int d = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (d >= width) return;
    float m = 0.0f;
    for (int s = 0; s < 4; ++s) {
        const int r = s * width + d;
        m += (1.0f / (1.0f + __expf(-y[std::size_t(t) * 8192 + r]))) *
             xn[std::size_t(t) * 8192 + std::size_t(s) * width + d];
    }
    mix[std::size_t(t) * width + d] = 0.25f * m;
}

__global__ __launch_bounds__(256) void gr_split_kernel(const float* __restrict__ y, int down_rows,
                                                       float* __restrict__ lo,
                                                       float* __restrict__ inj) {
    const int t = int(blockIdx.x);
    const int r = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (r >= down_rows) return;
    const float v = y[std::size_t(t) * down_rows + r] * 0.25f;
    if (r < 256) {
        lo[std::size_t(t) * 256 + r] = v / (1.0f + __expf(-v));
    } else if (inj) {
        inj[std::size_t(t) * 4 + (r - 256)] = 2.0f / (1.0f + __expf(-v));
    }
}

// Per-stream RMSNorm used by the GR front half (X FP32 [T][4][2048] -> Xn BF16 [T][8192]).
__global__ __launch_bounds__(256) void gr_norm_kernel(const float* __restrict__ X,
                                                     const float* __restrict__ hc_norm,
                                                     hip_bfloat16* __restrict__ Xn) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* xrow = X + std::size_t(t) * 8192;
    __shared__ float red[256];
    const int lane = tid & 31, warp = tid >> 5;
    for (int s = 0; s < 4; ++s) {
        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = xrow[s * 2048 + tid + i * 256];
            ss += vals[i] * vals[i];
        }
        ss = df_warp_sum(ss);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = (lane < 8) ? red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
        const float rstd = rsqrtf(__shfl(tot, 0) * (1.0f / 2048.0f) + 1e-6f);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = s * 2048 + tid + i * 256;
            Xn[std::size_t(t) * 8192 + idx] = f2bf(vals[i] * rstd * hc_norm[idx]);
        }
    }
}

// Token embedding gather: X[t][s][d] = float(table[token][d]) for the four GR streams.
__global__ __launch_bounds__(256) void embed_gather_kernel(DFMat table,
                                                           const std::int32_t* __restrict__ tokens,
                                                           float* __restrict__ X,
                                                           hip_bfloat16* __restrict__ emb) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const std::int32_t tok = tokens[t];
    const std::uint8_t* row = table.data + std::int64_t(tok) * table.row_bytes;
    for (int i = tid; i < table.k; i += 256) {
        const float v = df_deq(table.type, row, i);
        for (int s = 0; s < 4; ++s) {
            X[(std::size_t(t) * 4 + s) * std::size_t(table.k) + i] = v;
        }
        if (emb) emb[std::size_t(t) * table.k + i] = f2bf(v);
    }
}

// Block embedding against the quantized target table + layer-0 plain RMSNorm.
__global__ __launch_bounds__(256) void embed_block_table_kernel(
    DFMat table, const std::int32_t* __restrict__ anchor_dev, std::int32_t mask_token_id,
    const hip_bfloat16* __restrict__ ln0_w, float eps, hip_bfloat16* __restrict__ x_out,
    hip_bfloat16* __restrict__ norm0_out, const std::int32_t* __restrict__ pos0_dev,
    const std::int32_t* __restrict__ add_count_dev, std::int32_t* __restrict__ frontier_out) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (t == 0 && tid == 0 && frontier_out) {
        *frontier_out = (pos0_dev ? *pos0_dev : 0) + (add_count_dev ? *add_count_dev : 0);
    }
    const std::int32_t tok = (t == 0) ? *anchor_dev : mask_token_id;
    const std::uint8_t* row = table.data + std::int64_t(tok) * table.row_bytes;
    __shared__ float smem[8];
    float vals[8];
    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 256;
        const float v = df_deq(table.type, row, idx);
        x_out[std::size_t(t) * kDflashHidden + idx] = f2bf(v);
        vals[i] = v;
        ss += v * v;
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 256;
        norm0_out[std::size_t(t) * kDflashHidden + idx] = f2bf(vals[i] * rstd * bf2f(ln0_w[idx]));
    }
}

// ---------------------------------------------------------------------------------------------
// 1. Target tap capture.
__global__ __launch_bounds__(256) void capture_tap_kernel(const float* __restrict__ X_streams,
                                                          int row_offset, int slot,
                                                          hip_bfloat16* __restrict__ feat) {
    const int out_t = int(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = int(threadIdx.x);
    const float* base = X_streams + std::size_t(in_t) * (4 * kDflashHidden);
    hip_bfloat16* dst = feat + std::size_t(out_t) * (kDflashNumTaps * kDflashHidden) +
                        std::size_t(slot) * kDflashHidden;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid * 8 + i;
        const float m = 0.25f * (base[d] + base[kDflashHidden + d] +
                                 base[2 * kDflashHidden + d] + base[3 * kDflashHidden + d]);
        dst[d] = hip_bfloat16(m);
    }
}

// QWR_W12_ASC_DFLASH_INF: capture the learned post-mix hidden instead of the uniform 0.25
// four-stream mean. ws.mix_bf16 is exactly what the simulator consumed at the same layer
// (H128(x * attn_gr.suh) * svh), so the drafter sees the representation it was trained on.
// Pure row copy: no arithmetic, so the master tap path is untouched when this is not called.
__global__ __launch_bounds__(256) void capture_tap_bf16_kernel(const hip_bfloat16* __restrict__ mix,
                                                              int row_offset, int slot,
                                                              hip_bfloat16* __restrict__ feat) {
    const int out_t = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    // kDflashHidden = 2048 bf16 = 256 int4: one vector per thread, fully coalesced.
    const int4* src = reinterpret_cast<const int4*>(
        mix + std::size_t(row_offset + out_t) * kDflashHidden);
    int4* dst = reinterpret_cast<int4*>(feat + std::size_t(out_t) * (kDflashNumTaps * kDflashHidden) +
                                        std::size_t(slot) * kDflashHidden);
    dst[tid] = src[tid];
}

// 2. Plain BF16 RMSNorm over [T][2048].
__global__ __launch_bounds__(256) void rmsnorm_kernel(const hip_bfloat16* __restrict__ x,
                                                     const hip_bfloat16* __restrict__ w,
                                                     float eps, hip_bfloat16* __restrict__ out) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float smem[8];
    const uint4 xv = reinterpret_cast<const uint4*>(x + std::size_t(t) * kDflashHidden)[tid];
    const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    const auto* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = bf2f(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<hip_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = f2bf(vals[i] * rstd * bf2f(wb[i]));
    reinterpret_cast<uint4*>(out + std::size_t(t) * kDflashHidden)[tid] = ov;
}

// 3. Context KV ring write.
__global__ __launch_bounds__(64) void context_kv_write_kernel(
    const hip_bfloat16* __restrict__ kv_raw, const hip_bfloat16* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ valid_count_dev,
    std::int32_t pos0_host, std::int32_t ring_mask, float eps,
    hip_bfloat16* __restrict__ k_ring, hip_bfloat16* __restrict__ v_ring) {
    const int t = int(blockIdx.x);
    if (valid_count_dev && t >= *valid_count_dev) return;
    const std::int32_t pos  = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const std::int32_t slot = pos & ring_mask;
    const int head          = int(blockIdx.y);
    const int tid           = int(threadIdx.x);
    const hip_bfloat16* row = kv_raw + std::size_t(t) * (2 * kDflashKvDim);
    if (head >= kDflashKvHeads) {
        const int vh = head - kDflashKvHeads;
        const hip_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        hip_bfloat16* dst = v_ring + std::size_t(slot) * kDflashKvDim + vh * kDflashHeadDim;
        dst[tid]     = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }
    __shared__ float warp_ss[2];
    const hip_bfloat16* src = row + head * kDflashHeadDim;
    const float x0 = bf2f(src[tid]);
    const float x1 = bf2f(src[tid + 64]);
    float ss       = df_warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);
    const float n0 = x0 * rstd * bf2f(k_norm_w[tid]);
    const float n1 = x1 * rstd * bf2f(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);
    hip_bfloat16* dst = k_ring + std::size_t(slot) * kDflashKvDim + head * kDflashHeadDim;
    dst[tid]      = f2bf(n0 * c - n1 * s);
    dst[tid + 64] = f2bf(n1 * c + n0 * s);
}

// 4. Fused block embed + layer-0 norm + frontier.
__global__ __launch_bounds__(256) void embed_block_kernel(
    const hip_bfloat16* __restrict__ embed_table, const std::int32_t* __restrict__ anchor_dev,
    std::int32_t mask_token_id, const hip_bfloat16* __restrict__ ln0_w, float eps,
    hip_bfloat16* __restrict__ x_out, hip_bfloat16* __restrict__ norm0_out,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ add_count_dev,
    std::int32_t* __restrict__ frontier_out) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (t == 0 && tid == 0 && frontier_out) {
        *frontier_out = (pos0_dev ? *pos0_dev : 0) + (add_count_dev ? *add_count_dev : 0);
    }
    __shared__ float smem[8];
    const std::int32_t tok = (t == 0) ? *anchor_dev : mask_token_id;
    const uint4 xv = reinterpret_cast<const uint4*>(
        embed_table + std::size_t(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + std::size_t(t) * kDflashHidden)[tid] = xv;
    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    const auto* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = bf2f(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<hip_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = f2bf(vals[i] * rstd * bf2f(wb[i]));
    reinterpret_cast<uint4*>(norm0_out + std::size_t(t) * kDflashHidden)[tid] = ov;
}

// 5. Dynamic grouped 2-tap convolution.
__global__ __launch_bounds__(256) void conv_prepare_kernel(
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ proj,
    const hip_bfloat16* __restrict__ base_kernel, hip_bfloat16* __restrict__ y) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int g   = tid >> 1;
    const hip_bfloat16* pr = proj + std::size_t(t) * 512;
    const float d0 = bf2f(pr[g]);
    const float d1 = bf2f(pr[kDflashConvGroups + g]);
    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(x + std::size_t(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const hip_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const hip_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const hip_bfloat16*>(&x0v);
    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const hip_bfloat16*>(&x1v);
    if (t >= 1) x1v = reinterpret_cast<const uint4*>(x + std::size_t(t - 1) * kDflashHidden)[tid];
    uint4 ov;
    auto* ob = reinterpret_cast<hip_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (bf2f(b0[i]) + d0) * bf2f(x0[i]);
        if (t >= 1) acc += (bf2f(b1[i]) + d1) * bf2f(x1[i]);
        ob[i] = f2bf(acc);
    }
    reinterpret_cast<uint4*>(y + std::size_t(t) * kDflashHidden)[tid] = ov;
}

__global__ __launch_bounds__(256) void conv_finish_kernel(
    const hip_bfloat16* __restrict__ sub, const hip_bfloat16* __restrict__ proj,
    const hip_bfloat16* __restrict__ base_kernel, hip_bfloat16* __restrict__ residual,
    const hip_bfloat16* __restrict__ norm_w, std::int32_t norm_start_row, float eps,
    hip_bfloat16* __restrict__ norm_out) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int g   = tid >> 1;
    __shared__ float smem[8];
    const hip_bfloat16* pr = proj + std::size_t(t) * 512;
    const float d0 = bf2f(pr[2 * kDflashConvGroups + g]);
    const float d1 = bf2f(pr[3 * kDflashConvGroups + g]);
    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(sub + std::size_t(t) * kDflashHidden)[tid];
    const uint4 rv  = reinterpret_cast<const uint4*>(residual + std::size_t(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const hip_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const hip_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const hip_bfloat16*>(&x0v);
    const auto* rb = reinterpret_cast<const hip_bfloat16*>(&rv);
    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const hip_bfloat16*>(&x1v);
    if (t >= 1) x1v = reinterpret_cast<const uint4*>(sub + std::size_t(t - 1) * kDflashHidden)[tid];
    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<hip_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (bf2f(b0[i]) + d0) * bf2f(x0[i]);
        if (t >= 1) acc += (bf2f(b1[i]) + d1) * bf2f(x1[i]);
        const float conv_bf = bf2f(f2bf(acc));
        const float sum     = conv_bf + bf2f(rb[i]);
        const hip_bfloat16 sb = f2bf(sum);
        rnewb[i] = sb;
        svals[i] = bf2f(sb);
        ss += svals[i] * svals[i];
    }
    reinterpret_cast<uint4*>(residual + std::size_t(t) * kDflashHidden)[tid] = rnewv;
    if (t < norm_start_row) return;
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const auto* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<hip_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) nob[i] = f2bf(svals[i] * rstd * bf2f(wb[i]));
    reinterpret_cast<uint4*>(norm_out + std::size_t(t - norm_start_row) * kDflashHidden)[tid] = nov;
}

// 6. Q/K head RMSNorm + NeoX RoPE (separate q/k/v projections) + V copy.
__global__ __launch_bounds__(64) void qk_norm_rope_kernel(
    const hip_bfloat16* __restrict__ q_in, const hip_bfloat16* __restrict__ k_in,
    const hip_bfloat16* __restrict__ v_in, const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w, const std::int32_t* __restrict__ frontier_dev,
    float eps, hip_bfloat16* __restrict__ q_out, hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ v_out) {
    const int t    = int(blockIdx.x);
    const int head = int(blockIdx.y);  // 0..15 Q, 16..17 K, 18..19 V
    const int tid  = int(threadIdx.x);
    if (head >= kDflashQHeads + kDflashKvHeads) {
        const int vh = head - (kDflashQHeads + kDflashKvHeads);
        const hip_bfloat16* src = v_in + std::size_t(t) * kDflashKvDim + vh * kDflashHeadDim;
        hip_bfloat16* dst       = v_out + std::size_t(t) * kDflashKvDim + vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }
    __shared__ float warp_ss[2];
    const bool is_q = head < kDflashQHeads;
    const hip_bfloat16* src =
        is_q ? q_in + std::size_t(t) * kDflashHidden + head * kDflashHeadDim
             : k_in + std::size_t(t) * kDflashKvDim + (head - kDflashQHeads) * kDflashHeadDim;
    const hip_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    const float x0 = bf2f(src[tid]);
    const float x1 = bf2f(src[tid + 64]);
    float ss       = df_warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);
    const float n0 = x0 * rstd * bf2f(nw[tid]);
    const float n1 = x1 * rstd * bf2f(nw[tid + 64]);
    float s, c;
    rope_sincos(*frontier_dev + t, tid, s, c);
    hip_bfloat16* dst =
        is_q ? q_out + std::size_t(t) * kDflashHidden + head * kDflashHeadDim
             : k_out + std::size_t(t) * kDflashKvDim + (head - kDflashQHeads) * kDflashHeadDim;
    dst[tid]      = f2bf(n0 * c - n1 * s);
    dst[tid + 64] = f2bf(n1 * c + n0 * s);
}

// 7. Split-K sliding-window GQA.
constexpr int kAttnTileKeys = 16;
static_assert(kAttnTileKeys * kDflashHeadDim * sizeof(hip_bfloat16) * 2 < kLdsBudget,
              "DFlash attention LDS");

__global__ __launch_bounds__(256) void swa_split_kernel(
    const hip_bfloat16* __restrict__ q, const hip_bfloat16* __restrict__ k_block,
    const hip_bfloat16* __restrict__ v_block, const hip_bfloat16* __restrict__ k_ring,
    const hip_bfloat16* __restrict__ v_ring, const std::int32_t* __restrict__ frontier_dev,
    std::int32_t B, std::int32_t sliding_window, std::int32_t ring_mask, bool is_causal,
    float* __restrict__ split_ws, bool fast) {
    const int split_id = int(blockIdx.x);
    const int kv_h     = int(blockIdx.y);
    const int q_pair   = int(blockIdx.z);
    const int q_idx    = int(threadIdx.x) >> 5;
    const int lane     = int(threadIdx.x) & 31;
    const int qh0      = kv_h * 8 + q_pair * 2;
    const int qh1      = qh0 + 1;
    const std::int32_t frontier = *frontier_dev;
    const std::int32_t lo_all   = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t total_k  = hi_all - lo_all + 1;
    const std::int32_t per      = (total_k + kDflashAttnSplits - 1) / kDflashAttnSplits;
    const std::int32_t k_begin  = lo_all + split_id * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);
    const bool active_q = (q_idx < B);
    float* out0 = split_ws + ((std::int64_t(q_idx) * kDflashQHeads + qh0) * kDflashAttnSplits +
                              split_id) * kDflashAttnSplitStride;
    float* out1 = split_ws + ((std::int64_t(q_idx) * kDflashQHeads + qh1) * kDflashAttnSplits +
                              split_id) * kDflashAttnSplitStride;
    if (k_begin >= k_end) {
        if (active_q && lane == 0) {
            out0[kDflashHeadDim] = out1[kDflashHeadDim] = -INFINITY;
            out0[kDflashHeadDim + 1] = out1[kDflashHeadDim + 1] = 0.0f;
        }
        return;
    }
    const std::int32_t p_q   = frontier + q_idx;
    const std::int32_t my_lo = max(0, p_q - (sliding_window - 1));
    const std::int32_t my_hi = is_causal ? p_q : (frontier + B - 1);
    constexpr float kScale   = 0.08838834764831844f;
    float qr00 = 0, qr01 = 0, qr02 = 0, qr03 = 0, qr10 = 0, qr11 = 0, qr12 = 0, qr13 = 0;
    if (active_q) {
        const hip_bfloat16* q0_ptr =
            q + (std::int64_t(q_idx) * kDflashQHeads + qh0) * kDflashHeadDim + lane * 4;
        qr00 = float(q0_ptr[0]) * kScale; qr01 = float(q0_ptr[1]) * kScale;
        qr02 = float(q0_ptr[2]) * kScale; qr03 = float(q0_ptr[3]) * kScale;
        const hip_bfloat16* q1_ptr =
            q + (std::int64_t(q_idx) * kDflashQHeads + qh1) * kDflashHeadDim + lane * 4;
        qr10 = float(q1_ptr[0]) * kScale; qr11 = float(q1_ptr[1]) * kScale;
        qr12 = float(q1_ptr[2]) * kScale; qr13 = float(q1_ptr[3]) * kScale;
    }
    float o00 = 0, o01 = 0, o02 = 0, o03 = 0, m0 = -INFINITY, l0 = 0.0f;
    float o10 = 0, o11 = 0, o12 = 0, o13 = 0, m1 = -INFINITY, l1 = 0.0f;
    __shared__ __align__(16) hip_bfloat16 s_k[kAttnTileKeys][kDflashHeadDim];
    __shared__ __align__(16) hip_bfloat16 s_v[kAttnTileKeys][kDflashHeadDim];
    const int load_tk  = int(threadIdx.x) >> 4;
    const int load_dim = (int(threadIdx.x) & 15) * 8;
    for (std::int32_t p0 = k_begin; p0 < k_end; p0 += kAttnTileKeys) {
        const int count = min(kAttnTileKeys, k_end - p0);
        if (load_tk < count) {
            const std::int32_t p = p0 + load_tk;
            const hip_bfloat16* kp;
            const hip_bfloat16* vp;
            if (p < frontier) {
                const std::int32_t slot = p & ring_mask;
                kp = k_ring + std::int64_t(slot) * kDflashKvDim + kv_h * kDflashHeadDim + load_dim;
                vp = v_ring + std::int64_t(slot) * kDflashKvDim + kv_h * kDflashHeadDim + load_dim;
            } else {
                const std::int32_t b = p - frontier;
                kp = k_block + std::int64_t(b) * kDflashKvDim + kv_h * kDflashHeadDim + load_dim;
                vp = v_block + std::int64_t(b) * kDflashKvDim + kv_h * kDflashHeadDim + load_dim;
            }
            *reinterpret_cast<uint4*>(&s_k[load_tk][load_dim]) = *reinterpret_cast<const uint4*>(kp);
            *reinterpret_cast<uint4*>(&s_v[load_tk][load_dim]) = *reinterpret_cast<const uint4*>(vp);
        }
        __syncthreads();
        if (active_q) {
            const int tk_begin = max(0, my_lo - p0);
            const int tk_end   = min(count, my_hi - p0 + 1);
            for (int tk = tk_begin; tk < tk_end; ++tk) {
                // QWR_W12_CITADEL_DFLASH: one 8-byte LDS load per head-dim quad instead of four
                // 2-byte loads (same values, same order), and the two warp reductions are
                // interleaved so their shuffle chains overlap. Both keep every fp add identical.
                float kf0, kf1, kf2, kf3;
                float vf0, vf1, vf2, vf3;
                if (fast) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[tk][lane * 4]);
                    const uint2 vv = *reinterpret_cast<const uint2*>(&s_v[tk][lane * 4]);
                    const auto* kb = reinterpret_cast<const hip_bfloat16*>(&kv);
                    const auto* vb = reinterpret_cast<const hip_bfloat16*>(&vv);
                    kf0 = float(kb[0]); kf1 = float(kb[1]);
                    kf2 = float(kb[2]); kf3 = float(kb[3]);
                    vf0 = float(vb[0]); vf1 = float(vb[1]);
                    vf2 = float(vb[2]); vf3 = float(vb[3]);
                } else {
                    kf0 = float(s_k[tk][lane * 4 + 0]);
                    kf1 = float(s_k[tk][lane * 4 + 1]);
                    kf2 = float(s_k[tk][lane * 4 + 2]);
                    kf3 = float(s_k[tk][lane * 4 + 3]);
                    vf0 = float(s_v[tk][lane * 4 + 0]);
                    vf1 = float(s_v[tk][lane * 4 + 1]);
                    vf2 = float(s_v[tk][lane * 4 + 2]);
                    vf3 = float(s_v[tk][lane * 4 + 3]);
                }
                float d0 = fmaf(qr00, kf0, fmaf(qr01, kf1, fmaf(qr02, kf2, qr03 * kf3)));
                float d1 = fmaf(qr10, kf0, fmaf(qr11, kf1, fmaf(qr12, kf2, qr13 * kf3)));
                if (fast) {
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor(d0, off);
                        d1 += __shfl_xor(d1, off);
                    }
                } else {
                    d0 = df_warp_sum(d0);
                    d1 = df_warp_sum(d1);
                }
                const float m0n = fmaxf(m0, d0);
                const float a0  = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m0n);
                const float w0  = __expf(d0 - m0n);
                l0 = fmaf(l0, a0, w0); m0 = m0n;
                const float m1n = fmaxf(m1, d1);
                const float a1  = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m1n);
                const float w1  = __expf(d1 - m1n);
                l1 = fmaf(l1, a1, w1); m1 = m1n;
                o00 = fmaf(o00, a0, w0 * vf0); o01 = fmaf(o01, a0, w0 * vf1);
                o02 = fmaf(o02, a0, w0 * vf2); o03 = fmaf(o03, a0, w0 * vf3);
                o10 = fmaf(o10, a1, w1 * vf0); o11 = fmaf(o11, a1, w1 * vf1);
                o12 = fmaf(o12, a1, w1 * vf2); o13 = fmaf(o13, a1, w1 * vf3);
            }
        }
        __syncthreads();
    }
    if (active_q) {
        *reinterpret_cast<float4*>(out0 + lane * 4) = make_float4(o00, o01, o02, o03);
        *reinterpret_cast<float4*>(out1 + lane * 4) = make_float4(o10, o11, o12, o13);
        if (lane == 0) {
            out0[kDflashHeadDim] = m0; out0[kDflashHeadDim + 1] = l0;
            out1[kDflashHeadDim] = m1; out1[kDflashHeadDim + 1] = l1;
        }
    }
}

__global__ __launch_bounds__(32) void swa_merge_kernel(const float* __restrict__ split_ws,
                                                       hip_bfloat16* __restrict__ out) {
    static_assert(kDflashAttnSplits == 32);
    const int qh    = int(blockIdx.x);
    const int q_idx = int(blockIdx.y);
    const int lane  = int(threadIdx.x);
    const float* base = split_ws + (std::int64_t(q_idx) * kDflashQHeads + qh) *
                                       kDflashAttnSplits * kDflashAttnSplitStride;
    const float* my_p = base + lane * kDflashAttnSplitStride;
    const float my_m  = my_p[kDflashHeadDim];
    const float my_l  = my_p[kDflashHeadDim + 1];
    const float m_max = df_warp_max(my_l > 0.0f ? my_m : -INFINITY);
    const float my_w  = (my_l > 0.0f) ? __expf(my_m - m_max) : 0.0f;
    const float l_tot = df_warp_sum(my_l * my_w);
    const unsigned active = __ballot(my_l > 0.0f);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    unsigned mask = active;
    while (mask) {
        const int s = __ffs(mask) - 1;
        mask &= mask - 1;
        const float w = __shfl(my_w, s);
        const float4 v = *reinterpret_cast<const float4*>(base + s * kDflashAttnSplitStride + lane * 4);
        a0 = fmaf(v.x, w, a0); a1 = fmaf(v.y, w, a1);
        a2 = fmaf(v.z, w, a2); a3 = fmaf(v.w, w, a3);
    }
    const float inv = 1.0f / l_tot;
    uint2 ov;
    auto* ob = reinterpret_cast<hip_bfloat16*>(&ov);
    ob[0] = f2bf(a0 * inv); ob[1] = f2bf(a1 * inv);
    ob[2] = f2bf(a2 * inv); ob[3] = f2bf(a3 * inv);
    *reinterpret_cast<uint2*>(out + (std::int64_t(q_idx) * kDflashQHeads + qh) * kDflashHeadDim +
                              lane * 4) = ov;
}

// 8. exact top-16.
__device__ __forceinline__ unsigned long long df_order_key(float s, std::int32_t id) {
    const std::uint32_t f = __float_as_uint(s);
    const std::uint32_t o = (f & 0x80000000u) ? ~f : (f | 0x80000000u);
    return (static_cast<unsigned long long>(o) << 32) |
           static_cast<unsigned long long>(0xFFFFFFFFu - std::uint32_t(id));
}
__device__ __forceinline__ float df_key_score(unsigned long long k) {
    const std::uint32_t o = std::uint32_t(k >> 32);
    const std::uint32_t f = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(f);
}
__device__ __forceinline__ std::int32_t df_key_id(unsigned long long k) {
    return std::int32_t(0xFFFFFFFFu - std::uint32_t(k & 0xFFFFFFFFu));
}

__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor(v, stride);
            const bool lo = ((lane & stride) == 0);
            const bool take_max = (lo != asc);
            v = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}
__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in16, int lane) {
    const unsigned long long from_lo = __shfl_xor(in16, 16);
    const unsigned long long v       = (lane < 16) ? top16 : from_lo;
    return warp_sort32_desc(v, lane);
}
// Merge a 32-lane descending vector with another 32-lane candidate vector, keeping the 32 largest
// keys one per lane, descending. Sorting the candidate vector and pairing lane i with element
// 31-i is the pairwise-max step of a 64-element bitonic merge, so the result is the exact top-32 of
// the union. Keys are unique (the low 32 bits carry the token id), so ties are impossible.
__device__ __forceinline__ unsigned long long warp_merge_top32(unsigned long long top32,
                                                               unsigned long long in32, int lane) {
    const unsigned long long sorted = warp_sort32_desc(in32, lane);
    const unsigned long long mirror = __shfl(sorted, 31 - lane);
    const unsigned long long m      = (top32 > mirror) ? top32 : mirror;
    return warp_sort32_desc(m, lane);
}

__global__ __launch_bounds__(256) void topk16_stage1_kernel(const float* __restrict__ logits,
                                                            std::int32_t vocab,
                                                            unsigned long long* __restrict__ ws) {
    const int tile = int(blockIdx.x);
    const int row  = int(blockIdx.y);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const float* rowp = logits + std::int64_t(row) * vocab;
    const int tile_len = (vocab + kDflashTopkTiles - 1) / kDflashTopkTiles;
    const int t_begin  = tile * tile_len;
    const int t_end    = min(vocab, t_begin + tile_len);
    unsigned long long top16 = 0ull;
    for (int base = t_begin + warp * 32; base < t_end; base += 256) {
        const int v = base + lane;
        const unsigned long long key = (v < t_end) ? df_order_key(rowp[v], v) : 0ull;
        const unsigned long long th = __shfl(top16, 15);
        if (__any(key > th)) {
            const bool any_lo = (__ballot(key > th) & 0xFFFFu) != 0u;
            if (any_lo) top16 = warp_merge_top16(top16, key, lane);
            const unsigned long long hi_key = __shfl_xor(key, 16);
            const unsigned long long th2    = __shfl(top16, 15);
            const bool any_hi = (__ballot(hi_key > th2) & 0xFFFFu) != 0u;
            if (any_hi) top16 = warp_merge_top16(top16, hi_key, lane);
        }
    }
    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged = warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            ws[(std::int64_t(row) * kDflashTopkTiles + tile) * kDflashSelectorTopK + lane] = merged;
        }
    }
}

__global__ __launch_bounds__(256) void topk16_stage2_kernel(
    const unsigned long long* __restrict__ tile_ws, std::int32_t num_tiles,
    const std::int32_t* __restrict__ id_map, const float* __restrict__ supp_logits,
    const std::int32_t* __restrict__ supp_ids, const std::int32_t* __restrict__ supp_count_dev,
    float* __restrict__ out_vals, std::int32_t* __restrict__ out_ids, bool prune) {
    const int row  = int(blockIdx.x);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const unsigned long long* row_tiles =
        tile_ws + std::int64_t(row) * num_tiles * kDflashSelectorTopK;
    unsigned long long top16 = 0ull;
    for (int t = warp; t < num_tiles; t += 8) {
        const unsigned long long cand =
            (lane < kDflashSelectorTopK) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        // QWR_W12_CITADEL_DFLASH: per-tile blocks are written sorted descending, so lane 0 is the
        // tile maximum and the running 16th largest (lane 15) is a hard cut. A tile whose max
        // cannot beat it cannot contribute to the row top-16, so the bitonic merge is skipped --
        // identical result, and most tiles short-circuit once the running list is warm.
        bool take = true;
        if (prune) {
            const unsigned long long th = __shfl(top16, kDflashSelectorTopK - 1);
            take = __shfl(cand, 0) > th;
        }
        if (take) top16 = warp_merge_top16(top16, cand, lane);
    }
    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();
    unsigned long long merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged = warp_merge_top16(merged, cand, lane);
        }
        if (id_map && lane < 16 && merged != 0ull) {
            const int local = df_key_id(merged);
            merged = df_order_key(df_key_score(merged), id_map[local]);
        }
        if (id_map) merged = warp_merge_top16(merged, 0ull, lane);
    }
    if (supp_logits && supp_ids && supp_count_dev) {
        const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
        if (n_supp > 0) {
            const float* srow = supp_logits + std::int64_t(row) * kDflashMaxSupplement;
            unsigned long long stop16 = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const unsigned long long key =
                    (j < n_supp) ? df_order_key(srow[j], supp_ids[j]) : 0ull;
                const unsigned long long th = __shfl(stop16, 15);
                if (__any(key > th)) {
                    const bool any_lo = (__ballot(key > th) & 0xFFFFu) != 0u;
                    if (any_lo) stop16 = warp_merge_top16(stop16, key, lane);
                    const unsigned long long hi_key = __shfl_xor(key, 16);
                    const unsigned long long th2    = __shfl(stop16, 15);
                    const bool any_hi = (__ballot(hi_key > th2) & 0xFFFFu) != 0u;
                    if (any_hi) stop16 = warp_merge_top16(stop16, hi_key, lane);
                }
            }
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
                    merged = warp_merge_top16(merged, cand, lane);
                }
            }
        }
    }
    if (warp == 0 && lane < 16) {
        out_vals[row * kDflashSelectorTopK + lane] = df_key_score(merged);
        out_ids[row * kDflashSelectorTopK + lane]  = df_key_id(merged);
    }
}

// 8a-32. Widen the merged candidate list to top-32 over the same per-tile top-16 blocks. The first
// 16 entries are bit-identical to topk16_stage2_kernel's output (a global top-16 element is always
// in its tile's top-16), which is what keeps a greedy walk unchanged. The supplement path is not
// supported: it is capped at 16 candidates and only the legacy extraction uses it.
__global__ __launch_bounds__(256) void topk32_stage2_kernel(
    const unsigned long long* __restrict__ tile_ws, std::int32_t num_tiles,
    const std::int32_t* __restrict__ id_map, float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids, bool prune) {
    const int row  = int(blockIdx.x);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const unsigned long long* row_tiles =
        tile_ws + std::int64_t(row) * num_tiles * kDflashSelectorTopK;
    unsigned long long top32 = 0ull;
    for (int t = warp; t < num_tiles; t += 8) {
        const unsigned long long cand =
            (lane < kDflashSelectorTopK) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        // Same hard cut as the top-16 merge: top32 stays sorted descending in all 32 lanes, so the
        // running minimum (lane 31) bounds any tile that could still place.
        bool take = true;
        if (prune) {
            const unsigned long long th = __shfl(top32, kDflashDraftSupportMax - 1);
            take = __shfl(cand, 0) > th;
        }
        if (take) top32 = warp_merge_top32(top32, cand, lane);
    }
    __shared__ unsigned long long smem[8][kDflashDraftSupportMax];
    smem[warp][lane] = top32;
    __syncthreads();
    if (warp == 0) {
        unsigned long long merged = smem[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) merged = warp_merge_top32(merged, smem[w][lane], lane);
        if (id_map) {
            merged = df_order_key(df_key_score(merged), id_map[df_key_id(merged)]);
            merged = warp_sort32_desc(merged, lane);
        }
        out_vals[row * kDflashDraftSupportMax + lane] = df_key_score(merged);
        out_ids[row * kDflashDraftSupportMax + lane]  = df_key_id(merged);
    }
}

// 8b. supplement row scorer over a target lm_head matrix.
__global__ __launch_bounds__(128) void supplement_kernel(const hip_bfloat16* __restrict__ x,
                                                         int rows, DFMat lm,
                                                         const std::int32_t* __restrict__ ids,
                                                         const std::int32_t* __restrict__ count,
                                                         float* __restrict__ supp) {
    const int n_supp = min(*count, kDflashMaxSupplement);
    const int warp   = int(threadIdx.x) >> 5;
    const int lane   = int(threadIdx.x) & 31;
    const int r      = int(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;
    const int tok = ids[r];
    const std::uint8_t* wrow = lm.data + std::int64_t(tok) * lm.row_bytes;
    for (int s = 0; s < rows; ++s) {
        const hip_bfloat16* xr = x + std::int64_t(s) * lm.k;
        float acc = 0.0f;
        for (int i = lane; i < lm.k; i += 32) acc = fmaf(df_deq(lm.type, wrow, i), bf2f(xr[i]), acc);
        const float tot = df_warp_sum(acc);
        if (lane == 0) supp[std::int64_t(s) * kDflashMaxSupplement + r] = tot;
    }
}

// 9. Selector walk.
__device__ __forceinline__ std::uint64_t df_splitmix(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float df_uniform(std::uint64_t seed, std::int32_t pos,
                                            std::int32_t purpose, std::uint32_t seq) {
    std::uint64_t s = seed ^ (std::uint64_t(std::uint32_t(pos)) << 32) ^
                      (std::uint64_t(std::uint32_t(purpose)) << 16) ^ seq;
    const std::uint64_t v = df_splitmix(s);
    return float((v >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

template <bool Wide>
__global__ __launch_bounds__(256) void select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, DFMat pred_cb, DFMat succ_cb,
    const std::int32_t* __restrict__ anchor_dev, const std::int32_t* __restrict__ frontier_dev,
    const std::uint32_t* __restrict__ seq_dev, const SamplingConfig* __restrict__ cfg_ptr,
    std::int32_t slots, std::int32_t* __restrict__ drafts,
    DraftDistribution* __restrict__ dists, std::int32_t support, bool fast, DfAcceptCfg ac) {
    const int r     = int(threadIdx.x);
    const int lane  = r & 31;
    const int warp  = r >> 5;
    (void)ac;
    __shared__ float red[8][kDflashDraftSupportMax];
    __shared__ float scores[kDflashDraftSupportMax];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashDraftSupportMax];
    // QWR_W12_OV1_DF_ACCEPT: warp-sorted candidate list for the alpha-exact q.
    static_assert(kDflashDraftSupportMax <= 32,
                  "the warp q-build maps one candidate per lane (32-wide wavefront)");
    __shared__ std::int32_t s_order[kDflashDraftSupportMax];
    __shared__ float s_ordprob[kDflashDraftSupportMax];
    __shared__ float s_ordtotal;
    const SamplingConfig cfg = *cfg_ptr;
    const bool greedy        = !(cfg.temperature > 0.0f);
    const std::int32_t frontier = *frontier_dev;
    const std::uint32_t seq     = seq_dev ? *seq_dev : 0u;
    constexpr int kQCap = kDflashDraftQCap < kDraftSupport ? kDflashDraftQCap : kDraftSupport;
    if (r == 0) s_pred = *anchor_dev;
    __syncthreads();

    const int block_of = r >> 5;
    const int elem     = r & 31;
    // `support` is the input stride (16 or 32). The greedy walk always scores the native top-16
    // prefix so its draft stream is unchanged; a sampled wide walk scores the whole support and
    // truncates the exported q to kQCap (the plain sampler's top-20 semantics).
    const int stride = Wide ? support : kDflashSelectorTopK;
    const int nsel   = Wide ? (greedy ? kDflashSelectorTopK : support) : kDflashSelectorTopK;

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (r < stride) s_cids[r] = topk_ids[i * stride + r];
        __syncthreads();

        // p_g[r] = pred_cb[pred][r] * g_proj[i][r]
        const std::uint8_t* prow = pred_cb.data + std::int64_t(pred) * pred_cb.row_bytes;
        float pg = 0.0f;
        {
            const std::uint8_t* p = prow + std::size_t(block_of) * 34;
            const float d = df_half(p);
            const auto* q = reinterpret_cast<const std::int8_t*>(p + 2);
            pg = d * float(q[elem]) * g_proj[i * kDflashSelectorRank + r];
        }
        for (int c = 0; c < nsel; ++c) {
            const std::int32_t cid = s_cids[c];
            const std::uint8_t* srow = succ_cb.data + std::int64_t(cid) * succ_cb.row_bytes;
            const std::uint8_t* p = srow + std::size_t(block_of) * 34;
            const float d = df_half(p);
            const auto* q = reinterpret_cast<const std::int8_t*>(p + 2);
            float acc = pg * (d * float(q[elem]));
            acc = df_warp_sum(acc);
            // QWR_W12_CITADEL_DFLASH: each warp owns red[warp][c], so the whole candidate list is
            // gathered back-to-back (memory-level parallelism) with a single shared sync per slot.
            // r == 0 still sums warps 0..7 in order, so the fused score is bit-identical to the
            // per-candidate sync walk below.
            if (fast) {
                if (lane == 0) red[warp][c] = acc;
            } else {
                if (lane == 0) red[warp][0] = acc;
                __syncthreads();
                if (r == 0) {
                    float dot = 0.0f;
                    for (int w = 0; w < 8; ++w) dot += red[w][0];
                    scores[c] = topk_vals[i * stride + c] + dot;
                }
                __syncthreads();
            }
        }
        if (fast) {
            __syncthreads();
            if (r == 0) {
                for (int c = 0; c < nsel; ++c) {
                    float dot = 0.0f;
                    for (int w = 0; w < 8; ++w) dot += red[w][c];
                    scores[c] = topk_vals[i * stride + c] + dot;
                }
            }
            __syncthreads();
        }

        // ---- QWR_W12_OV1_DF_ACCEPT: alpha-exact draft q -------------------------------------
        // alpha(p, q) = sum_c min(p_c, q_c) is maximised by q == p over the verifier's own support
        // (the semantic top-20). No min_p / top_p / top_k truncation: those describe what the plain
        // sampler does to p, and re-applying them to q deletes proposal mass that p still owns.
        // The only remaining shaping knob is the temperature factor (flag block at the top of file).
        bool ovl_done = false;
        if constexpr (Wide) {
            if (ac.on && !greedy) {
                ovl_done = true;
                if (r < kDflashDraftSupportMax) {
                    const int c = lane;   // one candidate per lane (candidate list <= warp width)
                    float sv    = (c < nsel) ? scores[c] : -INFINITY;
                    if (c < nsel && cfg.token_counts != nullptr &&
                        (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f)) {
                        const int cc = cfg.token_counts[s_cids[c]];
                        if (cc > 0) sv -= cfg.presence_penalty + cfg.frequency_penalty * float(cc);
                    }
                    const float mx   = df_warp_max(sv);
                    const float temp = ac.temp * (1.0f + ac.temp_decay * float(i)) * cfg.temperature;
                    const float p    = (c < nsel) ? __expf((sv - mx) / temp) : 0.0f;
                    // The key carries the probability in its high word, so the existing exact
                    // warp sort yields "probability descending, token id ascending" and `p > 0` is a
                    // hard filter: a zero-probability entry would violate the verifier's positivity
                    // contract (head.h) and discard the whole slot's proposal.
                    unsigned long long key = (c < nsel && p > 0.0f) ? df_order_key(p, c) : 0ull;
                    key                    = warp_sort32_desc(key, lane);
                    const float total      = df_warp_sum((c < nsel) ? p : 0.0f);
                    s_order[lane]          = (key != 0ull) ? df_key_id(key) : -1;
                    s_ordprob[lane]        = (key != 0ull) ? df_key_score(key) : 0.0f;
                    if (lane == 0) s_ordtotal = total;
                }
                __syncthreads();
                if (r == 0) {
                    const int cap      = nsel < kQCap ? nsel : kQCap;
                    const float target = ac.mass * s_ordtotal;
                    int n              = 0;
                    float cum          = 0.0f;
                    for (int j = 0; j < cap; ++j) {
                        if (s_order[j] < 0) break;
                        cum += s_ordprob[j];
                        n = j + 1;
                        if (cum >= target) break;
                    }
                    if (n < 1) n = 1;
                    float ssum = 0.0f;
                    for (int j = 0; j < n; ++j) ssum += s_ordprob[j];
                    const float inv = (ssum > 0.0f) ? (1.0f / ssum) : 1.0f;
                    const float u   = df_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                    float cdf       = 0.0f;
                    int pick        = n - 1;
                    for (int j = 0; j < n; ++j) {
                        cdf += s_ordprob[j] * inv;
                        if (u < cdf) { pick = j; break; }
                    }
                    if (dists) {
                        dists[i].n = n;
                        for (int j = 0; j < n; ++j) {
                            dists[i].ids[j]   = s_cids[s_order[j]];
                            dists[i].probs[j] = s_ordprob[j] * inv;
                        }
                    }
                    const std::int32_t chosen = s_cids[s_order[pick]];
                    drafts[i]                 = chosen;
                    s_pred                    = chosen;
                }
            }
        }
        if (!ovl_done && r == 0) {
            int best = 0;
            if (greedy) {
                float bs = scores[0];
                for (int c = 1; c < nsel; ++c) {
                    if (scores[c] > bs) { bs = scores[c]; best = c; }
                }
                if constexpr (Wide) {
                    if (dists) {
                        dists[i].n        = 1;
                        dists[i].ids[0]   = s_cids[best];
                        dists[i].probs[0] = 1.0f;
                    }
                } else {
                    if (dists) dists[i].n = 0;
                }
            } else if constexpr (Wide) {
                // ---- W5 calibrated q -------------------------------------------------------
                // Same semantic truncation as the plain sampler: temperature softmax, descending
                // sort, top-20 cap (top_k may lower it), min_p then top_p, renormalize. The draw
                // is an inverse-CDF on the exact exported probabilities.
                const bool penalties = cfg.presence_penalty != 0.0f ||
                                       cfg.frequency_penalty != 0.0f;
                float mx = -INFINITY;
                for (int c = 0; c < nsel; ++c) {
                    float s = scores[c];
                    if (penalties && cfg.token_counts != nullptr) {
                        const int cc = cfg.token_counts[s_cids[c]];
                        if (cc > 0) {
                            s -= cfg.presence_penalty + cfg.frequency_penalty * float(cc);
                        }
                    }
                    scores[c] = s;
                    mx        = fmaxf(mx, s);
                }
                const float inv_t = 1.0f / cfg.temperature;
                float probs[kDflashDraftSupportMax];
                for (int c = 0; c < nsel; ++c) probs[c] = __expf((scores[c] - mx) * inv_t);

                int order[kDflashDraftSupportMax];
                for (int c = 0; c < nsel; ++c) order[c] = c;
                for (int a = 1; a < nsel; ++a) {  // stable descending sort by probability
                    const int key = order[a];
                    int b         = a - 1;
                    while (b >= 0 && probs[order[b]] < probs[key]) {
                        order[b + 1] = order[b];
                        --b;
                    }
                    order[b + 1] = key;
                }
                int cap = nsel < kQCap ? nsel : kQCap;
                if (cfg.top_k > 0 && cfg.top_k < cap) cap = cfg.top_k;
                const float e0           = probs[order[0]];
                const float min_p_thresh = cfg.min_p > 0.0f ? cfg.min_p * e0 : -1.0f;
                const bool top_p_active  = cfg.top_p < 1.0f;
                float cap_sum            = 0.0f;
                for (int j = 0; j < cap; ++j) cap_sum += probs[order[j]];
                const float top_p_target = cfg.top_p * cap_sum;
                float cum                = 0.0f;
                int n                    = 0;
                for (int j = 0; j < cap; ++j) {
                    if (min_p_thresh >= 0.0f && probs[order[j]] < min_p_thresh) break;
                    cum += probs[order[j]];
                    n = j + 1;
                    if (top_p_active && cum >= top_p_target) break;
                }
                if (n < 1) n = 1;
                float ssum = 0.0f;
                for (int j = 0; j < n; ++j) ssum += probs[order[j]];
                const float inv = 1.0f / ssum;
                for (int j = 0; j < n; ++j) probs[order[j]] *= inv;

                const float u = df_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                float cdf     = 0.0f;
                int pick      = n - 1;
                for (int j = 0; j < n; ++j) {
                    cdf += probs[order[j]];
                    if (u < cdf) { pick = j; break; }
                }
                if (dists) {
                    dists[i].n = n;
                    for (int j = 0; j < n; ++j) {
                        dists[i].ids[j]   = s_cids[order[j]];
                        dists[i].probs[j] = probs[order[j]];
                    }
                }
                best = order[pick];
            } else {
                // Legacy sampled path (Wide == false): behaviour and arithmetic unchanged.
                float mx = scores[0];
                for (int c = 1; c < nsel; ++c) mx = fmaxf(mx, scores[c]);
                const float inv_t = 1.0f / cfg.temperature;
                float probs[kDflashSelectorTopK];
                float z = 0.0f;
                for (int c = 0; c < nsel; ++c) {
                    probs[c] = __expf((scores[c] - mx) * inv_t);
                    z += probs[c];
                }
                const float iz = 1.0f / z;
                for (int c = 0; c < nsel; ++c) probs[c] *= iz;
                if (dists) {
                    dists[i].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        dists[i].ids[c] = s_cids[c];
                        dists[i].probs[c] = probs[c];
                    }
                }
                const float u = df_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                float cdf = 0.0f;
                best      = kDflashSelectorTopK - 1;
                for (int c = 0; c < kDflashSelectorTopK; ++c) {
                    cdf += probs[c];
                    if (u < cdf) { best = c; break; }
                }
            }
            const std::int32_t chosen = s_cids[best];
            drafts[i] = chosen;
            s_pred    = chosen;
        }
        __syncthreads();
    }
}

// PLE IQ4_NL rows.
__global__ __launch_bounds__(128) void ple_dequant_kernel(const std::uint8_t* __restrict__ rows,
                                                          hip_bfloat16* __restrict__ E) {
    const int t   = int(blockIdx.x);
    const int h   = int(blockIdx.y);   // 0..15
    const int tid = int(threadIdx.x);  // 0..127
    const std::uint8_t* row = rows + (std::size_t(t) * 16 + h) * 72;
    const int b = tid >> 5;
    const int j = tid & 31;
    const std::uint8_t* p = row + b * 18;
    const float d = df_half(p);
    const std::uint8_t q = p[2 + (j & 15)];
    const int v = (j < 16) ? (q & 0xF) : (q >> 4);
    E[std::size_t(t) * kDflashHidden + h * 128 + tid] = f2bf(d * float(kIq4nl[v]));
}

}  // namespace

// ---------------------------------------------------------------------------------------------
std::uint32_t dflash_row_bytes(DFType type, std::int32_t k) {
    switch (type) {
    case DFType::F32: return std::uint32_t(k) * 4;
    case DFType::F16: return std::uint32_t(k) * 2;
    case DFType::BF16: return std::uint32_t(k) * 2;
    case DFType::Q4_0: return std::uint32_t((k + 31) / 32) * 18;
    case DFType::Q8_0: return std::uint32_t((k + 31) / 32) * 34;
    case DFType::Q4_K: return std::uint32_t((k + 255) / 256) * 144;
    case DFType::Q5_K: return std::uint32_t((k + 255) / 256) * 176;
    case DFType::IQ4_NL: return std::uint32_t((k + 31) / 32) * 18;
    }
    throw std::invalid_argument("dflash_row_bytes: unknown type");
}

void dflash_gemv(const DFMat& w, const hip_bfloat16* x, std::int32_t rows, float* out,
                 hipStream_t stream) {
    if (!dfmat_valid(w) || rows <= 0) return;
    if (df_fast_ok(w, rows)) {
        df_launch_fast<false>(w, x, rows, nullptr, out, w.n, stream);
        return;
    }
    gemv_kernel<false><<<w.n, 256, 0, stream>>>(w, x, rows, nullptr, out, nullptr, nullptr, nullptr,
                                                w.n);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_gemv_bf16(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                      hip_bfloat16* out, hipStream_t stream) {
    if (!dfmat_valid(w) || rows <= 0) return;
    if (df_fast_ok(w, rows)) {
        df_launch_fast<true>(w, x, rows, out, nullptr, w.n, stream);
        return;
    }
    gemv_kernel<true><<<w.n, 256, 0, stream>>>(w, x, rows, out, nullptr, nullptr, nullptr, nullptr,
                                               w.n);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_gemv_bf16_strided(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                              hip_bfloat16* out, std::int32_t out_stride, hipStream_t stream) {
    if (!dfmat_valid(w) || rows <= 0) return;
    if (df_fast_ok(w, rows)) {
        df_launch_fast<true>(w, x, rows, out, nullptr, out_stride, stream);
        return;
    }
    gemv_kernel<true><<<w.n, 256, 0, stream>>>(w, x, rows, out, nullptr, nullptr, nullptr, nullptr,
                                               out_stride);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_embed_gather(const DFMat& table, const std::int32_t* tokens, std::int32_t rows,
                         float* X, hip_bfloat16* emb, hipStream_t stream) {
    if (!dfmat_valid(table) || rows <= 0) return;
    embed_gather_kernel<<<unsigned(rows), 256, 0, stream>>>(table, tokens, X, emb);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_embed_block_table(const DFMat& table, const std::int32_t* anchor_dev,
                              std::int32_t mask_token_id, const hip_bfloat16* ln0_w,
                              std::int32_t B, float eps, hip_bfloat16* x_out,
                              hip_bfloat16* norm0_out, const std::int32_t* pos0_dev,
                              const std::int32_t* add_count_dev, std::int32_t* frontier_out,
                              hipStream_t stream) {
    embed_block_table_kernel<<<unsigned(B), 256, 0, stream>>>(
        table, anchor_dev, mask_token_id, ln0_w, eps, x_out, norm0_out, pos0_dev, add_count_dev,
        frontier_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_gr_norm(const float* X, std::int32_t rows, const float* hc_norm,
                    hip_bfloat16* Xn, hipStream_t stream) {
    if (rows <= 0) return;
    gr_norm_kernel<<<unsigned(rows), 256, 0, stream>>>(X, hc_norm, Xn);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_gemv_epilogue(const DFMat& w, const hip_bfloat16* x, std::int32_t rows,
                          DFLinearEpilogue ep, void* out, float* inj,
                          const hip_bfloat16* xn, std::int32_t out_stride, hipStream_t stream) {
    if (!dfmat_valid(w) || rows <= 0) return;
    if (df_fast_ok(w, rows)) {
        const unsigned grid = unsigned((w.n + kFastWarps - 1) / kFastWarps);
        if (w.type == DFType::Q8_0) {
            gemv_pair_epi_kernel<DFType::Q8_0><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, int(ep), out, inj, xn, out_stride);
        } else if (w.type == DFType::Q4_K) {
            gemv_pair_epi_kernel<DFType::Q4_K><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, int(ep), out, inj, xn, out_stride);
        } else {
            gemv_pair_epi_kernel<DFType::Q4_0><<<grid, kFastThreads, 0, stream>>>(
                w.data, x, w.k, w.n, rows, w.row_bytes, int(ep), out, inj, xn, out_stride);
        }
        QWR_HIP_CHECK(hipGetLastError());
        return;
    }
    gemv_epi_kernel<<<w.n, 256, 0, stream>>>(w, x, rows, int(ep), out, inj, xn, out_stride);
    QWR_HIP_CHECK(hipGetLastError());
}

void dflash_gr_mix(const float* y, std::int32_t rows, const float* xn, float* mix,
                   std::int32_t width, hipStream_t stream) {
    if (rows <= 0 || width <= 0) return;
    const dim3 grid(unsigned(rows), unsigned((width + 255) / 256));
    gr_mix_kernel<<<grid, 256, 0, stream>>>(y, rows, xn, mix, width);
    QWR_HIP_CHECK(hipGetLastError());
}

void dflash_gr_split(const float* y, std::int32_t rows, std::int32_t down_rows, float* lo,
                     float* inj, hipStream_t stream) {
    if (rows <= 0 || down_rows <= 0) return;
    const dim3 grid(unsigned(rows), unsigned((down_rows + 255) / 256));
    gr_split_kernel<<<grid, 256, 0, stream>>>(y, down_rows, lo, inj);
    QWR_HIP_CHECK(hipGetLastError());
}

__global__ __launch_bounds__(256) void gather_rows_kernel(DFMat table,
                                                          const std::int32_t* __restrict__ tokens,
                                                          hip_bfloat16* __restrict__ out) {
    const int r   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const std::int32_t tok = tokens[r];
    const std::uint8_t* row = table.data + std::int64_t(tok) * table.row_bytes;
    for (int i = tid; i < table.k; i += 256) {
        out[std::size_t(r) * table.k + i] = f2bf(df_deq(table.type, row, i));
    }
}

__global__ __launch_bounds__(256) void swiglu_kernel(const hip_bfloat16* __restrict__ gate,
                                                     const hip_bfloat16* __restrict__ up,
                                                     std::int32_t cols,
                                                     hip_bfloat16* __restrict__ out) {
    const int t = int(blockIdx.x);
    const int c = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (c >= cols) return;
    const std::size_t i = std::size_t(t) * cols + c;
    const float g = bf2f(gate[i]);
    const float u = bf2f(up[i]);
    out[i] = f2bf(g / (1.0f + __expf(-g)) * u);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, hip_bfloat16* __restrict__ dst,
                                   std::int32_t n) {
    const std::int32_t stride = int(gridDim.x * blockDim.x);
    for (std::int32_t i = int(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride)
        dst[i] = f2bf(src[i]);
}
__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst,
                                  std::int32_t n) {
    const std::int32_t i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void pack_qkv_kernel(const hip_bfloat16* __restrict__ q,
                                const hip_bfloat16* __restrict__ k,
                                const hip_bfloat16* __restrict__ v,
                                hip_bfloat16* __restrict__ qkv, int T) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int per = 9216;
    if (i >= T * per) return;
    const int t = i / per;
    const int r = i % per;
    hip_bfloat16 val;
    if (r < 8192) {
        val = q[std::size_t(t) * 8192 + r];
    } else if (r < 8704) {
        val = k[std::size_t(t) * 512 + (r - 8192)];
    } else {
        val = v[std::size_t(t) * 512 + (r - 8704)];
    }
    qkv[std::size_t(t) * 9216 + r] = val;
}
__global__ void pack_indexer_kernel(const hip_bfloat16* __restrict__ q,
                                    const hip_bfloat16* __restrict__ k,
                                    hip_bfloat16* __restrict__ idx, int T) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int per = 640;
    if (i >= T * per) return;
    const int t = i / per;
    const int r = i % per;
    idx[std::size_t(t) * 640 + r] =
        (r < 512) ? q[std::size_t(t) * 512 + r] : k[std::size_t(t) * 128 + (r - 512)];
}

void dflash_gr_norm_down(const float* X, std::int32_t rows, const float* hc_norm,
                         const DFMat& down_inject, hip_bfloat16* Xn, float* inj,
                         hip_bfloat16* r, hipStream_t stream) {
    if (rows <= 0) return;
    gr_norm_kernel<<<unsigned(rows), 256, 0, stream>>>(X, hc_norm, Xn);
    QWR_HIP_CHECK(hipGetLastError());
    dflash_gemv_epilogue(down_inject, Xn, rows, DFLinearEpilogue::GrDownInject, r, inj, nullptr,
                         384, stream);
}

void dflash_gather_rows(const DFMat& table, const std::int32_t* tokens, std::int32_t rows,
                        hip_bfloat16* out, hipStream_t stream) {
    if (!dfmat_valid(table) || rows <= 0) return;
    gather_rows_kernel<<<unsigned(rows), 256, 0, stream>>>(table, tokens, out);
    QWR_HIP_CHECK(hipGetLastError());
}

void dflash_swiglu(const hip_bfloat16* gate, const hip_bfloat16* up, std::int32_t rows,
                   std::int32_t cols, hip_bfloat16* out, hipStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid(unsigned(rows), unsigned((cols + 255) / 256));
    swiglu_kernel<<<grid, 256, 0, stream>>>(gate, up, cols, out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_f32_to_bf16(const float* src, hip_bfloat16* dst, std::int32_t count,
                        hipStream_t stream) {
    if (count <= 0) return;
    f32_to_bf16_kernel<<<unsigned(std::min<std::int64_t>((count + 255) / 256, 2048)), 256, 0,
                         stream>>>(src, dst, count);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_f16_to_f32(const void* src, float* dst, std::int32_t count, hipStream_t stream) {
    if (count <= 0) return;
    f16_to_f32_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(src), dst, count);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_pack_qkv(const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v,
                     hip_bfloat16* qkv, std::int32_t T, hipStream_t stream) {
    if (T <= 0) return;
    const int n = T * 9216;
    pack_qkv_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(q, k, v, qkv, T);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_pack_indexer(const hip_bfloat16* q, const hip_bfloat16* k, hip_bfloat16* idx,
                         std::int32_t T, hipStream_t stream) {
    if (T <= 0) return;
    const int n = T * 640;
    pack_indexer_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(q, k, idx, T);
    QWR_HIP_CHECK(hipGetLastError());
}

void dflash_ple_dequant(const std::uint8_t* rows, std::int32_t T, hip_bfloat16* E,
                        hipStream_t stream) {
    if (T <= 0) return;
    ple_dequant_kernel<<<dim3(unsigned(T), 16), 128, 0, stream>>>(rows, E);
    QWR_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------------------------
void dflash_capture_tap(const float* X_streams, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, hip_bfloat16* feat_out, hipStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    capture_tap_kernel<<<unsigned(count), 256, 0, stream>>>(X_streams, row_offset, slot, feat_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_capture_tap_bf16(const hip_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                             std::int32_t slot, hip_bfloat16* feat_out, hipStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0 || mix == nullptr || feat_out == nullptr) return;
    if (slot < 0 || slot >= kDflashNumTaps) return;
    if (kDflashHidden != 2048) return;  // int4-per-thread copy assumes the 2048-wide tap
    capture_tap_bf16_kernel<<<unsigned(count), 256, 0, stream>>>(mix, row_offset, slot, feat_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_rmsnorm_bf16(const hip_bfloat16* x, const hip_bfloat16* w, std::int32_t T, float eps,
                         hip_bfloat16* out, hipStream_t stream) {
    if (T <= 0) return;
    rmsnorm_kernel<<<unsigned(T), 256, 0, stream>>>(x, w, eps, out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_context_kv_write(const hip_bfloat16* kv_raw, const hip_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, hip_bfloat16* k_ring, hip_bfloat16* v_ring,
                             hipStream_t stream) {
    if (T <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) throw std::invalid_argument("ring_cap must be power of 2");
    context_kv_write_kernel<<<dim3(unsigned(T), 2 * kDflashKvHeads), 64, 0, stream>>>(
        kv_raw, k_norm_w, pos0_dev, valid_count_dev, pos0_host, ring_cap - 1, eps, k_ring, v_ring);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_embed_block(const hip_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const hip_bfloat16* ln0_w, std::int32_t B,
                        float eps, hip_bfloat16* x_out, hip_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, hipStream_t stream) {
    embed_block_kernel<<<unsigned(B), 256, 0, stream>>>(embed_table, anchor_dev, mask_token_id,
                                                        ln0_w, eps, x_out, norm0_out, pos0_dev,
                                                        add_count_dev, frontier_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_conv_prepare(const hip_bfloat16* x, const hip_bfloat16* proj_out,
                         const hip_bfloat16* base_kernel, std::int32_t B,
                         hip_bfloat16* y_out, hipStream_t stream) {
    conv_prepare_kernel<<<unsigned(B), 256, 0, stream>>>(x, proj_out, base_kernel, y_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_conv_finish_add_rmsnorm(const hip_bfloat16* sub_out,
                                    const hip_bfloat16* proj_out,
                                    const hip_bfloat16* base_kernel,
                                    hip_bfloat16* residual_inout,
                                    const hip_bfloat16* norm_w, std::int32_t B,
                                    std::int32_t norm_start_row, float eps,
                                    hip_bfloat16* norm_out, hipStream_t stream) {
    conv_finish_kernel<<<unsigned(B), 256, 0, stream>>>(sub_out, proj_out, base_kernel,
                                                        residual_inout, norm_w, norm_start_row, eps,
                                                        norm_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_qk_norm_rope(const hip_bfloat16* q_in, const hip_bfloat16* k_in,
                         const hip_bfloat16* v_in, const hip_bfloat16* q_norm_w,
                         const hip_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, hip_bfloat16* q_out,
                         hip_bfloat16* k_out, hip_bfloat16* v_out, hipStream_t stream) {
    qk_norm_rope_kernel<<<dim3(unsigned(B), kDflashQHeads + 2 * kDflashKvHeads), 64, 0, stream>>>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, frontier_dev, eps, q_out, k_out, v_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_swa_attention(const hip_bfloat16* q, const hip_bfloat16* k_block,
                          const hip_bfloat16* v_block, const hip_bfloat16* k_ring,
                          const hip_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, hip_bfloat16* attn_out, float* split_ws,
                          hipStream_t stream) {
    if ((ring_cap & (ring_cap - 1)) != 0) throw std::invalid_argument("ring_cap must be power of 2");
    // QWR_DF_NONCAUSAL=1 (default 0): A/B the in-block attention mask. The GGUF metadata bit
    // "dflash.attention.causal" decides whether a draft-block row may see the later rows of its own
    // block; a block-diffusion drafter is trained either way and the deeper slots are the ones whose
    // context the mask changes the most (row b sees b-1 earlier mask rows under the causal mask and
    // all B-1 under the bidirectional one, so the flag is the direct test of the deep-slot cliff).
    // Unset/0 keeps the metadata value and every legacy launch bit-identical.
    static const bool kForceBidir = [] {
        const char* e = std::getenv("QWR_DF_NONCAUSAL");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool causal = is_causal && !kForceBidir;
    swa_split_kernel<<<dim3(kDflashAttnSplits, kDflashKvHeads, 4), 256, 0, stream>>>(
        q, k_block, v_block, k_ring, v_ring, frontier_dev, B, sliding_window, ring_cap - 1,
        causal, split_ws, df_citadel_fast());
    QWR_HIP_CHECK(hipGetLastError());
    swa_merge_kernel<<<dim3(kDflashQHeads, unsigned(B)), 32, 0, stream>>>(split_ws, attn_out);
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, hipStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    topk16_stage1_kernel<<<dim3(kDflashTopkTiles, unsigned(rows)), 256, 0, stream>>>(logits, vocab,
                                                                                    tile_ws);
    QWR_HIP_CHECK(hipGetLastError());
    topk16_stage2_kernel<<<unsigned(rows), 256, 0, stream>>>(
        tile_ws, kDflashTopkTiles, id_map, supp_logits, supp_ids, supp_count_dev, out_vals,
        out_ids, df_citadel_fast());
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_topk16_merge(const unsigned long long* tile_ws, std::int32_t rows,
                         std::int32_t num_tiles, float* out_vals, std::int32_t* out_ids,
                         hipStream_t stream) {
    if (rows <= 0 || num_tiles <= 0) return;
    topk16_stage2_kernel<<<unsigned(rows), 256, 0, stream>>>(
        tile_ws, num_tiles, nullptr, nullptr, nullptr, nullptr, out_vals, out_ids,
        df_citadel_fast());
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_topk32_merge(const unsigned long long* tile_ws, std::int32_t rows,
                         std::int32_t num_tiles, float* out_vals, std::int32_t* out_ids,
                         hipStream_t stream) {
    if (rows <= 0 || num_tiles <= 0) return;
    if (num_tiles < 2) throw std::invalid_argument("dflash_topk32_merge: num_tiles must be >= 2");
    topk32_stage2_kernel<<<unsigned(rows), 256, 0, stream>>>(tile_ws, num_tiles, nullptr, out_vals,
                                                             out_ids, df_citadel_fast());
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_topk32(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, std::int32_t support, hipStream_t stream) {
    if (rows <= 0 || vocab <= 0) return;
    if (support != kDflashSelectorTopK && support != kDflashDraftSupportMax) {
        throw std::invalid_argument("dflash_topk32: support must be 16 or 32");
    }
    topk16_stage1_kernel<<<dim3(kDflashTopkTiles, unsigned(rows)), 256, 0, stream>>>(logits, vocab,
                                                                                    tile_ws);
    QWR_HIP_CHECK(hipGetLastError());
    if (support == kDflashDraftSupportMax) {
        topk32_stage2_kernel<<<unsigned(rows), 256, 0, stream>>>(tile_ws, kDflashTopkTiles, id_map,
                                                                 out_vals, out_ids,
                                                                 df_citadel_fast());
    } else {
        topk16_stage2_kernel<<<unsigned(rows), 256, 0, stream>>>(
            tile_ws, kDflashTopkTiles, id_map, nullptr, nullptr, nullptr, out_vals, out_ids,
            df_citadel_fast());
    }
    QWR_HIP_CHECK(hipGetLastError());
}
void dflash_score_supplement(const hip_bfloat16* x, std::int32_t rows, const DFMat& lm_head,
                             const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                             float* supp_logits, hipStream_t stream) {
    if (rows <= 0) return;
    supplement_kernel<<<dim3(kDflashMaxSupplement / 4), 128, 0, stream>>>(
        x, rows, lm_head, supp_ids, supp_count_dev, supp_logits);
    QWR_HIP_CHECK(hipGetLastError());
}
bool dflash_spec_sampled_enabled() {
    const char* env = std::getenv("QWR_SPEC_SAMPLED");
    return env != nullptr && std::atoi(env) != 0;
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const DFMat& pred_cb, const DFMat& succ_cb,
                              const std::int32_t* anchor_dev, const std::int32_t* frontier_dev,
                              const std::uint32_t* seq_dev, const SamplingConfig* config,
                              std::int32_t slots, std::int32_t* drafts_out,
                              DraftDistribution* dists_out, hipStream_t stream) {
    select_candidates_kernel<false><<<1, 256, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, config,
        slots, drafts_out, dists_out, kDflashSelectorTopK, df_citadel_fast(), df_accept_cfg());
    QWR_HIP_CHECK(hipGetLastError());
}

bool dflash_accept_enabled() { return df_accept_cfg().on; }

void dflash_select_candidates_topk(const float* topk_vals, const std::int32_t* topk_ids,
                                   std::int32_t support, const float* g_proj,
                                   const DFMat& pred_cb, const DFMat& succ_cb,
                                   const std::int32_t* anchor_dev,
                                   const std::int32_t* frontier_dev,
                                   const std::uint32_t* seq_dev, const SamplingConfig* config,
                                   std::int32_t slots, std::int32_t* drafts_out,
                                   DraftDistribution* dists_out, hipStream_t stream) {
    if (support != kDflashSelectorTopK && support != kDflashDraftSupportMax) {
        throw std::invalid_argument("dflash_select_candidates_topk: support must be 16 or 32");
    }
    // The caller owns the QWR_SPEC_SAMPLED gate; this entry point always runs the wide walk. The
    // greedy walk is pinned to the native top-16 prefix of the (sorted) candidate list and
    // therefore reproduces dflash_select_candidates() bit-for-bit even with a 32-wide list.
    select_candidates_kernel<true><<<1, 256, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, config,
        slots, drafts_out, dists_out, support, df_citadel_fast(), df_accept_cfg());
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace qwr::kernels
