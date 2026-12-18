// EXL3 dense projections: wave32 GEMV for T = 1..8 and WMMA prefill for T > 8.
//
// Every weight tile is decoded exactly once and dotted against all rotated tokens of the step
// (T = 1..8), which is the whole point of the format at decode: 2.67 bpw means the weights are
// three times smaller than bf16, so the kernel is a pure bandwidth stream and the ALU work
// (multiply + lop3 + two half adds per weight) stays hidden behind it.
//
// Launch order per call:
//   T <= 8   rot_rows (H128(x*suh)) -> gemv (K slices, FP32 partials) -> out_had (sum + H128*svh
//            + epilogue)
//   T > 8    rot_rows -> gemm_prefill (16-token x 128-column tiles, WMMA, in-block output
//            transform, direct epilogue)
//
// The output transform must happen after a whole 128-wide row chunk is known, which is why the GEMV
// writes FP32 partials and a small second kernel finishes the row: H128 is 128 wide and a wave32
// GEMV tile is 16 wide.
#include "kernels/exl3/exl3.h"

#include "core/model_dims.h"
#include "kernels/common/math.cuh"
#include "kernels/common/mma_w32.cuh"
#include "kernels/common/top2.cuh"
#include "kernels/exl3/exl3_hadamard.cuh"
#include "kernels/exl3/exl3_mcg.cuh"
#include "kernels/exl3/exl3_v2_moe.cuh"
#include "kernels/linear/linear_output.cuh"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwr::kernels {

// Test hook for the T=1 pair-decode GEMV (QWR_GEMV_DWORD=1): the selftest flips it to compare the
// new path against the legacy kernel in one process. Production only reads the env flag below.
static bool g_gemv_pair_force = false;
static bool g_gemv_deep_force = false;
// Test hook for the SUP2 dense uint4 staged reader (QWR_SUP2_DENSE_UINT4=1): the selftest flips it to
// compare the new reader against the master path in one process. Production only reads the env flag.
static bool g_sup2_dense_force = false;
static std::uint64_t g_gemv_pair_launches = 0;  // host-side; launches are stream-serialized
static std::uint64_t g_gemv_deep_launches = 0;

namespace {

using exl3::h_bits;
using exl3::kHad128Scale;
using exl3::lane_frags;
using exl3::u32;

constexpr int kGemvWarps        = 4;
constexpr int kGemvColsPerBlock = kGemvWarps * 16;  // 64 output columns per block
constexpr int kPrefillWarps     = 8;                // one 16-column tile each -> 128 columns
constexpr int kPrefillThreads   = kPrefillWarps * 32;

// GEMV geometry. Each CTA owns one 16-column output tile per warp and one k slice, so the two
// independent knobs are the column blocks (n / 64) and the number of k slices.
//
// The slice count has to satisfy three things at once: at least kGemvKneeCtas CTAs (the measured
// DRAM saturation knee: 15 CTAs = 147 GB/s, 32 = 338, 60 = 565, >= 120 = 580), no more than 8 slices
// unless the CTA count needs them, and at least kGemvMinKtPerSlice k tiles per warp. One kt is a
// 16 x 16 tile (256 B at 8 bits); a slice shorter than 16 of them cannot amortise the prologue or the
// fp32 partial plane it writes.
//
// The old rule ("clamp the slice count at 8") satisfied none of the last two for the two GR
// projections: n = 256 / k = 8192 got 32 CTAs at 338 GB/s, and n = 8192 / k = 256 got five slices of
// four 16-k-step quarters - the fifth wrote nothing, so out_had still summed its unwritten partial
// plane.
constexpr int kGemvTargetCtas    = 640;
constexpr int kGemvKneeCtas      = 128;
constexpr int kGemvMinKtPerSlice = 16;
// A5 P1: the depth-4 prefetch is only selected for grids at or below this CTA count. Those are
// grid-limited (1-2 warps/SIMD), so the extra VGPRs cannot cost an occupancy tier; the large
// QKV/O/head grids stay on the 2-deep prefetch and keep 8 waves/SIMD.
constexpr int kGemvDeepMaxCtas = 128;

// ------------------------------------------------------------------------------- epilogue plumbing
__device__ __forceinline__ void epi_store(const LinearEpilogueParams& ep, std::int32_t n,
                                          std::int32_t col, std::int32_t token, float v) {
    switch (ep.kind) {
    case LinearEpilogue::StoreBf16: {
        detail::OutBf16 o{static_cast<hip_bfloat16*>(ep.out), ep.out_ld > 0 ? ep.out_ld : n};
        o.store(col, token, v);
        break;
    }
    case LinearEpilogue::StoreF32: {
        detail::OutF32 o{static_cast<float*>(ep.out), ep.out_ld > 0 ? ep.out_ld : n};
        o.store(col, token, v);
        break;
    }
    case LinearEpilogue::GrWrite: {
        detail::OutGrWrite o{static_cast<float*>(ep.out), ep.inj, n};
        o.store(col, token, v);
        break;
    }
    default: break;
    }
}

// Four consecutive columns of one row, written as one 8-byte (bf16) or 16-byte (f32) store so a
// full wave covers 256/512 contiguous bytes of the output row.
__device__ __forceinline__ void epi_store4(const LinearEpilogueParams& ep, std::int32_t n,
                                           std::int32_t col, std::int32_t token,
                                           const float (&v)[4]) {
    switch (ep.kind) {
    case LinearEpilogue::StoreBf16: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        auto* dst = static_cast<hip_bfloat16*>(ep.out) + std::int64_t(token) * ld + col;
        const uint2 packed = make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]));
        *reinterpret_cast<uint2*>(dst) = packed;
        break;
    }
    case LinearEpilogue::StoreF32: {
        const std::int32_t ld = ep.out_ld > 0 ? ep.out_ld : n;
        float* dst = static_cast<float*>(ep.out) + std::int64_t(token) * ld + col;
        store_vec(dst, make_float4(v[0], v[1], v[2], v[3]));
        break;
    }
    case LinearEpilogue::GrWrite: {
        float* base = static_cast<float*>(ep.out) + std::int64_t(token) * 4 * n + col;
        const float4 inj = load_vec<float4>(ep.inj + std::int64_t(token) * 4);
        const float is[4] = {inj.x, inj.y, inj.z, inj.w};
        for (int s = 0; s < 4; ++s) {
            float* d = base + std::int64_t(s) * n;
            const float4 x = load_vec<float4>(d);
            store_vec(d, make_float4(fmaf(is[s], v[0], x.x), fmaf(is[s], v[1], x.y),
                                     fmaf(is[s], v[2], x.z), fmaf(is[s], v[3], x.w)));
        }
        break;
    }
    default: break;
    }
}

// ------------------------------------------------------------------------- head-only epilogues
// Both head tails consume one (row, 128-column chunk) of transformed output, which a single wave
// holds (4 consecutive columns per lane), and both order candidates with the shared greedy key
// (score descending, lower id wins a tie; see common/top2.cuh). Neither materialises an FP32 row:
//   * head_chunks != nullptr -- top-2 of the chunk, merged by step_greedy_verify_accept_chunks for
//     the target verify/accept tail (max is associative, so the merge is the exact argmax).
//   * ep.kind == TopKTiles   -- the exact sorted top-16 of the chunk, merged by
//     dflash_topk16_merge() for the DFlash draft head.
__device__ __forceinline__ void head_chunk_epilogue(const float (&y)[4], std::int32_t chunk_col,
                                                   std::int32_t row, Exl3HeadChunk* chunks,
                                                   std::int32_t n) {
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    unsigned long long best = 0ull, second = 0ull;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        top2_push(best, second, top2_order_key(y[i], chunk_col + lane * 4 + i));
    }
    top2_wave(best, second);
    if (lane == 0) {
        chunks[static_cast<std::size_t>(row) * static_cast<std::size_t>(n >> 7) +
               static_cast<std::size_t>(chunk_col >> 7)] = {best, second};
    }
}

__device__ __forceinline__ void topk16_store(const LinearEpilogueParams& ep, std::int32_t row,
                                             std::int32_t tile, std::int32_t n_tiles,
                                             std::int32_t chunk_col, const float (&y)[4]) {
    constexpr int kTopK = dims::kDflashSelectorTopK;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t col = chunk_col + lane * 4;
    unsigned long long kk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kk[i] = top2_order_key(y[i], col + i);
    auto* dst = static_cast<unsigned long long*>(ep.out) +
                (static_cast<std::int64_t>(row) * (ep.out_ld > 0 ? ep.out_ld : n_tiles) + tile) *
                    kTopK;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        unsigned long long m = kk[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) m = m > kk[i] ? m : kk[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor(m, off);
            m                          = m > o ? m : o;
        }
        bool hit = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!hit && kk[i] == m) {
                kk[i] = 0ull;
                hit   = true;
            }
        }
        if (lane == 0) dst[r] = m;
    }
}

// One head epilogue dispatch: true when the row was consumed (stored as keys, no dense store).
__device__ __forceinline__ bool head_epilogue(const LinearEpilogueParams& ep,
                                              Exl3HeadChunk* head_chunks, std::int32_t row,
                                              std::int32_t tile, std::int32_t n_tiles,
                                              std::int32_t chunk_col, const float (&y)[4],
                                              std::int32_t n) {
    if (head_chunks != nullptr) {
        head_chunk_epilogue(y, chunk_col, row, head_chunks, n);
        return true;
    }
    if (ep.kind == LinearEpilogue::TopKTiles) {
        topk16_store(ep, row, tile, n_tiles, chunk_col, y);
        return true;
    }
    return false;
}

// ------------------------------------------------------------------------------------ input rotate
// out[t][k] = f16(H128(x[t] * suh)) per 128-wide chunk of k. Rows [rows, rows_pad) are zeroed so
// the prefill gemm can read whole 16-row tiles.
__global__ void __launch_bounds__(32) rot_rows_kernel(const Bf16* __restrict__ x,
                                                      const __half* __restrict__ suh,
                                                      std::uint16_t* __restrict__ out,
                                                      std::int32_t k, std::int32_t rows) {
    const int lane     = static_cast<int>(threadIdx.x);
    const int row      = static_cast<int>(blockIdx.y);
    const int chunk    = static_cast<int>(blockIdx.x) * 128;
    std::uint16_t* dst = out + static_cast<std::size_t>(row) * k + chunk;
    if (row >= rows) {
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = 0;
        return;
    }
    const Bf16* src  = x + static_cast<std::size_t>(row) * k + chunk;
    const __half* su = suh + chunk;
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

// ------------------------------------------------------------------------------------- GEMV (T<=8)
// One wave per 16-column tile; the lane's eight decoded weights cover (k = 2a, 2a+1, 2a+8, 2a+9) x
// (n = g, g + 8), so four lanes (a = 0..3) hold a whole column pair and a two-shuffle xor reduce
// finishes it.
// CB: codebook (1 = mcg default, 2 = mul1 for EXL3 v2 integer-bitrate dense weights). The trellis
// bit layout is identical, only the state->value decode differs (exl3_cb_2 in exl3_mcg.cuh), so
// CB=1 instantiations are instruction-identical to the pre-templating kernels.
template <int bits, int Tokens, bool Prefetch = true, int CB = 1>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t tokens,
    std::int32_t kt_per_slice) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;  // output column inside the tile (and g + 8)
    const int a        = lane & 3;   // reduction quarter
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    auto tile_at = [&](int kt) {
        return tbase + (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
    };

    if constexpr (Prefetch && Tokens == 1) {
        // Single-row decode is latency bound: a k slice is only 8..16 tiles, so the per-tile
        // trellis fetch (~4 words per lane) is the whole critical path. Fetch two tiles' words
        // alternately so one tile's loads are in flight while the previous tile decodes and dots.
        // The accumulation order (kt ascending, four fdot2 per tile) is unchanged, so the result
        // is bit-identical to the straight loop.
        u32 wcur[4], wnext[4];
        auto accum = [&](int kt, const u32 (&w)[4]) {
            __half2 f[4];
            exl3::lane_frags_from_words<bits, CB>(w, lane, f);
            const int kbase = kt * 16 + 2 * a;
            const __half* xrow = reinterpret_cast<const __half*>(xr) + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[0][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0][0], false);
            acc[0][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[0][1], false);
            acc[0][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[0][1], false);
        };
        int kt = kt_begin;
        exl3::lane_words<bits>(tile_at(kt), lane, wcur);
        for (; kt + 1 < kt_end; kt += 2) {
            exl3::lane_words<bits>(tile_at(kt + 1), lane, wnext);
            accum(kt, wcur);
            if (kt + 2 < kt_end) exl3::lane_words<bits>(tile_at(kt + 2), lane, wcur);
            accum(kt + 1, wnext);
        }
        if (kt < kt_end) accum(kt, wcur);
    } else {
        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const u32* tile = tile_at(kt);
            __half2 f[4];
            lane_frags<bits, CB>(tile, lane, f);

            const int kbase = kt * 16 + 2 * a;
            for (int t = 0; t < Tokens; ++t) {
                if (t >= tokens) break;
                const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                     static_cast<std::size_t>(t) * k + kbase;
                const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
                const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
                // f[0], f[1] belong to column g; f[2], f[3] to column g + 8. dot2 is one
                // v_dot2_f32_f16: both f16 products accumulate into FP32 at once.
                acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
            }
        }
    }

    // The four lanes of one column pair own k quarters: fixed-order xor reduce.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += __shfl_xor(acc[t][0], 1);
        acc[t][0] += __shfl_xor(acc[t][0], 2);
        acc[t][1] += __shfl_xor(acc[t][1], 1);
        acc[t][1] += __shfl_xor(acc[t][1], 2);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
    for (int t = 0; t < Tokens; ++t) {
        if (t >= tokens) break;
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ------------------------------------------------------- T=1 pair decode (QWR_GEMV_DWORD=1)
// Layout-preserving rewrite of the T=1 trellis fetch/decode. The weight bytes are untouched; only
// how one lane turns its four cyclic tile words into the eight 16-bit states changes:
//
//   bits 1..4: the lane field is 7*bits+16 <= 44 bits and lives in two consecutive (wrapped) words.
//              lane_field_geom hoists i0/i1/sh once; lane_frags_pair then extracts the eight states
//              with 32-bit v_bfe/v_alignbit instead of 64-bit shifts. Two scalar loads instead of
//              four, and ~18 fewer VALU per tile (the shape of the shipped MoE strip reader).
//   bits 5..8: the field spans three words, but i0..i0+2 always sit inside the four words that
//              start at the even index p = i0 & ~1. Two aligned dwordx2 loads cover p..p+3, three
//              selects recover w0..w2, and the right-aligned field F = (w0:w1:w2) >> sh is built
//              with two 32-bit funnels. The eight states are constant extracts of F, i.e. eight
//              v_bfe/v_alignbit instead of the ten v_cndmask + eight 64-bit shifts of lane_states.
//
// Both forms yield the same eight states, the same mcg half2 fragments and the same four fdot2 per
// tile in the same order as gemv_kernel<..., 1>, so `part` is bit-identical (the device selftest
// below memcmps the full exl3_linear output against the legacy kernel).
bool pair_decode_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_EXL3_GEMV_PAIR");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) != 0) return true;
        v = std::getenv("QWR_GEMV_DWORD");  // task flag / accepted alias
        if (v != nullptr && v[0] != '\0' && std::atoi(v) != 0) return true;
        v = std::getenv("QWR_GEMV_PAIRDEC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env || g_gemv_pair_force;
}

// A5 P1: depth-4 trellis prefetch only for the grid-limited shapes (<= 128 CTAs: shared expert,
// QSA k/v, indexer, GR). Those grids run 1-2 warps/SIMD, so the extra ~16 VGPR of four tiles in
// flight costs no occupancy, and four tiles in flight attack the 65-116 GB/s latency chains.
// Larger grids (QKV/O/head) keep the 2-deep prefetch and the 8-wave tier.
// QWR_W12_RAIL_MIXBASE=1 (default OFF): master opt-in for the w12/mix GR stream split and the
// deep-GEMV refill advance. Unset or 0 leaves every master launch untouched.
bool rail_mixbase_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_W12_RAIL_MIXBASE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

bool deep_prefetch_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_EXL3_T1_DEEP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env || g_gemv_deep_force;
}

// W12 MTP batched verify: T = 2..4 rows share one trellis fetch/decode (and one weight stream)
// per k tile. Default OFF, so the master GEMV dispatch is byte-for-byte unchanged unless this
// reads 1. See gemv_rows_kernel below.
bool verify_t4_enabled() {
    static const bool env = [] {
        // QWR_W12_MEGAMTP is the master opt-in for wide sampled MTP verify in serve: it implies the
        // T = 2..4 batched weight-streaming verify because that kernel is the only shape fast enough
        // to make K >= 2 pay for its read. Both are default OFF.
        const char* m = std::getenv("QWR_W12_MEGAMTP");
        if (m != nullptr && m[0] != '\0' && std::atoi(m) != 0) return true;
        const char* v = std::getenv("QWR_W12_VERIFYT4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env;
}

// W12 OV2 dense (QWR_W12_OV2_DENSE=1, default OFF): T = 2..4 dense GEMV with activation-load
// staging plus the pair decode, at the D = 2 prefetch depth that does not spill. Unset or 0 leaves
// every master launch (and the QWR_W12_VERIFYT4 / QWR_GEMV_DWORD paths) byte-for-byte untouched.
bool ov2_dense_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_W12_OV2_DENSE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

// Dense CB2 fast reader (default ON; QWR_EXL3_DENSE_FAST=0 restores the legacy dense kernels).
// The 5-bit mul1 kernels decode the two overlapping 32-bit field windows directly (field_frags_
// 5_cb2), use an unclamped steady-state prefetch loop that consumes its prefetched tiles without
// the legacy end-of-slice duplicate loads, and load the shared-expert direct readers with one
// aligned uint2 payload plus the single remaining word instead of two overlapping uint2 pairs.
// Every path preserves the exact dword_field input words, mul1_2 pair order, kt order and fdot2
// order, so all partials stay bit-identical.
bool dense_fast_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_EXL3_DENSE_FAST");
        if (v == nullptr || v[0] == '\0') return true;
        return std::atoi(v) != 0;
    }();
    return env;
}

// xor 1 then xor 2 over the quad, without the ds_bpermute round trip of __shfl_xor. The add tree is
// identical (s[a] = acc[a] + acc[a^1], then t[a] = s[a] + s[a^2]), so the output is byte-identical.
__device__ __forceinline__ float dpp_xor1(float v) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
    return __builtin_amdgcn_mov_dpp(v, 0xB1u, 0xFu, 0xFu, false);
#else
    return __shfl_xor(v, 1);
#endif
}

__device__ __forceinline__ float dpp_xor2(float v) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
    return __builtin_amdgcn_mov_dpp(v, 0x4Eu, 0xFu, 0xFu, false);
#else
    return __shfl_xor(v, 2);
#endif
}

// Right-aligned field words of one lane from its three state-carrying tile words:
//   F = (w0:w1:w2) >> (sh), sh = 32 + qsh, qsh in [0, 40] for bits 5..8.
// f[0..2] are F bits 0..95; the extraction below is exactly exl3_mcg's strip_states form.
// qsh is not lane-uniform (b6: 16 or 32; b7: 0..24; b8: 0), so the two halves are selected
// branchlessly: a divergent if here splits the wave and costs more than the three v_cndmask.
__device__ __forceinline__ void dword_field_words(u32 w0, u32 w1, u32 w2, int qsh, u32 (&f)[3]) {
    const bool hi  = qsh >= 32;
    const int sh   = qsh & 31;
    const u32 h0   = hi ? w0 : w1;
    const u32 l0   = hi ? w1 : w2;
    const u32 h1   = hi ? 0u : w0;
    const u32 l1   = hi ? w0 : w1;
    f[0] = __builtin_amdgcn_alignbit(h0, l0, sh);
    f[1] = __builtin_amdgcn_alignbit(h1, l1, sh);
    f[2] = hi ? 0u : (w0 >> sh);
}

// The eight states of one lane from the right-aligned field (state[7-j] = F >> (j*bits)).
template <int bits>
__device__ __forceinline__ void dword_field_states(const u32 (&f)[3], u32 (&s)[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int off = j * bits;
        u32 v;
        if (off + 16 <= 32) {
            v = (f[0] >> off) & 0xffffu;
        } else if (off < 32) {
            v = __builtin_amdgcn_alignbit(f[1], f[0], off) & 0xffffu;
        } else if (off + 16 <= 64) {
            v = (f[1] >> (off - 32)) & 0xffffu;
        } else if (off < 64) {
            v = __builtin_amdgcn_alignbit(f[2], f[1], off - 32) & 0xffffu;
        } else {
            v = (f[2] >> (off - 64)) & 0xffffu;
        }
        s[7 - j] = v;
    }
}

template <int bits, int CB = 1>
__device__ __forceinline__ void dword_field_frags(const u32 (&f)[3], __half2 (&h)[4]) {
    u32 s[8];
    dword_field_states<bits>(f, s);
    if constexpr (CB == 2) {
        h[0] = exl3::mul1_2(s[0], s[1]);
        h[1] = exl3::mul1_2(s[2], s[3]);
        h[2] = exl3::mul1_2(s[4], s[5]);
        h[3] = exl3::mul1_2(s[6], s[7]);
    } else {
        h[0] = exl3::mcg_2_perm(s[0], s[1]);
        h[1] = exl3::mcg_2_perm(s[2], s[3]);
        h[2] = exl3::mcg_2_perm(s[4], s[5]);
        h[3] = exl3::mcg_2_perm(s[6], s[7]);
    }
}

// Specialized 5-bit CB=2 field decode: the lane's 8 states are the 16-bit windows at 5-bit
// offsets 0,5,...,35 of the right-aligned 51-bit field F=(w0:w1:w2)>>qsh. Its upper half
// (states 0..3, F bits 20..51) is F>>20, and for every 5-bit lane qsh+20 lies in [36,60], so it is
// one funnel alignbit(w0,w1,(qsh+20)&31). The lower half is F&0xffffffff, one more funnel.
// Eight constant 16-bit extracts feed the same mul1_2 pairs in the same order as
// dword_field_frags<5,2>, so the fragments are bit-identical.
__device__ __forceinline__ void field_frags_5_cb2(u32 w0, u32 w1, u32 w2, int qsh,
                                                  __half2 (&f)[4]) {
    const bool hi  = qsh >= 32;
    const int sh   = qsh & 31;
    const int sh2  = (qsh + 20) & 31;
    const u32 a    = hi ? w0 : w1;
    const u32 b    = hi ? w1 : w2;
    const u32 g0   = __builtin_amdgcn_alignbit(a, b, sh);
    const u32 g1   = __builtin_amdgcn_alignbit(w0, w1, sh2);
    const u32 u0   = g0 & 0xffffu;
    const u32 u1   = (g0 >> 5) & 0xffffu;
    const u32 u2   = (g0 >> 10) & 0xffffu;
    const u32 u3   = (g0 >> 15) & 0xffffu;
    const u32 v0   = g1 & 0xffffu;
    const u32 v1   = (g1 >> 5) & 0xffffu;
    const u32 v2   = (g1 >> 10) & 0xffffu;
    const u32 v3   = (g1 >> 15) & 0xffffu;
    f[0]           = exl3::mul1_2(v3, v2);
    f[1]           = exl3::mul1_2(v1, v0);
    f[2]           = exl3::mul1_2(u3, u2);
    f[3]           = exl3::mul1_2(u1, u0);
}

// Two-word field decode with explicit codebook selector.
template <int bits, int CB>
__device__ __forceinline__ void pair_field_frags(u32 w0, u32 w1, std::int32_t sh,
                                                 __half2 (&f)[4]) {
    if constexpr (CB == 2) {
        exl3::lane_frags_pair_mul1<bits>(w0, w1, sh, f);
    } else {
        exl3::lane_frags_pair<bits>(w0, w1, sh, f);
    }
}

// Coalesced per-tile load for bits >= 5: lanes 0..kPairs-1 load the unique 8*bits words of a
// 16x16 trellis tile as adjacent uint2 pairs (160/192/256 B contiguous instead of 32 lanes each
// loading two overlapping uint2 windows). `shfl_tile_window` reconstructs each lane's two aligned
// dwordx2 windows with four lane shuffles, cutting L1/L2 load amplification while keeping the
// exact same dword_field_words decode inputs.
__device__ __forceinline__ uint2 tile_pair_load(const std::uint32_t* tile, int lane, int pairs) {
    uint2 v = make_uint2(0u, 0u);
    if (lane < pairs) v = *reinterpret_cast<const uint2*>(tile + 2 * lane);
    return v;
}
__device__ __forceinline__ void shfl_tile_window(uint2 v, int kp, int kq, uint2& av, uint2& bv) {
    av.x = __shfl(v.x, kp);
    av.y = __shfl(v.y, kp);
    bv.x = __shfl(v.x, kq);
    bv.y = __shfl(v.y, kq);
}

// Per-lane geometry for the aligned 3-word payload load used by the shared-expert direct readers
// (bits >= 5; all callers are 5/6-bit CB=2). `own_off` is an even word index, `extra_off` one
// wrapped word index. Coalesced dense kernels use the two-window 5-bit decode instead.
template <int bits>
__device__ __forceinline__ void tri_word_geom(std::int32_t lane, std::int32_t& own_off,
                                              std::int32_t& extra_off, bool& odd,
                                              std::int32_t& qsh) {
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t at = lane * 8 * bits + bits - 16;
    const std::int32_t r0 = at >> 5;
    const std::int32_t o0 = at & 31;
    std::int32_t p = r0 & ~1;
    if (p < 0) p += kWords;
    std::int32_t q = p + 2;
    if (q >= kWords) q -= kWords;
    odd       = (r0 & 1) != 0;
    own_off   = odd ? q : p;
    extra_off = odd ? (p + 1) : q;
    qsh       = 80 - o0 - 7 * bits;
}

// Load the lane's three state words from one aligned dwordx2 payload plus one scalar word.
// Same word selection as the p/q pair window: even -> (own.x, own.y, extra),
// odd -> (extra, own.x, own.y).
__device__ __forceinline__ void tri_word_load(const u32* __restrict__ tile, int own_off,
                                              int extra_off, bool odd, u32& w0, u32& w1,
                                              u32& w2) {
    const uint2 own = *reinterpret_cast<const uint2*>(tile + own_off);
    const u32 ex    = tile[extra_off];
    w0              = odd ? ex : own.x;
    w1              = odd ? own.x : own.y;
    w2              = odd ? own.y : ex;
}

// QWR_C14_DENSE_SHFL=1 (default OFF): single-load coalesced warp-shuffle trellis reader for
// bits == 6 (24 lanes x 8 B = 192 B exact) and bits == 8 (32 lanes x 8 B = 256 B exact).
// Cuts global load instructions in half (1x uint2 vs 2x uint2), eliminates redundant tile bytes
// across lanes, and halves prefetch VGPRs (allowing D=4 prefetch in 8 VGPRs). 100% bit-identical.
bool c14_dense_shfl_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_C14_DENSE_SHFL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

// QWR_W18_HEAD (default OFF / 0), distinct opt-in modes:
//   1 = previous bundle (LDS head + dense shuffle + shortlist shuffle)
//   2 = full verify head only (previous LDS head)
//   3 = shortlist only
//   4 = direct-register WMMA-fragment verify head (new, no weight LDS staging)
int w18_head_mode() {
    static const int mode = [] {
        const char* v = std::getenv("QWR_W18_HEAD");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    return mode;
}

template <int bits>
__device__ __forceinline__ uint2 shfl_load_68(const u32* __restrict__ t, int lane) {
    if constexpr (bits == 8) {
        return *reinterpret_cast<const uint2*>(t + 2 * lane);
    } else {
        return (lane < 24) ? *reinterpret_cast<const uint2*>(t + 2 * lane) : make_uint2(0u, 0u);
    }
}

template <int bits>
__device__ __forceinline__ void shfl_frags_68(uint2 v, int lane, int lp, int lq, bool odd, int qsh,
                                              __half2 (&f)[4]) {
    if constexpr (bits == 8) {
        const u32 w0 = __shfl(v.y, (lane - 1) & 31);
        u32 fw[3]    = {v.y, v.x, w0};
        dword_field_frags<8>(fw, f);
    } else {
        const u32 ax = __shfl(v.x, lp), ay = __shfl(v.y, lp);
        const u32 bx = __shfl(v.x, lq), by = __shfl(v.y, lq);
        const u32 w0 = odd ? ay : ax;
        const u32 w1 = odd ? bx : ay;
        const u32 w2 = odd ? by : bx;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<6>(fw, f);
    }
}

// T = 1 only: same grid, slice geometry, kt order, fdot2 order and partial plane as
// gemv_kernel<bits, 1, true>. Depth is the trellis prefetch distance: 3 for the large grids
// (QKV/O/head; 55 VGPR at b6, still the 8-wave tier) and 4 for the grid-limited shapes (A5 P1).
template <int bits, int Depth, int CB = 1>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_pair_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t kt_per_slice,
    bool tri = false) {
    constexpr int kWords = 8 * bits;
    constexpr int D      = Depth;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;  // output column inside the tile (and g + 8)
    const int a        = lane & 3;   // reduction quarter
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const __half* xrow = reinterpret_cast<const __half*>(xr) + kt * 16 + 2 * a;
        const __half2 xa   = *reinterpret_cast<const __half2*>(xrow);
        const __half2 xb   = *reinterpret_cast<const __half2*>(xrow + 8);
        acc0 = __builtin_amdgcn_fdot2(f[0], xa, acc0, false);
        acc0 = __builtin_amdgcn_fdot2(f[1], xb, acc0, false);
        acc1 = __builtin_amdgcn_fdot2(f[2], xa, acc1, false);
        acc1 = __builtin_amdgcn_fdot2(f[3], xb, acc1, false);
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 =
        tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail = kt_end - kt_begin;
    const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;
    // Prefetch offsets (D+d) tiles ahead, hoisted: the steady loop is a fixed-offset pointer
    // clamp instead of a 64-bit kd*stride multiply per tile.
    std::size_t pre[D];
#pragma unroll
    for (int d = 0; d < D; ++d) pre[d] = static_cast<std::size_t>(D + d) * tile_stride;

    if constexpr (bits <= 4) {
        int i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const u32* tp = tile0;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            c0[d] = src[i0];
            c1[d] = src[i1];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + pre[d];
                if (src > last) src = last;
                const u32 n0 = src[i0];
                const u32 n1 = src[i1];
                __half2 f[4];
                pair_field_frags<bits, CB>(c0[d], c1[d], sh, f);
                dot(kt + d, f);
                c0[d] = n0;
                c1[d] = n1;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            pair_field_frags<bits, CB>(tp[i0], tp[i1], sh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else if (tri) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        const int load_lane = lane < pairs ? lane : 0;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            if constexpr (bits == 5 && CB == 2) {
                field_frags_5_cb2(w0, w1, w2, qsh, f);
            } else {
                u32 fw[3];
                dword_field_words(w0, w1, w2, qsh, fw);
                dword_field_frags<bits, CB>(fw, f);
            }
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int kt = kt_begin;
        for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (kt < kt_end) {
                __half2 f[4];
                frags(V[d], f);
                dot(kt, f);
                ++kt;
            }
        }
        if (kt < kt_end) {
            tp += tri_strideD;
            for (; kt < kt_end; ++kt) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + 2 * load_lane);
                __half2 f[4];
                frags(Vv, f);
                dot(kt, f);
                tp += tile_stride;
            }
        }
    } else {
        // p = first word of the even-aligned four-word window that contains i0..i0+2.
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;   // may be -1: the window wraps to the last word
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;  // >= 0 for bits >= 5
        const int kp = p >> 1;
        const int kq = q >> 1;
        const int pairs = kWords >> 1;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, CB>(fw, f);
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = tile_pair_load(src, lane, pairs);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + pre[d];
                if (src > last) src = last;
                const uint2 Vn = tile_pair_load(src, lane, pairs);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = tile_pair_load(tp, lane, pairs);
            __half2 f[4];
            frags(Vv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }

    // Quad xor 1 then 2 (the same tree the two __shfl_xor adds produce).
    acc0 += dpp_xor1(acc0);
    acc0 += dpp_xor2(acc0);
    acc1 += dpp_xor1(acc1);
    acc1 += dpp_xor2(acc1);
    if (a != 0) return;

    const int col = ntile * 16 + g;
    part_slice[col]     = acc0;
    part_slice[col + 8] = acc1;
}

// --------------------------------------------- MTP batched verify (QWR_W12_VERIFYT4, T = 2..4)
// The T-row verify of the MTP chain re-reads each dense weight tile once per row on the master
// path only in the sense that the kernel geometry never widens: the same tile is decoded, then
// dotted against Tokens rotated rows. This kernel keeps the tile in registers and applies it to
// every row before advancing, and it replaces the generic lane_frags unpack with the two-word /
// aligned-dword pair forms from gemv_pair_kernel. kt order, the f[0..3] fdot2 order and the
// xor1/xor2 quad reduce tree are unchanged, so `part` is bit-identical to gemv_kernel<Tokens>.
template <int bits, int Tokens, bool Shfl = false, int CB = 1>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_rows_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t kt_per_slice,
    bool tri = false) {
    static_assert(Tokens >= 2 && Tokens <= 6, "verify T6: rows 2..6");
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;  // two tiles in flight, as in the MoE verify strip loop
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    // One decoded tile feeds every row. The per-row kt order and fdot2 order match gemv_kernel.
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 =
        tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail = kt_end - kt_begin;
    const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    if constexpr (bits <= 4) {
        int i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const u32* tp = tile0;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            c0[d] = src[i0];
            c1[d] = src[i1];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;  // >= D - 1 inside the main loop
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd        = (D + d) <= lim ? (D + d) : lim;
                const u32* src      = tp + static_cast<std::size_t>(pd) * tile_stride;
                const u32 n0        = src[i0];
                const u32 n1        = src[i1];
                __half2 f[4];
                pair_field_frags<bits, CB>(c0[d], c1[d], sh, f);
                dot(kt + d, f);
                c0[d] = n0;
                c1[d] = n1;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            pair_field_frags<bits, CB>(tp[i0], tp[i1], sh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else if constexpr (CB == 1 && Shfl && (bits == 6 || bits == 8)) {
        constexpr int DS = 4;
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const int lp   = p >> 1;
        const int lq   = q >> 1;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const u32* tp  = tile0;
        uint2 V[DS];
#pragma unroll
        for (int d = 0; d < DS; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = shfl_load_68<bits>(src, lane);
        }
        int kt = kt_begin;
        for (; kt + DS <= kt_end; kt += DS) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < DS; ++d) {
                const int pd   = (DS + d) <= lim ? (DS + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = shfl_load_68<bits>(src, lane);
                __half2 f[4];
                shfl_frags_68<bits>(V[d], lane, lp, lq, odd, qsh, f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(DS) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = shfl_load_68<bits>(tp, lane);
            __half2 f[4];
            shfl_frags_68<bits>(Vv, lane, lp, lq, odd, qsh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else if (tri) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        const int load_lane = lane < pairs ? lane : 0;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            if constexpr (bits == 5 && CB == 2) {
                field_frags_5_cb2(w0, w1, w2, qsh, f);
            } else {
                u32 fw[3];
                dword_field_words(w0, w1, w2, qsh, fw);
                dword_field_frags<bits, CB>(fw, f);
            }
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int kt = kt_begin;
        for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (kt < kt_end) {
                __half2 f[4];
                frags(V[d], f);
                dot(kt, f);
                ++kt;
            }
        }
        if (kt < kt_end) {
            tp += tri_strideD;
            for (; kt < kt_end; ++kt) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + 2 * load_lane);
                __half2 f[4];
                frags(Vv, f);
                dot(kt, f);
                tp += tile_stride;
            }
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp = p >> 1;
        const int kq = q >> 1;
        const int pairs = kWords >> 1;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, CB>(fw, f);
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = tile_pair_load(src, lane, pairs);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd        = (D + d) <= lim ? (D + d) : lim;
                const u32* src      = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn      = tile_pair_load(src, lane, pairs);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = tile_pair_load(tp, lane, pairs);
            __half2 f[4];
            frags(Vv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }

    // Same xor 1 then xor 2 quad tree as the master path, for every row.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ------------------------------------------- W12 OV2 dense GEMV (QWR_W12_OV2_DENSE=1, T = 2..4)
// The T = 2..4 dense decode (q/k/v/o, GDN in/out, draft head) spends most of a tile on the trellis
// decode plus 2*Tokens dependent activation loads that the master loop issues one row at a time,
// each pair serialized against its own fdot2 chain. This kernel keeps the master kt order, the
// D = 2 prefetch depth (the tier that does not cost an occupancy wave) and the two-word /
// aligned-dword pair decode of gemv_pair_kernel, and stages the 2*Tokens row fragments of a tile
// as one load batch before the first fdot2 issues, so the row loads overlap each other and the
// accumulate chain stops waiting on them. The per-row fdot2 order, the kt order and the xor1/xor2
// quad tree are unchanged, so `part` is bit-identical to gemv_kernel<bits, Tokens>.
template <int bits, int Tokens>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_ov2_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t kt_per_slice) {
    static_assert(Tokens >= 2 && Tokens <= 4, "OV2 dense: rows 2..4");
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;  // two tiles in flight: the no-spill tier
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g       = lane >> 2;
    const int a       = lane & 3;
    const int ntiles  = n >> 4;
    const int slice   = static_cast<int>(blockIdx.y);
    float* part_slice = part + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const __half* xbase = reinterpret_cast<const __half*>(xr);

    // Activation staging: all 2*Tokens fragments of one k tile are loaded first (independent LDGs,
    // one batch), then the fdot2 chain runs. Same per-row fdot2 order as gemv_kernel.
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const __half* xrow0 = xbase + kt * 16 + 2 * a;
        __half2 xa[Tokens], xb[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = xrow0 + static_cast<std::size_t>(t) * k;
            xa[t]              = *reinterpret_cast<const __half2*>(xrow);
            xb[t]              = *reinterpret_cast<const __half2*>(xrow + 8);
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa[t], acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb[t], acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa[t], acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb[t], acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 =
        tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail = kt_end - kt_begin;
    const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    if constexpr (bits <= 4) {
        int i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const u32* tp = tile0;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            c0[d] = src[i0];
            c1[d] = src[i1];
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;  // >= D - 1 inside the main loop
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const u32 n0   = src[i0];
                const u32 n1   = src[i1];
                __half2 f[4];
                exl3::lane_frags_pair<bits>(c0[d], c1[d], sh, f);
                dot(kt + d, f);
                c0[d] = n0;
                c1[d] = n1;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            __half2 f[4];
            exl3::lane_frags_pair<bits>(tp[i0], tp[i1], sh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        auto load = [&](const u32* t, uint2& av, uint2& bv) {
            av = *reinterpret_cast<const uint2*>(t + p);
            bv = *reinterpret_cast<const uint2*>(t + q);
        };
        auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits>(fw, f);
        };
        const u32* tp = tile0;
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                dot(kt + d, f);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            uint2 Av, Bv;
            load(tp, Av, Bv);
            __half2 f[4];
            frags(Av, Bv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }

    // Same xor 1 then xor 2 quad tree as the master path, for every row.
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ------------------------------------------------------ QWR_SUP_DENSE=1 (T = 2..4 dense GEMV)
// Architectural fill of the dense EXL3 projections at verify width. The master path spends three
// launches per projection (rot_rows -> gemv -> out_had) and the first of them is a 1-warp-per-128k
// grid of `k/128 * tokens` CTAs that only writes the rotated activation plane the GEMV then reads
// back. This kernel folds that rotate in: a workgroup owns a 32-column tile pair and its whole k
// slice, rotates the slice's 128-wide chunks into 2 KiB of LDS with the *identical*
// bf16*suh -> H128 -> f16-round expression of rot_rows_kernel, and dots them. One launch less per
// projection, no 16..32 KiB xr round trip, and 32-column workgroups double the CTA count at small n
// (n = 2048 -> 64 column blocks x slices instead of 32), which is what keeps 60 CUs fed when the
// projection is only 2 MiB of trellis.
//
// Arithmetic is untouched: the pair decode (two aligned dwordx2 loads, v_bfe field extracts), the
// fdot2 order (kt ascending, four dot2 per tile per row), the xor 1 / xor 2 quad tree and the
// [slice][token][n] partial plane are exactly gemv_kernel's, so `part` stays bit-identical and
// out_had is unchanged. D = 2 (the no-spill tier); the gate keeps a slice at 256 k values so LDS
// stays at Tokens x 512 B and VGPR well under 96.
constexpr int kSupWarps        = 2;
constexpr int kSupThreads      = kSupWarps * 32;
constexpr int kSupChunkHalves  = 128;
constexpr int kSupSliceKt      = 16;   // a slice is two 128-wide chunks
constexpr int kSupWideSliceKt  = 32;   // SUP4_DENSE_ALL: four 128-wide chunks (qkv, q, out, o)
constexpr int kSupSliceHalves  = kSupSliceKt * 16;
constexpr int kSupSliceU32     = kSupSliceHalves / 2;
constexpr int kSupWideSliceU32 = (kSupWideSliceKt * 16) / 2;

bool sup_dense_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_SUP_DENSE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

bool sup4_dense_all_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("QWR_SUP4_DENSE_ALL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

__device__ __forceinline__ std::uint32_t sup_pack2(std::uint16_t lo, std::uint16_t hi) {
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

template <int bits, int Tokens, int MaxChunks = 2, bool Shfl = false, int CB = 1>
__global__ __launch_bounds__(kSupThreads) void gemv_sup_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ suh,
    const std::uint16_t* __restrict__ trellis, float* __restrict__ part, std::int32_t k,
    std::int32_t n, std::int32_t kt_per_slice, bool tri = false) {
    static_assert(Tokens >= 2 && Tokens <= 8, "SUP dense: rows 2..8");
    static_assert(MaxChunks == 2 || MaxChunks == 4, "SUP dense: 2 or 4 128-wide chunks");
    constexpr int kWords    = 8 * bits;
    constexpr int D         = 2;
    constexpr int kSliceU32 = MaxChunks * (kSupChunkHalves / 2);
    __shared__ std::uint32_t s_xu[Tokens][kSliceU32];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kSupWarps + warp;
    const int g     = lane >> 2;
    const int a     = lane & 3;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    const int avail    = kt_end - kt_begin;
    if (avail <= 0) return;
    const int nchunk = (avail * 16 + kSupChunkHalves - 1) / kSupChunkHalves;
    if (nchunk > MaxChunks) return;

    // rot_rows, folded: warp w rotates chunk w of the slice for every row. Same per-value
    // expression, same H128 and the same f16 rounding, so these are exactly the halves that
    // rot_rows_kernel would have written to xr.
    for (int c = warp; c < nchunk; c += kSupWarps) {
        const int kbase = kt_begin * 16 + c * kSupChunkHalves;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* src  = x + static_cast<std::size_t>(t) * k + kbase;
            const __half* su = suh + kbase;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
            }
            exl3::had128_wave_scaled(v, lane);
            auto* p = reinterpret_cast<std::uint32_t*>(&s_xu[t][c * (kSupChunkHalves / 2)]) + lane * 2;
            p[0] = sup_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
            p[1] = sup_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
        }
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    // Same fdot2 order as gemv_kernel / gemv_ov2_kernel; the activation pair now comes from LDS
    // (one 4 B read for the low half of the tile, one for the +8 half) instead of global xr.
    auto dot = [&](int ktl, const __half2 (&f)[4]) {
        const int off = ktl * 8 + a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::uint32_t* xp = &s_xu[t][off];
            const __half2 xa = *reinterpret_cast<const __half2*>(xp);
            const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0  = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const u32* last   = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    if constexpr (bits <= 4) {
        int i0, i1, sh;
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
        const u32* tp = tile0;
        u32 c0[D], c1[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            c0[d] = src[i0];
            c1[d] = src[i1];
        }
        int ktl = 0;
        for (; ktl + D <= avail; ktl += D) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const u32 n0   = src[i0];
                const u32 n1   = src[i1];
                __half2 f[4];
                pair_field_frags<bits, CB>(c0[d], c1[d], sh, f);
                dot(ktl + d, f);
                c0[d] = n0;
                c1[d] = n1;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            __half2 f[4];
            pair_field_frags<bits, CB>(tp[i0], tp[i1], sh, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    } else if constexpr (Shfl && (bits == 6 || bits == 8)) {
        constexpr int DS = 4;
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const int lp   = p >> 1;
        const int lq   = q >> 1;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const u32* tp  = tile0;
        uint2 V[DS];
#pragma unroll
        for (int d = 0; d < DS; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = shfl_load_68<bits>(src, lane);
        }
        int ktl = 0;
        for (; ktl + DS <= avail; ktl += DS) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < DS; ++d) {
                const int pd   = (DS + d) <= lim ? (DS + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = shfl_load_68<bits>(src, lane);
                __half2 f[4];
                shfl_frags_68<bits>(V[d], lane, lp, lq, odd, qsh, f);
                dot(ktl + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(DS) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            const uint2 Vv = shfl_load_68<bits>(tp, lane);
            __half2 f[4];
            shfl_frags_68<bits>(Vv, lane, lp, lq, odd, qsh, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    } else if (tri && CB == 2) {
        int own_off, extra_off, qsh;
        bool odd;
        tri_word_geom<bits>(lane, own_off, extra_off, odd, qsh);
        auto frags = [&](const uint2& own, u32 ex, __half2 (&f)[4]) {
            const u32 w0 = odd ? ex : own.x;
            const u32 w1 = odd ? own.x : own.y;
            const u32 w2 = odd ? own.y : ex;
            if constexpr (bits == 5 && CB == 2) {
                field_frags_5_cb2(w0, w1, w2, qsh, f);
            } else {
                u32 fw[3];
                dword_field_words(w0, w1, w2, qsh, fw);
                dword_field_frags<bits, CB>(fw, f);
            }
        };
        const u32* tp = tile0;
        uint2 V[D];
        u32 E[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + own_off);
            E[d] = src[extra_off];
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int ktl = 0;
        for (; ktl + 2 * D <= avail; ktl += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + own_off);
                const u32 En   = src[extra_off];
                __half2 f[4];
                frags(V[d], E[d], f);
                dot(ktl + d, f);
                V[d] = Vn;
                E[d] = En;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (ktl < avail) {
                __half2 f[4];
                frags(V[d], E[d], f);
                dot(ktl, f);
                ++ktl;
            }
        }
        if (ktl < avail) {
            tp += tri_strideD;
            for (; ktl < avail; ++ktl) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + own_off);
                const u32 Ev   = tp[extra_off];
                __half2 f[4];
                frags(Vv, Ev, f);
                dot(ktl, f);
                tp += tile_stride;
            }
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        auto load = [&](const u32* t, uint2& av, uint2& bv) {
            av = *reinterpret_cast<const uint2*>(t + p);
            bv = *reinterpret_cast<const uint2*>(t + q);
        };
        auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, CB>(fw, f);
        };
        const u32* tp = tile0;
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        int ktl = 0;
        for (; ktl + D <= avail; ktl += D) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                dot(ktl + d, f);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            uint2 Av, Bv;
            load(tp, Av, Bv);
            __half2 f[4];
            frags(Av, Bv, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ------------------------------------------------ SUP6: fused shared gate||up + out_had_swiglu
// Zero-fence, zero-spill 3-launch shared expert for T = 2..6 (QWR_SUP6_SHARED_FUSE=1).
// Runs gate (blockIdx.z == 0) and up (blockIdx.z == 1) in ONE 256-CTA launch using gemv_sup_kernel's
// exact folded rotate + aligned uint2 D=2 decode, then fuses out_had(gate)+out_had(up)+SwiGLU.
template <int bits, int Tokens, bool Shfl = false, int CB = 1>
__global__ __launch_bounds__(kSupThreads) void gemv_sup_pair_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ gate_suh,
    const __half* __restrict__ up_suh, const std::uint16_t* __restrict__ gate_trellis,
    const std::uint16_t* __restrict__ up_trellis, float* __restrict__ part_gu, std::int32_t k,
    std::int32_t n, std::int32_t kt_per_slice, std::int32_t slices, bool tri = false) {
    static_assert(bits >= 5, "SUP6 pair: bits >= 5");
    static_assert(Tokens >= 2 && Tokens <= 8, "SUP6 pair: rows 2..8");
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    __shared__ std::uint32_t s_xu[Tokens][kSupSliceU32];

    const bool is_up            = blockIdx.z != 0;
    const __half* suh           = is_up ? up_suh : gate_suh;
    const std::uint16_t* trellis = is_up ? up_trellis : gate_trellis;
    const std::size_t plane     = static_cast<std::size_t>(slices) * Tokens * n;
    float* part_base            = is_up ? (part_gu + plane) : part_gu;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int ntile  = static_cast<int>(blockIdx.x) * kSupWarps + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ntiles = n >> 4;
    const int slice  = static_cast<int>(blockIdx.y);
    float* part_slice = part_base + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    const int avail    = kt_end - kt_begin;
    if (avail <= 0) return;
    const int nchunk = (avail * 16 + kSupChunkHalves - 1) / kSupChunkHalves;
    if (nchunk > kSupWarps) return;

    for (int c = warp; c < nchunk; c += kSupWarps) {
        const int kbase = kt_begin * 16 + c * kSupChunkHalves;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* src  = x + static_cast<std::size_t>(t) * k + kbase;
            const __half* su = suh + kbase;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
            }
            exl3::had128_wave_scaled(v, lane);
            auto* p = reinterpret_cast<std::uint32_t*>(&s_xu[t][c * (kSupChunkHalves / 2)]) + lane * 2;
            p[0] = sup_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
            p[1] = sup_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
        }
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int ktl, const __half2 (&f)[4]) {
        const int off = ktl * 8 + a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::uint32_t* xp = &s_xu[t][off];
            const __half2 xa = *reinterpret_cast<const __half2*>(xp);
            const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    if constexpr (Shfl && (bits == 6 || bits == 8)) {
        constexpr int DS = 4;
        const int lp     = p >> 1;
        const int lq     = q >> 1;
        const u32* tp    = tile0;
        uint2 V[DS];
#pragma unroll
        for (int d = 0; d < DS; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = shfl_load_68<bits>(src, lane);
        }
        int ktl = 0;
        for (; ktl + DS <= avail; ktl += DS) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < DS; ++d) {
                const int pd   = (DS + d) <= lim ? (DS + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = shfl_load_68<bits>(src, lane);
                __half2 f[4];
                shfl_frags_68<bits>(V[d], lane, lp, lq, odd, qsh, f);
                dot(ktl + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(DS) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            const uint2 Vv = shfl_load_68<bits>(tp, lane);
            __half2 f[4];
            shfl_frags_68<bits>(Vv, lane, lp, lq, odd, qsh, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    } else if (tri && CB == 2) {
        int own_off, extra_off, qsh;
        bool odd;
        tri_word_geom<bits>(lane, own_off, extra_off, odd, qsh);
        auto frags = [&](const uint2& own, u32 ex, __half2 (&f)[4]) {
            const u32 w0 = odd ? ex : own.x;
            const u32 w1 = odd ? own.x : own.y;
            const u32 w2 = odd ? own.y : ex;
            if constexpr (bits == 5 && CB == 2) {
                field_frags_5_cb2(w0, w1, w2, qsh, f);
            } else {
                u32 fw[3];
                dword_field_words(w0, w1, w2, qsh, fw);
                dword_field_frags<bits, CB>(fw, f);
            }
        };
        const u32* tp = tile0;
        uint2 V[D];
        u32 E[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + own_off);
            E[d] = src[extra_off];
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int ktl = 0;
        for (; ktl + 2 * D <= avail; ktl += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + own_off);
                const u32 En   = src[extra_off];
                __half2 f[4];
                frags(V[d], E[d], f);
                dot(ktl + d, f);
                V[d] = Vn;
                E[d] = En;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (ktl < avail) {
                __half2 f[4];
                frags(V[d], E[d], f);
                dot(ktl, f);
                ++ktl;
            }
        }
        if (ktl < avail) {
            tp += tri_strideD;
            for (; ktl < avail; ++ktl) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + own_off);
                const u32 Ev   = tp[extra_off];
                __half2 f[4];
                frags(Vv, Ev, f);
                dot(ktl, f);
                tp += tile_stride;
            }
        }
    } else {
        auto load = [&](const u32* t, uint2& av, uint2& bv) {
            av = *reinterpret_cast<const uint2*>(t + p);
            bv = *reinterpret_cast<const uint2*>(t + q);
        };
        auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, CB>(fw, f);
        };
        const u32* tp = tile0;
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        int ktl = 0;
        for (; ktl + D <= avail; ktl += D) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                dot(ktl + d, f);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            uint2 Av, Bv;
            load(tp, Av, Bv);
            __half2 f[4];
            frags(Av, Bv, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

__global__ __launch_bounds__(64) void out_had_swiglu_kernel(
    const float* __restrict__ part_gu, const __half* __restrict__ gate_svh,
    const __half* __restrict__ up_svh, std::int32_t n, std::int32_t tokens, std::int32_t slices,
    Bf16* __restrict__ act_bf16) {
    __shared__ float s_u[128];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const std::size_t plane = static_cast<std::size_t>(slices) * tokens * n;
    const float* pbase      = (warp == 0) ? part_gu : (part_gu + plane);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* p =
            pbase + (static_cast<std::size_t>(s) * tokens + row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += p[i];
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = (warp == 0 ? gate_svh : up_svh) + chunk;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float raw = v[i] * __half2float(sv[lane * 4 + i]);
        y[i]            = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(raw)));
    }
    if (warp == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) s_u[lane * 4 + i] = y[i];
    }
    __syncthreads();
    if (warp == 0) {
        auto* dst = reinterpret_cast<std::uint16_t*>(act_bf16) + static_cast<std::size_t>(row) * n +
                    chunk;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = lane * 4 + i;
            dst[c]      = bf16_bits_of(y[i] / (1.0f + __expf(-y[i])) * s_u[c]);
        }
    }
}

// QWR_SUP7_QSA_KVI_FUSE=1 (default OFF): fuses QSA k (n=512, 16 blocks) || v (n=512, 16 blocks)
// || idx_qk (n=640, 20 blocks) into ONE 416-CTA horizontal launch + ONE 13-CTA out_had launch for
// T = 2..6. Eliminates 44 WDDM launches/round with bit-identical gemv_sup_kernel math.
template <int bits, int Tokens>
__global__ __launch_bounds__(kSupThreads) void gemv_sup_kvi_kernel(
    const Bf16* __restrict__ x, Exl3Weight wk, Exl3Weight wv, Exl3Weight widx,
    float* __restrict__ part_k, float* __restrict__ part_v, float* __restrict__ part_idx,
    std::int32_t kt_per_slice) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    __shared__ std::uint32_t s_xu[Tokens][kSupSliceU32];

    const int bx = static_cast<int>(blockIdx.x);
    const int bk = wk.n / (kSupWarps * 16);
    const int bv = wv.n / (kSupWarps * 16);
    Exl3Weight w;
    float* part_base;
    int local_bx;
    if (bx < bk) {
        w         = wk;
        part_base = part_k;
        local_bx  = bx;
    } else if (bx < bk + bv) {
        w         = wv;
        part_base = part_v;
        local_bx  = bx - bk;
    } else {
        w         = widx;
        part_base = part_idx;
        local_bx  = bx - bk - bv;
    }

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int ntile  = local_bx * kSupWarps + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int k      = w.k;
    const int n      = w.n;
    const int ntiles = n >> 4;
    const int slice  = static_cast<int>(blockIdx.y);
    float* part_slice = part_base + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    const int avail    = kt_end - kt_begin;
    if (avail <= 0) return;
    const int nchunk = (avail * 16 + kSupChunkHalves - 1) / kSupChunkHalves;
    if (nchunk > kSupWarps) return;

    for (int c = warp; c < nchunk; c += kSupWarps) {
        const int kbase = kt_begin * 16 + c * kSupChunkHalves;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* src  = x + static_cast<std::size_t>(t) * k + kbase;
            const __half* su = w.suh + kbase;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
            }
            exl3::had128_wave_scaled(v, lane);
            auto* p = reinterpret_cast<std::uint32_t*>(&s_xu[t][c * (kSupChunkHalves / 2)]) + lane * 2;
            p[0] = sup_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
            p[1] = sup_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
        }
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int ktl, const __half2 (&f)[4]) {
        const int off = ktl * 8 + a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::uint32_t* xp = &s_xu[t][off];
            const __half2 xa = *reinterpret_cast<const __half2*>(xp);
            const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(w.trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };
    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int ktl = 0;
    for (; ktl + D <= avail; ktl += D) {
        const int lim = avail - 1 - ktl;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(ktl + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; ktl < avail; ++ktl) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(ktl, f);
        tp += tile_stride;
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;
    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// QWR_QSA_KV_CB2=1: isolated mul1 5-bit k||v-only fusion (idx_qk 6-bit stays on its own path).
// Same folded rotate + dword_field_frags<5,2> + fdot2/DPP order as the separate CB=2 calls.
template <int Tokens>
__global__ __launch_bounds__(kSupThreads) void gemv_sup_kv_cb2_kernel(
    const Bf16* __restrict__ x, Exl3Weight wk, Exl3Weight wv, float* __restrict__ part_k,
    float* __restrict__ part_v, std::int32_t kt_per_slice, bool tri = false) {
    constexpr int bits = 5;
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    __shared__ std::uint32_t s_xu[Tokens][kSupSliceU32];

    const int bx = static_cast<int>(blockIdx.x);
    const int bk = wk.n / (kSupWarps * 16);
    Exl3Weight w;
    float* part_base;
    int local_bx;
    if (bx < bk) {
        w         = wk;
        part_base = part_k;
        local_bx  = bx;
    } else {
        w         = wv;
        part_base = part_v;
        local_bx  = bx - bk;
    }

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int ntile  = local_bx * kSupWarps + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int k      = w.k;
    const int n      = w.n;
    const int ntiles = n >> 4;
    const int slice  = static_cast<int>(blockIdx.y);
    float* part_slice = part_base + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    const int avail    = kt_end - kt_begin;
    if (avail <= 0) return;
    const int nchunk = (avail * 16 + kSupChunkHalves - 1) / kSupChunkHalves;
    if (nchunk > kSupWarps) return;

    for (int c = warp; c < nchunk; c += kSupWarps) {
        const int kbase = kt_begin * 16 + c * kSupChunkHalves;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* src  = x + static_cast<std::size_t>(t) * k + kbase;
            const __half* su = w.suh + kbase;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
            }
            exl3::had128_wave_scaled(v, lane);
            auto* p = reinterpret_cast<std::uint32_t*>(&s_xu[t][c * (kSupChunkHalves / 2)]) + lane * 2;
            p[0] = sup_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
            p[1] = sup_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
        }
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int ktl, const __half2 (&f)[4]) {
        const int off = ktl * 8 + a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::uint32_t* xp = &s_xu[t][off];
            const __half2 xa = *reinterpret_cast<const __half2*>(xp);
            const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(w.trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    const u32* tp = tile0;
    uint2 V[D];
    if (tri) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        const int load_lane = lane < pairs ? lane : 0;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            field_frags_5_cb2(w0, w1, w2, qsh, f);
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int ktl = 0;
        for (; ktl + 2 * D <= avail; ktl += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
                __half2 f[4];
                frags(V[d], f);
                dot(ktl + d, f);
                V[d] = Vn;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (ktl < avail) {
                __half2 f[4];
                frags(V[d], f);
                dot(ktl, f);
                ++ktl;
            }
        }
        if (ktl < avail) {
            tp += tri_strideD;
            for (; ktl < avail; ++ktl) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + 2 * load_lane);
                __half2 f[4];
                frags(Vv, f);
                dot(ktl, f);
                tp += tile_stride;
            }
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<5, 2>(fw, f);
        };
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = tile_pair_load(src, lane, pairs);
        }
        int ktl = 0;
        for (; ktl + D <= avail; ktl += D) {
            const int lim = avail - 1 - ktl;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = tile_pair_load(src, lane, pairs);
                __half2 f[4];
                frags(V[d], f);
                dot(ktl + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; ktl < avail; ++ktl) {
            const uint2 Vv = tile_pair_load(tp, lane, pairs);
            __half2 f[4];
            frags(Vv, f);
            dot(ktl, f);
            tp += tile_stride;
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;
    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

__global__ __launch_bounds__(32) void out_had_kv_kernel(
    const float* __restrict__ part_k, const float* __restrict__ part_v,
    const __half* __restrict__ svh_k, const __half* __restrict__ svh_v, std::int32_t nk,
    std::int32_t nv, std::int32_t tokens, std::int32_t slices, Bf16* __restrict__ out_k,
    Bf16* __restrict__ out_v) {
    const int bx = static_cast<int>(blockIdx.x);
    const int ck = nk >> 7;
    const float* part;
    const __half* svh;
    Bf16* out;
    int n, local_bx;
    if (bx < ck) {
        part = part_k; svh = svh_k; out = out_k; n = nk; local_bx = bx;
    } else {
        part = part_v; svh = svh_v; out = out_v; n = nv; local_bx = bx - ck;
    }
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = local_bx * 128;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* p = part + (static_cast<std::size_t>(s) * tokens + row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += p[i];
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + chunk;
    auto* dst = reinterpret_cast<std::uint16_t*>(out) + static_cast<std::size_t>(row) * n + chunk;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane * 4 + i] = bf16_bits_of(v[i] * __half2float(sv[lane * 4 + i]));
    }
}

__global__ __launch_bounds__(32) void out_had_kvi_kernel(
    const float* __restrict__ part_k, const float* __restrict__ part_v,
    const float* __restrict__ part_idx, const __half* __restrict__ svh_k,
    const __half* __restrict__ svh_v, const __half* __restrict__ svh_idx, std::int32_t nk,
    std::int32_t nv, std::int32_t nidx, std::int32_t tokens, std::int32_t slices,
    Bf16* __restrict__ out_k, Bf16* __restrict__ out_v, Bf16* __restrict__ out_idx) {
    const int bx = static_cast<int>(blockIdx.x);
    const int ck = nk >> 7;
    const int cv = nv >> 7;
    const float* part;
    const __half* svh;
    Bf16* out;
    int n, local_bx;
    if (bx < ck) {
        part = part_k; svh = svh_k; out = out_k; n = nk; local_bx = bx;
    } else if (bx < ck + cv) {
        part = part_v; svh = svh_v; out = out_v; n = nv; local_bx = bx - ck;
    } else {
        part = part_idx; svh = svh_idx; out = out_idx; n = nidx; local_bx = bx - ck - cv;
    }
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = local_bx * 128;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* p = part + (static_cast<std::size_t>(s) * tokens + row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += p[i];
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + chunk;
    auto* dst = reinterpret_cast<std::uint16_t*>(out) + static_cast<std::size_t>(row) * n + chunk;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane * 4 + i] = bf16_bits_of(v[i] * __half2float(sv[lane * 4 + i]));
    }
}

// --------------------------------------------------------------------------- Cycle 8 Fused Kernels
// QWR_SUP8_SLICE1_FUSE=1 (default OFF): 8-warp (128-col) fused gemv_rows + out_had for slices == 1
// projections at T = 2..6 (30x gdn.qkv, 30x gdn.z, 10x qsa.q). Eliminates out_had launches and 100%
// of partial-buffer DRAM traffic while preserving exact bit-identical arithmetic.
template <int bits, int Tokens>
__global__ __launch_bounds__(256) void gemv_rows_had_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, LinearEpilogueParams ep) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int col0  = static_cast<int>(blockIdx.x) * 128;
    const int ntile = static_cast<int>(blockIdx.x) * 8 + warp;
    const int g     = lane >> 2;
    const int a     = lane & 3;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(kt_end - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int kt = 0;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(kt + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; kt < kt_end; ++kt) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(kt, f);
        tp += tile_stride;
    }

    __shared__ float sY[Tokens][128];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            sY[t][warp * 16 + g]     = acc[t][0];
            sY[t][warp * 16 + g + 8] = acc[t][1];
        }
    }
    __syncthreads();

    if (warp < Tokens) {
        const int t = warp;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[t][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = v[i] * __half2float(sv[lane * 4 + i]);
            epi_store(ep, n, col0 + lane * 4 + i, t, y);
        }
    }
}

// QWR_SUP11_SLICE2_OUT=1 (default OFF): 4-slice 64-CTA fused GEMV + L2-hot slice reduce + H128 +
// epilogue for n=2048, k=4096 (30x gdn.out + 10x qsa.o). Eliminates 40 out_had launches/rd while
// filling all 60 CUs (64 CTAs x 8 warps = 512 waves) and keeping the 128 KB part buffer in L2.
__device__ unsigned int g_sup11_out_arrive[32];

template <int bits, int Tokens>
__global__ __launch_bounds__(256) void gemv_rows_had_s4_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, float* __restrict__ part,
    LinearEpilogueParams ep) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kSlices = 4;
    constexpr int kWords  = 8 * bits;
    constexpr int D       = 2;
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int colblk = static_cast<int>(blockIdx.x);
    const int slice  = static_cast<int>(blockIdx.y);
    const int col0   = colblk * 128;
    const int ntile  = colblk * 8 + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ntiles = n >> 4;
    const int kt_tot = k >> 4;
    const int kt_per = kt_tot / kSlices;
    const int kt_beg = slice * kt_per;
    const int kt_end = kt_beg + kt_per;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_beg) * ntiles + ntile) * kWords;
    const u32* last  = tbase + (static_cast<std::size_t>(kt_end - 1) * ntiles + ntile) * kWords;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int kt = kt_beg;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(kt + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; kt < kt_end; ++kt) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(kt, f);
        tp += tile_stride;
    }

    const std::size_t sstride = static_cast<std::size_t>(Tokens) * static_cast<std::size_t>(n);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            float* dst = part + static_cast<std::size_t>(slice) * sstride +
                         static_cast<std::size_t>(t) * n + col0 + warp * 16 + g;
            dst[0] = acc[t][0];
            dst[8] = acc[t][1];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicInc(&g_sup11_out_arrive[colblk], kSlices - 1u) == (kSlices - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (warp < Tokens) {
        const int t = warp;
        const volatile float* pv = part + static_cast<std::size_t>(t) * n + col0 + lane * 4;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < kSlices; ++s) {
            const volatile float* ps = pv + static_cast<std::size_t>(s) * sstride;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += ps[i];
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = v[i] * __half2float(sv[lane * 4 + i]);
            epi_store(ep, n, col0 + lane * 4 + i, t, y);
        }
    }
}

// QWR_SUP11_GR_UPMIX=1 (default OFF): 64-CTA (16 dchunk x 4 stream) single-pass gr.up + had128 +
// sigmoid * xn + L2-hot 4-stream reduce -> mix_out. Reads w_up 1x across all T tokens.
__device__ unsigned int g_sup11_gr_arrive[16];

template <int bits, int Tokens>
__global__ __launch_bounds__(256) void gr_up_mix_sup11_kernel(
    const std::uint16_t* __restrict__ xr_up, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, const float* __restrict__ xn, float* __restrict__ gr_scratch,
    Bf16* __restrict__ mix_out) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kK      = 256;
    constexpr int kN      = 8192;
    constexpr int kHidden = 2048;
    constexpr int kWords  = 8 * bits;
    constexpr int kNtiles = kN >> 4;   // 512
    constexpr int kKtEnd  = kK >> 4;   // 16
    constexpr int D       = 2;

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int dchunk = static_cast<int>(blockIdx.x);  // 0..15
    const int stream = static_cast<int>(blockIdx.y);  // 0..3
    const int col0   = stream * kHidden + dchunk * 128;
    const int ntile  = (col0 >> 4) + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;

    __shared__ __half sX[Tokens][kK];
    for (int t = 0; t < Tokens; ++t) {
        sX[t][tid] = reinterpret_cast<const __half*>(xr_up)[static_cast<std::size_t>(t) * kK + tid];
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(kNtiles) * kWords;
    const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(kKtEnd - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* ptr, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(ptr + p);
        bv = *reinterpret_cast<const uint2*>(ptr + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    for (int kt = 0; kt < kKtEnd; kt += D) {
        const int lim = kKtEnd - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            const int kbase = (kt + d) * 16 + 2 * a;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const __half2 xa = *reinterpret_cast<const __half2*>(&sX[t][kbase]);
                const __half2 xb = *reinterpret_cast<const __half2*>(&sX[t][kbase + 8]);
                acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
                acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
                acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
            }
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }

    __shared__ float sY[Tokens][128];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            sY[t][warp * 16 + g]     = acc[t][0];
            sY[t][warp * 16 + g + 8] = acc[t][1];
        }
    }
    __syncthreads();

    if (warp < Tokens) {
        const int t = warp;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[t][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
        const float* xnr = xn + static_cast<std::size_t>(t) * kN + col0;
        float* dst       = gr_scratch + static_cast<std::size_t>(t) * kN + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c   = lane * 4 + i;
            const float y = v[i] * __half2float(sv[c]);
            dst[c]        = (1.0f / (1.0f + __expf(-y))) * xnr[c];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicInc(&g_sup11_gr_arrive[dchunk], 3u) == 3u) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    const volatile float* gv = gr_scratch;
    for (int idx = tid; idx < Tokens * 128; idx += 256) {
        const int t = idx >> 7;
        const int c = idx & 127;
        const int d = dchunk * 128 + c;
        const std::size_t base = static_cast<std::size_t>(t) * kN + d;
        const float m = gv[base] + gv[base + kHidden] + gv[base + 2 * kHidden] + gv[base + 3 * kHidden];
        mix_out[static_cast<std::size_t>(t) * kHidden + d] = hip_bfloat16(0.25f * m);
    }
}

// QWR_GDN_QKVZ_PAIR=1: mul1 5-bit qkv||z pair fused GEMV + last-arrival out_had epilogue.
// Each 256-thread CTA owns 128 columns (8 warps x 16) of one projection and one k slice; the
// per-warp reader is the trusted gemv_rows_kernel<5,Tokens,false,2> coalesced tile-pair reader,
// so every partial and the final slice-ascending H128/svh/BF16 epilogue are bit-identical to the
// separate rot_rows + launch_gemv + out_had path. Grid x = qkv blocks + z blocks, grid y = max
// slices; qkv's unused y slices return before touching the arrival counter.
__device__ unsigned int g_gdn_qkvz_arrive[256];

template <int Tokens>
__global__ __launch_bounds__(256) void gemv_rows_qkvz_had_pair_kernel(
    const std::uint16_t* __restrict__ xr_a, const std::uint16_t* __restrict__ xr_b,
    const std::uint16_t* __restrict__ trellis_a, const __half* __restrict__ svh_a,
    const std::uint16_t* __restrict__ trellis_b, const __half* __restrict__ svh_b,
    std::int32_t k, std::int32_t na, std::int32_t nb, std::int32_t per_a,
    std::int32_t slices_a, std::int32_t per_b, std::int32_t slices_b,
    float* __restrict__ part_a, float* __restrict__ part_b, Bf16* __restrict__ out,
    std::int32_t out_ld, const Bf16* __restrict__ x_ab, const float* __restrict__ w_ab,
    float* __restrict__ out_ab, bool tri = false) {
    static_assert(Tokens >= 2 && Tokens <= 8);
    constexpr int bits  = 5;
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    const int bx         = static_cast<int>(blockIdx.x);
    const int blocks_a   = na >> 7;
    const bool is_b      = bx >= blocks_a;
    const int lbx        = is_b ? (bx - blocks_a) : bx;
    const int n          = is_b ? nb : na;
    const int slice      = static_cast<int>(blockIdx.y);
    const int slices     = is_b ? slices_b : slices_a;
    if (slice >= slices) {
        // Fold GDN ab [64][2048] F32 GEMV into the dead qkv CTAs (slices 5..7):
        // slice 5, bx 0..7 gives 8 CTAs x 8 warps = 64 rows, exact gemv_float_wide_batch order.
        if (!is_b && slice == 5 && bx < 8 && w_ab != nullptr && x_ab != nullptr &&
            out_ab != nullptr) {
            const int lane2 = static_cast<int>(threadIdx.x) & 31;
            const int warp2 = static_cast<int>(threadIdx.x) >> 5;
            const int row   = bx * 8 + warp2;
            const float* rf = w_ab + static_cast<std::int64_t>(row) * k;
            float part[Tokens];
#pragma unroll
            for (int s2 = 0; s2 < Tokens; ++s2) part[s2] = 0.0f;
            for (int base = 0; base < k; base += 256) {
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
#pragma unroll
                    for (int t2 = 0; t2 < 4; ++t2) {
                        const int idx = base + g2 * 128 + lane2 + 32 * t2;
                        const float wv = rf[idx];
#pragma unroll
                        for (int s2 = 0; s2 < Tokens; ++s2) {
                            part[s2] += wv * bf16_to_float_d(
                                                 x_ab[static_cast<std::size_t>(s2) * k + idx]);
                        }
                    }
                }
            }
#pragma unroll
            for (int s2 = 0; s2 < Tokens; ++s2) {
                float v = part[s2];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
                if (lane2 == 0) out_ab[static_cast<std::size_t>(s2) * 64 + row] = v;
            }
        }
        return;
    }
    const std::uint16_t* xr      = is_b ? xr_b : xr_a;
    const std::uint16_t* trellis = is_b ? trellis_b : trellis_a;
    const __half* svh            = is_b ? svh_b : svh_a;
    float* part                  = is_b ? part_b : part_a;
    const std::int32_t per       = is_b ? per_b : per_a;
    const int out_col_bias       = is_b ? na : 0;

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int tid   = static_cast<int>(threadIdx.x);
    const int ntile = lbx * 8 + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int ntiles   = n >> 4;
    const int kt_total = k >> 4;
    const int kt_begin = slice * per;
    const int kt_end   = std::min(kt_total, kt_begin + per);
    if (kt_begin >= kt_end) return;
    float* part_slice = part + static_cast<std::size_t>(slice) * Tokens * n;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail = kt_end - kt_begin;
    const u32* last = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    const u32* tp = tile0;
    uint2 V[D];
    if (tri) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        const int load_lane = lane < pairs ? lane : 0;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            field_frags_5_cb2(w0, w1, w2, qsh, f);
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int kt = kt_begin;
        for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (kt < kt_end) {
                __half2 f[4];
                frags(V[d], f);
                dot(kt, f);
                ++kt;
            }
        }
        if (kt < kt_end) {
            tp += tri_strideD;
            for (; kt < kt_end; ++kt) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + 2 * load_lane);
                __half2 f[4];
                frags(Vv, f);
                dot(kt, f);
                tp += tile_stride;
            }
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, 2>(fw, f);
        };
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = tile_pair_load(src, lane, pairs);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = tile_pair_load(src, lane, pairs);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = tile_pair_load(tp, lane, pairs);
            __half2 f[4];
            frags(Vv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a == 0) {
        const int col = ntile * 16 + g;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
            dst[0]     = acc[t][0];
            dst[8]     = acc[t][1];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicInc(&g_gdn_qkvz_arrive[bx], static_cast<unsigned>(slices) - 1u) ==
                   static_cast<unsigned>(slices) - 1u)
                      ? 1
                      : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (warp < Tokens) {
        const int t = warp;
        const int col0 = lbx * 128;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int s = 0; s < slices; ++s) {
            const float* ps = part + (static_cast<std::size_t>(s) * Tokens + t) * n + col0 +
                              lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += ps[i];
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
        auto* dst = reinterpret_cast<std::uint16_t*>(out) +
                    static_cast<std::size_t>(t) * out_ld + out_col_bias + col0 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i] = bf16_bits_of(v[i] * __half2float(sv[lane * 4 + i]));
        }
    }
}

// QWR_SUP8_GDN_QKVZ=1 (default OFF): reads ws.mix_bf16 once and rotates for both w.qkv and w.z.
__global__ __launch_bounds__(32) void rot_rows_pair_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ suh_a, const __half* __restrict__ suh_b,
    std::uint16_t* __restrict__ xr_a, std::uint16_t* __restrict__ xr_b, std::int32_t k) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int row   = static_cast<int>(blockIdx.y);
    const Bf16* src = x + static_cast<std::size_t>(row) * k + chunk;
    float xf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) xf[i] = bf16_to_float_d(src[lane * 4 + i]);
    {
        const __half* su = suh_a + chunk;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = xf[i] * __half2float(su[lane * 4 + i]);
        exl3::had128_wave_scaled(v, lane);
        std::uint16_t* dst = xr_a + static_cast<std::size_t>(row) * k + chunk;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
    }
    {
        const __half* su = suh_b + chunk;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = xf[i] * __half2float(su[lane * 4 + i]);
        exl3::had128_wave_scaled(v, lane);
        std::uint16_t* dst = xr_b + static_cast<std::size_t>(row) * k + chunk;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
    }
}

// Horizontal pair of slices==1 gemv_rows_had: blockIdx.x < na/128 -> w_a (qkv), else -> w_b (z).
template <int bits, int Tokens>
__global__ __launch_bounds__(256) void gemv_rows_had_pair_kernel(
    const std::uint16_t* __restrict__ xr_a, const std::uint16_t* __restrict__ xr_b,
    Exl3Weight wa, Exl3Weight wb, Bf16* __restrict__ out_qkvz, std::int32_t out_ld) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    const int bx     = static_cast<int>(blockIdx.x);
    const int chunks_a = wa.n >> 7;
    const bool is_b  = bx >= chunks_a;
    const int lbx    = is_b ? (bx - chunks_a) : bx;
    const Exl3Weight& w = is_b ? wb : wa;
    const std::uint16_t* xr = is_b ? xr_b : xr_a;
    const int out_col_bias  = is_b ? wa.n : 0;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = lbx * 128;
    const int ntile  = lbx * 8 + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int k      = w.k;
    const int n      = w.n;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(w.trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(kt_end - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int kt = 0;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(kt + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; kt < kt_end; ++kt) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(kt, f);
        tp += tile_stride;
    }

    __shared__ float sY[Tokens][128];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            sY[t][warp * 16 + g]     = acc[t][0];
            sY[t][warp * 16 + g + 8] = acc[t][1];
        }
    }
    __syncthreads();

    if (warp < Tokens) {
        const int t = warp;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[t][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = w.svh + col0;
        auto* dst = reinterpret_cast<std::uint16_t*>(out_qkvz) +
                    static_cast<std::size_t>(t) * out_ld + out_col_bias + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[lane * 4 + i] = bf16_bits_of(v[i] * __half2float(sv[lane * 4 + i]));
        }
    }
}

// QWR_C14_GDN_PRE_FUSE=1|2 (default OFF): fuses rot_rows(qkv) + rot_rows(z) + linear(ab) into
// ONE 32-CTA launch for T = 4 (CTAs 0..15 rotate both qkv & z reading ws.mix_bf16 once; CTAs
// 16..31 compute F32 w_ab [64, 2048] with coalesced uint4 + LDS staging, exact warp_sum order).
template <int Tokens>
__global__ __launch_bounds__(128) void gdn_rot_ab_c14_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ suh_a, const __half* __restrict__ suh_b,
    std::uint16_t* __restrict__ xr_a, std::uint16_t* __restrict__ xr_b,
    const float* __restrict__ w_ab, float* __restrict__ out_ab, std::int32_t k) {
    static_assert(Tokens == 4, "gdn_rot_ab_c14: T == 4");
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx   = static_cast<int>(blockIdx.x);

    if (bx < 16) {
        const int chunk = bx * 128;
        const int row   = warp;
        const Bf16* src = x + static_cast<std::size_t>(row) * k + chunk;
        float xf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xf[i] = bf16_to_float_d(src[lane * 4 + i]);
        {
            const __half* su = suh_a + chunk;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xf[i] * __half2float(su[lane * 4 + i]);
            exl3::had128_wave_scaled(v, lane);
            std::uint16_t* dst = xr_a + static_cast<std::size_t>(row) * k + chunk;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
        }
        {
            const __half* su = suh_b + chunk;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xf[i] * __half2float(su[lane * 4 + i]);
            exl3::had128_wave_scaled(v, lane);
            std::uint16_t* dst = xr_b + static_cast<std::size_t>(row) * k + chunk;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
        }
        return;
    }

    // CTAs 16..31: F32 ab projection (64 rows, 4 warps/CTA -> 16 CTAs).
    constexpr int kWarps   = 4;
    constexpr int kPerLane = 4;
    constexpr int kGroup   = 128;
    constexpr int kBatch   = 2;
    constexpr int kRound   = kBatch * kGroup;  // 256
    __shared__ float sx[Tokens * 2048];
    __shared__ float sw[kWarps * kRound];

    const int total_x = Tokens * k;
    for (int base = 0; base < total_x; base += 128 * 8) {
        const int i = base + tid * 8;
        if (i + 8 <= total_x) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x + i);
            const auto b2f  = [](std::uint32_t u) -> float2 {
                return make_float2(__uint_as_float((u & 0xffffu) << 16),
                                   __uint_as_float(u & 0xffff0000u));
            };
            const float2 a0 = b2f(raw.x);
            const float2 a1 = b2f(raw.y);
            const float2 a2 = b2f(raw.z);
            const float2 a3 = b2f(raw.w);
            *reinterpret_cast<float4*>(sx + i)     = make_float4(a0.x, a0.y, a1.x, a1.y);
            *reinterpret_cast<float4*>(sx + i + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
        }
    }
    __syncthreads();

    const int row      = (bx - 16) * kWarps + warp;
    const float* row_f = w_ab + static_cast<std::int64_t>(row) * k;
    float* slot        = sw + warp * kRound;
    float partial[Tokens];
#pragma unroll
    for (int s = 0; s < Tokens; ++s) partial[s] = 0.0f;

    for (int base = 0; base < k; base += kRound) {
#pragma unroll
        for (int g = 0; g < kBatch; ++g) {
            const int at = base + g * kGroup + kPerLane * lane;
            *reinterpret_cast<uint4*>(slot + g * kGroup + kPerLane * lane) =
                *reinterpret_cast<const uint4*>(row_f + at);
        }
        __syncwarp();
#pragma unroll
        for (int g = 0; g < kBatch; ++g) {
#pragma unroll
            for (int t = 0; t < kPerLane; ++t) {
                const int idx  = base + g * kGroup + lane + 32 * t;
                const float wv = slot[g * kGroup + lane + 32 * t];
#pragma unroll
                for (int s = 0; s < Tokens; ++s) partial[s] += wv * sx[s * k + idx];
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int s = 0; s < Tokens; ++s) {
        float sum = partial[s];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
        if (lane == 0) out_ab[static_cast<std::int64_t>(s) * 64 + row] = sum;
    }
}

// Raw-pointer horizontal qkv || z (avoids Exl3Weight by-value struct argument spill).
// Shfl=true is the W18 exact coalesced reader: same words, D=4, same fdot2/xor tree.
template <int bits, int Tokens, bool Shfl = false, int CB = 1>
__global__ __launch_bounds__(256) void gemv_rows_had_pair_raw_kernel(
    const std::uint16_t* __restrict__ xr_a, const std::uint16_t* __restrict__ xr_b,
    const std::uint16_t* __restrict__ trellis_a, const __half* __restrict__ svh_a,
    const std::uint16_t* __restrict__ trellis_b, const __half* __restrict__ svh_b,
    std::int32_t k, std::int32_t na, std::int32_t nb, Bf16* __restrict__ out_qkvz,
    std::int32_t out_ld) {
    static_assert(bits >= 5 && Tokens >= 2 && Tokens <= 8);
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    const int bx         = static_cast<int>(blockIdx.x);
    const int chunks_a   = na >> 7;
    const bool is_b      = bx >= chunks_a;
    const int lbx        = is_b ? (bx - chunks_a) : bx;
    const std::uint16_t* xr      = is_b ? xr_b : xr_a;
    const std::uint16_t* trellis = is_b ? trellis_b : trellis_a;
    const __half* svh            = is_b ? svh_b : svh_a;
    const int n                  = is_b ? nb : na;
    const int out_col_bias       = is_b ? na : 0;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = lbx * 128;
    const int ntile  = lbx * 8 + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(kt_end - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits, CB>(fw, f);
    };

    const u32* tp = tile0;
    if constexpr (Shfl && (bits == 6 || bits == 8)) {
        constexpr int DS = 4;
        const int lp = p >> 1;
        const int lq = q >> 1;
        uint2 V[DS];
#pragma unroll
        for (int d = 0; d < DS; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = shfl_load_68<bits>(src, lane);
        }
        int kt = 0;
        for (; kt + DS <= kt_end; kt += DS) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < DS; ++d) {
                const int pd   = (DS + d) <= lim ? (DS + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = shfl_load_68<bits>(src, lane);
                __half2 f[4];
                shfl_frags_68<bits>(V[d], lane, lp, lq, odd, qsh, f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(DS) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = shfl_load_68<bits>(tp, lane);
            __half2 f[4];
            shfl_frags_68<bits>(Vv, lane, lp, lq, odd, qsh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else {
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        int kt = 0;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                dot(kt + d, f);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            uint2 Av, Bv;
            load(tp, Av, Bv);
            __half2 f[4];
            frags(Av, Bv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }

    __shared__ float sY[Tokens][128];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            sY[t][warp * 16 + g]     = acc[t][0];
            sY[t][warp * 16 + g + 8] = acc[t][1];
        }
    }
    __syncthreads();

    if (warp < Tokens) {
        const int t = warp;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[t][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
        auto* dst = reinterpret_cast<std::uint16_t*>(out_qkvz) +
                    static_cast<std::size_t>(t) * out_ld + out_col_bias + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[lane * 4 + i] = bf16_bits_of(v[i] * __half2float(sv[lane * 4 + i]));
        }
    }
}

// QWR_SUP8_GR_UPMIX=1 (default OFF): fuses gr.up EXL3 GEMV (k=256, n=8192, slices=1) + out_had +
// GrMix + F32->BF16 into ONE 16*T CTA launch across all 80 GR mixes/round.
template <int bits>
__global__ __launch_bounds__(256) void gr_up_mix_sup8_kernel(
    const std::uint16_t* __restrict__ xr_up, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, const float* __restrict__ xn, Bf16* __restrict__ mix_out) {
    static_assert(bits >= 5);
    constexpr int kK      = 256;
    constexpr int kN      = 8192;
    constexpr int kHidden = 2048;
    constexpr int kWords  = 8 * bits;
    constexpr int kNtiles = kN >> 4;   // 512
    constexpr int kKtEnd  = kK >> 4;   // 16
    constexpr int D       = 2;

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int dchunk = static_cast<int>(blockIdx.x);  // 0..15
    const int t      = static_cast<int>(blockIdx.y);  // 0..T-1
    const int g      = lane >> 2;
    const int a      = lane & 3;

    __shared__ __half sX[kK];
    sX[tid] = reinterpret_cast<const __half*>(xr_up)[static_cast<std::size_t>(t) * kK + tid];
    __syncthreads();

    const int stream = warp >> 1;  // 0..3
    const int half   = warp & 1;   // 0..1
    const int nt0    = (stream * 16 + dchunk) * 8 + half * 4;

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(kNtiles) * kWords;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* ptr, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(ptr + p);
        bv = *reinterpret_cast<const uint2*>(ptr + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    __shared__ float sY[4][128];
    for (int rnt = 0; rnt < 4; ++rnt) {
        const int ntile  = nt0 + rnt;
        const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
        const u32* last  = tile0 + static_cast<std::size_t>(kKtEnd - 1) * tile_stride;
        float acc0 = 0.0f, acc1 = 0.0f;
        const u32* tp = tile0;
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        for (int kt = 0; kt < kKtEnd; kt += D) {
            const int lim = kKtEnd - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                const int kbase  = (kt + d) * 16 + 2 * a;
                const __half2 xa = *reinterpret_cast<const __half2*>(&sX[kbase]);
                const __half2 xb = *reinterpret_cast<const __half2*>(&sX[kbase + 8]);
                acc0 = __builtin_amdgcn_fdot2(f[0], xa, acc0, false);
                acc0 = __builtin_amdgcn_fdot2(f[1], xb, acc0, false);
                acc1 = __builtin_amdgcn_fdot2(f[2], xa, acc1, false);
                acc1 = __builtin_amdgcn_fdot2(f[3], xb, acc1, false);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        acc0 += dpp_xor1(acc0);
        acc0 += dpp_xor2(acc0);
        acc1 += dpp_xor1(acc1);
        acc1 += dpp_xor2(acc1);
        if (a == 0) {
            sY[stream][half * 64 + rnt * 16 + g]     = acc0;
            sY[stream][half * 64 + rnt * 16 + g + 8] = acc1;
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int s = warp;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[s][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + s * kHidden + dchunk * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sY[s][lane * 4 + i] = v[i] * __half2float(sv[lane * 4 + i]);
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int d = dchunk * 128 + tid;
        float m     = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float x = xn[static_cast<std::int64_t>(t) * kN + s * kHidden + d];
            m += (1.0f / (1.0f + __expf(-sY[s][tid]))) * x;
        }
        mix_out[static_cast<std::int64_t>(t) * kHidden + d] = hip_bfloat16(0.25f * m);
    }
}

// QWR_SUP9_SHORTHEAD_FUSE=1 (default OFF): 8-warp (128-col) fused T=1 gemv_pair + out_had for
// lm_head_shortlist (98K / 32K cols, slices == 1), eliminating out_had launches & partial traffic.
// QWR_W18_HEAD=1 selects the exact coalesced shuffle reader (D=4) for 6/8-bit shortlists.
template <int bits, int D = 3, bool Shfl = false>
__global__ __launch_bounds__(256) void gemv_pair_had_t1_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, LinearEpilogueParams ep) {
    static_assert(bits >= 5);
    constexpr int kWords = 8 * bits;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int ntile  = static_cast<int>(blockIdx.x) * 8 + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;

    float acc0 = 0.0f, acc1 = 0.0f;
    const __half* xh = reinterpret_cast<const __half*>(xr);
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const __half* xp = xh + kt * 16 + 2 * a;
        const __half2 xa = *reinterpret_cast<const __half2*>(xp);
        const __half2 xb = *reinterpret_cast<const __half2*>(xp + 8);
        acc0 = __builtin_amdgcn_fdot2(f[0], xa, acc0, false);
        acc0 = __builtin_amdgcn_fdot2(f[1], xb, acc0, false);
        acc1 = __builtin_amdgcn_fdot2(f[2], xa, acc1, false);
        acc1 = __builtin_amdgcn_fdot2(f[3], xb, acc1, false);
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + static_cast<std::size_t>(ntile) * kWords;
    const u32* last  = tile0 + static_cast<std::size_t>(kt_end - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    const u32* tp = tile0;
    if constexpr (Shfl && (bits == 6 || bits == 8)) {
        const int lp = p >> 1;
        const int lq = q >> 1;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = shfl_load_68<bits>(src, lane);
        }
        int kt = 0;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = shfl_load_68<bits>(src, lane);
                __half2 f[4];
                shfl_frags_68<bits>(V[d], lane, lp, lq, odd, qsh, f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = shfl_load_68<bits>(tp, lane);
            __half2 f[4];
            shfl_frags_68<bits>(Vv, lane, lp, lq, odd, qsh, f);
            dot(kt, f);
            tp += tile_stride;
        }
    } else {
        uint2 A[D], B[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            load(src, A[d], B[d]);
        }
        int kt = 0;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd   = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                uint2 An, Bn;
                load(src, An, Bn);
                __half2 f[4];
                frags(A[d], B[d], f);
                dot(kt + d, f);
                A[d] = An;
                B[d] = Bn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            uint2 Av, Bv;
            load(tp, Av, Bv);
            __half2 f[4];
            frags(Av, Bv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }

    acc0 += dpp_xor1(acc0);
    acc0 += dpp_xor2(acc0);
    acc1 += dpp_xor1(acc1);
    acc1 += dpp_xor2(acc1);

    __shared__ float sY[128];
    if (a == 0) {
        sY[warp * 16 + g]     = acc0;
        sY[warp * 16 + g + 8] = acc1;
    }
    __syncthreads();
    if (warp == 0) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            epi_store(ep, n, col0 + lane * 4 + i, 0, v[i] * __half2float(sv[lane * 4 + i]));
        }
    }
}

// QWR_SUP9_VERIFY_HEAD_U4=1 (default OFF): warp-private coalesced uint4 tile fetch into LDS
// (zero __syncthreads() in k-loop, 12 coalesced 16B loads instead of 128 redundant scalar nt loads)
// for T=2..8 verify lm_head (bits=6, 381 MB). Bit-identical to gemm_prefill_rail_kernel.
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_rail_u4_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    static_assert((8 * bits) % 4 == 0);
    constexpr int kWords = 8 * bits;
    constexpr int kVec4  = kWords / 4;  // 12 for bits=6, 16 for bits=8
    __shared__ __align__(16) std::uint32_t sT[kPrefillWarps][2][kWords];
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;

    const std::int32_t ntiles = n >> 4;
    const std::size_t stride  = static_cast<std::size_t>(ntiles) * kWords;
    const std::uint32_t* base =
        reinterpret_cast<const std::uint32_t*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + static_cast<std::size_t>(warp)) * kWords;

    const std::int32_t i_base = (lane * 8 * bits + bits - 16) >> 5;
    int wi[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = i_base + m;
        if (idx < 0) idx += kWords;
        if (idx >= kWords) idx -= kWords;
        wi[m] = idx;
    }

    auto fetch_tile = [&](int kt, int buf) {
        if (lane < kVec4) {
            const uint4* src = reinterpret_cast<const uint4*>(
                base + static_cast<std::size_t>(kt) * stride);
            uint4 v = src[lane];
            reinterpret_cast<uint4*>(sT[warp][buf])[lane] = v;
        }
    };

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;

    int buf = 0;
    fetch_tile(0, 0);
    __syncwarp();
    for (int kt = 0; kt < kt_end; ++kt) {
        uint4 nxt_v{};
        if (kt + 1 < kt_end && lane < kVec4) {
            const uint4* src = reinterpret_cast<const uint4*>(
                base + static_cast<std::size_t>(kt + 1) * stride);
            nxt_v = src[lane];
        }
        std::uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) w[m] = sT[warp][buf][wi[m]];
        __half2 f[4];
        exl3::lane_frags_from_words<bits>(w, lane, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 hv = f[j >> 1];
            sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                (j & 1) ? __high2half(hv) : __low2half(hv);
        }
        if (kt + 1 < kt_end && lane < kVec4) {
            reinterpret_cast<uint4*>(sT[warp][buf ^ 1])[lane] = nxt_v;
        }
        __syncwarp();

        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
        buf ^= 1;
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        if (row0 + r >= rows) continue;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                          static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
    }
}

// QWR_W18_HEAD=1 (default OFF): coalesced 24/32-lane non-temporal D=4 verify head (bits 5..8).
// Each warp fetches its 192/256-byte trellis tile exactly once with aligned 8-byte nt loads into
// a private LDS tile, then feeds the same tuple of four words to lane_frags_from_words, the same
// sB staging and the same kt / mma_f32 order as gemm_prefill_rail_u2_kernel. Nothing changes in
// the arithmetic, only the fetch fan-out and prefetch depth.
__device__ __forceinline__ uint2 w18_ld_u2_nt(const u32* p) {
    const auto* q = reinterpret_cast<const std::uint64_t*>(p);
    std::uint64_t v;
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
    v = __builtin_nontemporal_load(q);
#else
    v = *q;
#endif
#else
    v = *q;
#endif
    return make_uint2(static_cast<u32>(v), static_cast<u32>(v >> 32));
}

template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_w18_head_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    static_assert(bits >= 5 && bits <= 8, "W18 head: bits 5..8");
    constexpr int kWords = 8 * bits;
    constexpr int kVec2  = kWords / 2;  // 24 for bits=6, 32 for bits=8
    constexpr int D      = 4;
    __shared__ __align__(16) std::uint32_t sT[kPrefillWarps][kWords];
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;
    const std::int32_t ntiles = n >> 4;
    const std::size_t stride  = static_cast<std::size_t>(ntiles) * kWords;
    const u32* base = reinterpret_cast<const u32*>(trellis) +
                      (static_cast<std::size_t>(col0 >> 4) + static_cast<std::size_t>(warp)) * kWords;

    const int i_base = (lane * 8 * bits + bits - 16) >> 5;
    int wi[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int idx = i_base + m;
        if (idx < 0) idx += kWords;
        if (idx >= kWords) idx -= kWords;
        wi[m] = idx;
    }

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;
    auto fetch = [&](int kt, uint2& v) {
        if (lane < kVec2) {
            v = w18_ld_u2_nt(base + static_cast<std::size_t>(kt) * stride + 2 * lane);
        } else {
            v = make_uint2(0u, 0u);
        }
    };
    auto stage = [&](int kt, const __half2 (&f)[4]) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 hv = f[j >> 1];
            sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                (j & 1) ? __high2half(hv) : __low2half(hv);
        }
        __syncwarp();
        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
    };

    uint2 P[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kk = std::min(d, std::max(0, kt_end - 1));
        fetch(kk, P[d]);
    }
    int kb = 0;
    for (; kb + D <= kt_end; kb += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int kt = kb + d;
            if (lane < kVec2) reinterpret_cast<uint2*>(&sT[warp][0])[lane] = P[d];
            __syncwarp();
            uint2 Pn;
            fetch(std::min(kb + D + d, kt_end - 1), Pn);
            std::uint32_t w[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) w[m] = sT[warp][wi[m]];
            __half2 f[4];
            exl3::lane_frags_from_words<bits>(w, lane, f);
            stage(kt, f);
            P[d] = Pn;
        }
    }
    for (int kt = kb; kt < kt_end; ++kt) {
        uint2 Pv;
        fetch(kt, Pv);
        if (lane < kVec2) reinterpret_cast<uint2*>(&sT[warp][0])[lane] = Pv;
        __syncwarp();
        std::uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) w[m] = sT[warp][wi[m]];
        __half2 f[4];
        exl3::lane_frags_from_words<bits>(w, lane, f);
        stage(kt, f);
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (!head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                           static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
        }
    }
}

// QWR_W18_HEAD=4 (default OFF): direct-register WMMA-fragment verify head for the 6-bit 381 MB
// head. Same non-temporal D=4 aligned-u2 loads, same dword_field_words/frags decode, same kt
// order and same mma_f32 accumulation as gemm_prefill_rail_u2_kernel, but the decoded half2
// fragments are transposed into the wave32 WMMA A lane layout with 16 register shuffles instead
// of sB LDS scatter + syncwarp + ldmatrix. Only sY remains in LDS. Lanes 16..31 mirror 0..15 as
// the A fragment contract requires, so every fa.x[k] equals the old sB[col=lane%16][k] entry.
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_w18_direct_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    static_assert(bits == 6, "W18 direct head: 6-bit head only");
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;

    constexpr int D               = 4;
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t ntiles     = n >> 4;
    const std::size_t stride      = static_cast<std::size_t>(ntiles) * kWords;
    const std::uint32_t* base =
        reinterpret_cast<const std::uint32_t*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + static_cast<std::size_t>(warp)) * kWords;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;

    auto load_u2 = [&](const u32* t, uint2& av, uint2& bv) {
        const auto* qp = reinterpret_cast<const std::uint64_t*>(t + p);
        const auto* qq = reinterpret_cast<const std::uint64_t*>(t + q);
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
        const std::uint64_t va = __builtin_nontemporal_load(qp);
        const std::uint64_t vb = __builtin_nontemporal_load(qq);
#else
        const std::uint64_t va = *qp, vb = *qq;
#endif
#else
        const std::uint64_t va = *qp, vb = *qq;
#endif
        av = make_uint2(static_cast<u32>(va), static_cast<u32>(va >> 32));
        bv = make_uint2(static_cast<u32>(vb), static_cast<u32>(vb >> 32));
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;
    const int c      = lane & 15;
    const int g      = c & 7;
    const bool hi    = c >= 8;
    auto stage = [&](int kt, const __half2 (&f)[4]) {
        wmma::FragmentAB<_Float16> fa;
        const u32 f0 = exl3::h2_bits(f[0]);
        const u32 f1 = exl3::h2_bits(f[1]);
        const u32 f2 = exl3::h2_bits(f[2]);
        const u32 f3 = exl3::h2_bits(f[3]);
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int src = 4 * g + a;
            const u32 s0 = __shfl_sync(0xffffffffull, f0, src);
            const u32 s1 = __shfl_sync(0xffffffffull, f1, src);
            const u32 s2 = __shfl_sync(0xffffffffull, f2, src);
            const u32 s3 = __shfl_sync(0xffffffffull, f3, src);
            const u32 lo = hi ? s2 : s0;
            const u32 up = hi ? s3 : s1;
            *reinterpret_cast<u32*>(&fa.x[2 * a])     = lo;
            *reinterpret_cast<u32*>(&fa.x[2 * a + 8]) = up;
        }
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
    };

    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kk = std::min(d, std::max(0, kt_end - 1));
        load_u2(base + static_cast<std::size_t>(kk) * stride, A[d], B[d]);
    }
    int kb = 0;
    for (; kb + D <= kt_end; kb += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 f[4];
            frags(A[d], B[d], f);
            const int nk = std::min(kb + D + d, kt_end - 1);
            load_u2(base + static_cast<std::size_t>(nk) * stride, A[d], B[d]);
            stage(kb + d, f);
        }
    }
    for (int kt = kb; kt < kt_end; ++kt) {
        uint2 av, bv;
        load_u2(base + static_cast<std::size_t>(kt) * stride, av, bv);
        __half2 f[4];
        frags(av, bv, f);
        stage(kt, f);
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (!head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                           static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
        }
    }
}

// QWR_SUP6_GR_WIDE=1 (default OFF): 2-warp/CTA (32 cols/block) variant of gemv_rows_kernel for
// exl3_dense_gemv (all 160 GR GEMVs = 240 MB/rd), doubling CTA count from 128 -> 256 (4+ CTAs/CU).
template <int bits, int Tokens>
__global__ __launch_bounds__(64) void gemv_rows_w2_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t kt_per_slice) {
    static_assert(bits >= 5 && Tokens >= 1 && Tokens <= 8);
    constexpr int kWords = 8 * bits;
    constexpr int D      = 2;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * 2 + warp;
    if (ntile * 16 >= n) return;
    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * Tokens * n;
    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const __half* xh = reinterpret_cast<const __half*>(xr);
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = xh + static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa   = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb   = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    const u32* tbase              = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail  = kt_end - kt_begin;
    const u32* last  = tile0 + static_cast<std::size_t>(avail - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;
    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = *reinterpret_cast<const uint2*>(t + p);
        bv = *reinterpret_cast<const uint2*>(t + q);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };
    const u32* tp = tile0;
    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int kt = kt_begin;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(kt + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; kt < kt_end; ++kt) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(kt, f);
        tp += tile_stride;
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;
    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// ------------------------------ ORDER III ATOMIC: SUP2 dense uint4 staged reader (QWR_SUP2_DENSE_UINT4)
// The Citadel-I MoE breakthrough (exl3_moe.cu up_oneshot_decode_kernel: scattered 4 B lane field
// reads replaced by 16 B/lane coalesced loads into a double-buffered LDS stage, -0.98 ms/rd) ported
// to the 40-layer dense EXL3 GEMV.
//
// Why it transfers even though the dense trellis is canonical [kt][nt][words] instead of strip-v1:
// the two 16-column warp tiles of one CTA are *adjacent* in the canonical layout (tile index
// kt * ntiles + nt, and nt runs 2 * blockIdx.x, 2 * blockIdx.x + 1), so one kt of this CTA is
// 2 * (8 * bits) u32 words = 384 B (6-bit) .. 1024 B (8-bit) of contiguous memory. A chunk of
// kSup2ChunkKt kt tiles is kSup2ChunkKt such runs, and the CTA copies them with uint4 (16 B per
// lane, consecutive lanes -> consecutive 16 B) into LDS while it decodes the previous chunk.
//
// Per lane per kt the reader drops from 2 scalar loads (bits <= 4) or 2 aligned dwordx2 (bits 5..8)
// to 1/4 of a uint4 on average (chunk of 4 kt over 64 threads), i.e. ~8x fewer LSU issue slots and
// 4x the bytes per request, which is what the dense projections are limited by: they are 82% of the
// bytes/token (2.588 GiB dense vs 0.317 GiB of active experts, reports/w7/q2.md) and read at
// ~342 GiB/s against a 624 GiB/s part.
//
// Bit-exactness: the decode (lane_frags_pair for bits <= 4, the p/q dword window for bits 5..8), the
// folded H128 rotate expression, the kt-ascending four-fdot2-per-tile order, the DPP xor 1 / xor 2
// quad tree and the [slice][token][n] partial plane are byte-for-byte the deployed gemv_sup_kernel /
// gemv_kernel arithmetic; only the address the field words come from changes (LDS instead of DRAM,
// same words). LDS is 2 * 4 * 2 * (8 * bits) u32 = 6 KiB at 8-bit plus Tokens x 512 B of activations,
// so 4 CTAs/CU still fit, and the geometry (32 columns, 16-k-tile slice, same grid) is unchanged.
constexpr int kSup2ChunkKt = 4;
constexpr int kSup2Warps   = 2;   // keeps the 640-CTA / 32-column slicing QWR_SUP_DENSE won -0.65 ms with
constexpr int kSup2Threads = kSup2Warps * 32;

bool sup2_dense_uint4_enabled() {
    static const bool env = [] {
        const char* v = std::getenv("QWR_SUP2_DENSE_UINT4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env || g_sup2_dense_force;
}

template <int bits, int Tokens>
__global__ __launch_bounds__(kSup2Threads) void gemv_sup2_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ suh,
    const std::uint16_t* __restrict__ trellis, float* __restrict__ part, std::int32_t k,
    std::int32_t n, std::int32_t kt_per_slice) {
    static_assert(Tokens >= 2 && Tokens <= 4, "SUP2 dense: rows 2..4");
    constexpr int kWords = 8 * bits;                   // u32 words of one 16 x 16 tile
    constexpr int kSpan  = kSup2Warps * kWords;        // the CTA's tile pair, one kt (contiguous)
    constexpr int kVecKt = kSpan / 4;                  // uint4 per kt of the chunk
    static_assert((kSpan % 4) == 0, "SUP2 dense: tile pair must be uint4 aligned");
    __shared__ std::uint32_t s_xu[Tokens][kSupSliceU32];
    __shared__ std::uint32_t s_w[2][kSup2ChunkKt * kSpan];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int tid   = static_cast<int>(threadIdx.x);
    const int ntile = static_cast<int>(blockIdx.x) * kSup2Warps + warp;
    const int g     = lane >> 2;
    const int a     = lane & 3;
    const int ntiles    = n >> 4;
    const int slice     = static_cast<int>(blockIdx.y);
    float* part_slice   = part + static_cast<std::size_t>(slice) * Tokens * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    const int avail    = kt_end - kt_begin;
    if (avail <= 0) return;
    const int nchunk = (avail * 16 + kSupChunkHalves - 1) / kSupChunkHalves;
    // Same sizing contract as gemv_sup_kernel: the host gate keeps a slice at two 128-wide chunks.
    if (nchunk > kSup2Warps) return;

    // Staged fetch: run ktl of the chunk is 2 * kWords words at tile (kt0 + ktl, ntile0), i.e.
    // kVecKt consecutive uint4. Consecutive `i` -> consecutive 16 B, so each warp instruction is a
    // coalesced sweep of the 384..1024 B tile pair.
    const u32* tbase            = reinterpret_cast<const u32*>(trellis);
    const std::size_t u4_stride = static_cast<std::size_t>(ntiles) * (kWords / 4);
    const uint4* gbase = reinterpret_cast<const uint4*>(tbase) +
                         static_cast<std::size_t>(blockIdx.x) * kVecKt;
    auto fetch = [&](int buf, int kt0, int rem) {
        uint4* sb      = reinterpret_cast<uint4*>(&s_w[buf][0]);
        const int kv   = rem * kVecKt;
        for (int i = tid; i < kv; i += kSup2Threads) {
            const int ktl = i / kVecKt;
            sb[i] = gbase[static_cast<std::size_t>(kt0 + ktl) * u4_stride + (i - ktl * kVecKt)];
        }
    };

    // Chunk 0 is issued before the rotate so its DRAM latency overlaps the H128 math.
    const int first = std::min(kSup2ChunkKt, avail);
    fetch(0, kt_begin, first);

    // rot_rows, folded -- identical expression, H128 and f16 rounding to gemv_sup_kernel.
    for (int c = warp; c < nchunk; c += kSup2Warps) {
        const int kbase = kt_begin * 16 + c * kSupChunkHalves;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const Bf16* src  = x + static_cast<std::size_t>(t) * k + kbase;
            const __half* su = suh + kbase;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[i]          = bf16_to_float_d(src[idx]) * __half2float(su[idx]);
            }
            exl3::had128_wave_scaled(v, lane);
            auto* p = reinterpret_cast<std::uint32_t*>(&s_xu[t][c * (kSupChunkHalves / 2)]) + lane * 2;
            p[0] = sup_pack2(h_bits(__float2half_rn(v[0])), h_bits(__float2half_rn(v[1])));
            p[1] = sup_pack2(h_bits(__float2half_rn(v[2])), h_bits(__float2half_rn(v[3])));
        }
    }
    __syncthreads();

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    // gemv_sup_kernel's dot, activation pair from the staged LDS halves.
    auto dot = [&](int ktl, const __half2 (&f)[4]) {
        const int off = ktl * 8 + a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::uint32_t* xp = &s_xu[t][off];
            const __half2 xa = *reinterpret_cast<const __half2*>(xp);
            const __half2 xb = *reinterpret_cast<const __half2*>(xp + 4);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    int i0 = 0, i1 = 0, sh = 0, p = 0, q = 0, qsh = 0;
    bool odd = false;
    if constexpr (bits <= 4) {
        exl3::lane_field_geom<bits>(lane, i0, i1, sh);
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        p = r0 & ~1;
        if (p < 0) p += kWords;
        q = p + 2;
        if (q >= kWords) q -= kWords;
        odd = (r0 & 1) != 0;
        qsh = 80 - o0 - 7 * bits;
    }

    // Decode one staged chunk out of LDS. `base0` is the chunk's offset inside the k slice (drives
    // the activation half2 address), so the kt-ascending accumulation order is the slice-wide one.
    auto decode = [&](int buf, int base0, int rem) {
        const std::uint32_t* wt = &s_w[buf][warp * kWords];
#pragma unroll
        for (int j = 0; j < kSup2ChunkKt; ++j) {
            if (j >= rem) break;  // only the slice's last chunk can be short
            const std::uint32_t* t = wt + j * kSpan;
            __half2 f[4];
            if constexpr (bits <= 4) {
                exl3::lane_frags_pair<bits>(t[i0], t[i1], sh, f);
            } else {
                const uint2 av = *reinterpret_cast<const uint2*>(t + p);
                const uint2 bv = *reinterpret_cast<const uint2*>(t + q);
                const u32 w0 = odd ? av.y : av.x;
                const u32 w1 = odd ? bv.x : av.y;
                const u32 w2 = odd ? bv.y : bv.x;
                u32 fw[3];
                dword_field_words(w0, w1, w2, qsh, fw);
                dword_field_frags<bits>(fw, f);
            }
            dot(base0 + j, f);
        }
    };

    int kt0 = kt_begin;
    int rem = first;
    int buf = 0;
    for (;;) {
        const int nxt   = kt0 + rem;
        const bool more = nxt < kt_end;
        if (more) fetch(buf ^ 1, nxt, std::min(kSup2ChunkKt, kt_end - nxt));
        decode(buf, kt0 - kt_begin, rem);
        if (!more) break;
        __syncthreads();
        buf ^= 1;
        kt0 = nxt;
        rem = std::min(kSup2ChunkKt, kt_end - nxt);
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a != 0) return;

    const int col = ntile * 16 + g;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float* dst = part_slice + static_cast<std::size_t>(t) * n + col;
        dst[0]     = acc[t][0];
        dst[8]     = acc[t][1];
    }
}

// A5 P1: depth-4 prefetch over the unchanged legacy decode. Selected only for grids with <= 128
// CTAs, where the extra VGPRs cannot cost an occupancy tier (these kernels run 1-2 warps/SIMD).
template <int bits, bool advance>
__global__ __launch_bounds__(kGemvWarps * 32) void gemv_deep_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    float* __restrict__ part, std::int32_t k, std::int32_t n, std::int32_t kt_per_slice) {
    constexpr int kWords = 8 * bits;
    constexpr int D      = 4;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int ntile = static_cast<int>(blockIdx.x) * kGemvWarps + warp;
    if (ntile * 16 >= n) return;

    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    float* part_slice  = part + static_cast<std::size_t>(slice) * n;

    const int kt_total = k >> 4;
    const int kt_begin = slice * kt_per_slice;
    const int kt_end   = std::min(kt_total, kt_begin + kt_per_slice);
    if (kt_begin >= kt_end) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const __half* xrow = reinterpret_cast<const __half*>(xr) + kt * 16 + 2 * a;
        const __half2 xa   = *reinterpret_cast<const __half2*>(xrow);
        const __half2 xb   = *reinterpret_cast<const __half2*>(xrow + 8);
        acc0 = __builtin_amdgcn_fdot2(f[0], xa, acc0, false);
        acc0 = __builtin_amdgcn_fdot2(f[1], xb, acc0, false);
        acc1 = __builtin_amdgcn_fdot2(f[2], xa, acc1, false);
        acc1 = __builtin_amdgcn_fdot2(f[3], xb, acc1, false);
    };

    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 =
        tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const int avail = kt_end - kt_begin;

    // Split load/decode: the four wrapped word indices and the shift are lane constants.
    int wi[4], o0;
    exl3::lane_window<bits>(lane, wi, o0);
    uint4 c[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kd = d < avail ? d : avail - 1;
        c[d]         = exl3::lane_words(tile0 + static_cast<std::size_t>(kd) * tile_stride, wi);
    }
    int kt = kt_begin;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            // tile0 stays at the slice origin, so the refill index must carry the tiles this CTA
            // already consumed. The clamp still lands the last window on the last tile of the
            // slice, and the dot order is unchanged. (The old non-advance form dropped
            // kt - kt_begin and re-read tiles from the start of the slice after the first D.)
            (void)advance;
            const int pd = (kt - kt_begin) + std::min(D + d, lim);
            const uint4 nxt = exl3::lane_words(
                tile0 + static_cast<std::size_t>(pd) * tile_stride, wi);
            __half2 f[4];
            exl3::lane_frags_from4<bits>(c[d], o0, f);
            dot(kt + d, f);
            c[d] = nxt;
        }
    }
    for (; kt < kt_end; ++kt) {
        const uint4 v =
            exl3::lane_words(tile0 + static_cast<std::size_t>(kt - kt_begin) * tile_stride, wi);
        __half2 f[4];
        exl3::lane_frags_from4<bits>(v, o0, f);
        dot(kt, f);
    }

    acc0 += dpp_xor1(acc0);
    acc0 += dpp_xor2(acc0);
    acc1 += dpp_xor1(acc1);
    acc1 += dpp_xor2(acc1);
    if (a != 0) return;

    const int col = ntile * 16 + g;
    part_slice[col]     = acc0;
    part_slice[col + 8] = acc1;
}

// ----------------------------------------------------------------------------- output transform
// y = epilogue( H128(sum_slice part) * svh ), one wave per (token, 128-column chunk).
__global__ void __launch_bounds__(32) out_had_kernel(const float* __restrict__ part,
                                                     const __half* __restrict__ svh,
                                                     std::int32_t n, std::int32_t tokens,
                                                     std::int32_t slices,
                                                     LinearEpilogueParams ep,
                                                     Exl3HeadChunk* __restrict__ head_chunks) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x) * 128;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Same slice order as before (the partials are summed s = 0 .. slices-1 in order, which is what
    // makes the k split reproducible); the unroll only lets four slice loads be in flight at once so
    // a 32-slice reduce (GR down) does not become a chain of dependent 200-cycle L2 round trips.
#pragma unroll 4
    for (int s = 0; s < slices; ++s) {
        const float* p =
            part + (static_cast<std::size_t>(s) * tokens + row) * n + chunk + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += p[i];
    }
    exl3::had128_wave_scaled(v, lane);
    const __half* sv = svh + chunk;
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
    if (head_epilogue(ep, head_chunks, row, static_cast<std::int32_t>(blockIdx.x),
                      static_cast<std::int32_t>(gridDim.x), chunk, y, n)) {
        return;
    }
    for (int i = 0; i < 4; ++i) epi_store(ep, n, chunk + lane * 4 + i, row, y[i]);
}

// ------------------------------------------------------------------ shared-expert T=1 fusion
// QWR_SHEXP_BW: the dense shared-expert chain of one decode row becomes three launches here plus
// the combine tail in exl3_moe.cu. The rotate, dot products, H128/SwiGLU/BF16 round trip are the
// exact expressions of rot_rows_kernel / gemv_kernel / out_had_kernel / dflash_swiglu / the down
// rot_rows; the k reduction is fanned out (32 gate/up slices, 8 down slices) so the 2.36 MB
// 6-bit stream is covered by ~1k warps with the whole slice loaded before the first dot.
//
// Launch 1 also runs the shared-expert gate dot (gr_gate_f32's kernel) as its extra grid slice.
__global__ __launch_bounds__(32) void shared_t1_rot_gate_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ gate_suh,
    const __half* __restrict__ up_suh, const float* __restrict__ gate_w,
    std::uint16_t* __restrict__ xr_gate, std::uint16_t* __restrict__ xr_up,
    float* __restrict__ gate_logit) {
    // Only the y == 2, x == 0 block uses this; the staging is what gr_gate_f32_kernel reads.
    __shared__ hip_bfloat16 sxn[dims::kHidden];
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (blockIdx.y == 2) {
        if (blockIdx.x != 0) return;
        for (int i = lane; i < dims::kHidden; i += 32) sxn[i] = x[i];
        __syncthreads();
        float acc = 0.0f;
        for (int i = lane; i < dims::kHidden; i += 32) {
            acc = fmaf(bf16_to_float_d(sxn[i]), gate_w[i], acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
        if (lane == 0) gate_logit[0] = acc;
        return;
    }
    const bool gate   = blockIdx.y == 0;
    std::uint16_t* dst = (gate ? xr_gate : xr_up) + chunk;
    const Bf16* src    = x + chunk;
    const __half* su   = (gate ? gate_suh : up_suh) + chunk;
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

// QWR_SHEXP_BW split-K geometry. The shared expert streams 2.36 MB of 6-bit trellis per layer;
// at T=1 the dense GEMV leaves too few waves to cover that stream (A8: ~55 GB/s). Four 16-k
// tiles per CTA and a deep k split put ~1k warps on gate+up and ~1k on down, with all of a
// warp's trellis words issued before the first fdot2 (batched vmcnt / load latency hiding).
constexpr int kShexpUpSlices = 32;  // 128 k tiles / 4
constexpr int kShexpUpKt     = 4;
constexpr int kShexpDnSlices = 8;   // 32 k tiles / 4
constexpr int kShexpDnKt     = 4;
static_assert(dims::kHidden / 16 == kShexpUpSlices * kShexpUpKt,
              "shared gate/up split assumes kHidden = 2048");
static_assert(dims::kSharedInter / 16 == kShexpDnSlices * kShexpDnKt,
              "shared down split assumes kSharedInter = 512");

// Launch 2: gate+up split-K GEMV with the last-arriving CTA doing the output transform. Grid
// (128-column tiles, 32 k slices), 8 warps per CTA, one 16-column tile per warp; the per-warp
// tile assignment and fdot2 chain are the dense GEMV's, only the k grouping changes (32 slices of
// 4 k tiles instead of 8 slices of 16). The winner pre-reduces the 32 slice planes with all eight
// warps, then warp 0 runs H128 / svh / the BF16 SwiGLU round trip / the down-input rotate.
template <int bits>
__global__ __launch_bounds__(256) void shared_t1_gate_up_kernel(
    const std::uint16_t* __restrict__ xr_gate, const std::uint16_t* __restrict__ xr_up,
    const Exl3Weight gate, const Exl3Weight up, float* __restrict__ part,
    std::uint32_t* __restrict__ ctr, std::uint16_t* __restrict__ act,
    const __half* __restrict__ down_suh, std::uint16_t* __restrict__ xr_down) {
    __shared__ std::int32_t sWin;
    __shared__ float sRed[2][8][128];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int ntile = (chunk >> 4) + warp;
    const int g     = lane >> 2;
    const int a     = lane & 3;
    const int n     = gate.n;
    const int ntiles = n >> 4;
    const int slice  = static_cast<int>(blockIdx.y);
    const int kt_begin = slice * kShexpUpKt;

    float acc_g[2] = {0.0f, 0.0f};
    float acc_u[2] = {0.0f, 0.0f};

    const u32* tg = reinterpret_cast<const u32*>(gate.trellis);
    const u32* tu = reinterpret_cast<const u32*>(up.trellis);
    auto tile_at = [&](const u32* base, int kt) {
        return base + (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
    };
    const __half* xg = reinterpret_cast<const __half*>(xr_gate);
    const __half* xu = reinterpret_cast<const __half*>(xr_up);

    // All 8 tile windows (4 k steps x gate/up) are loaded before the first dot so the trellis
    // stream has the whole slice in flight; the accumulation order is still kt ascending.
    u32 wg[kShexpUpKt][4], wu[kShexpUpKt][4];
#pragma unroll
    for (int j = 0; j < kShexpUpKt; ++j) {
        exl3::lane_words<bits>(tile_at(tg, kt_begin + j), lane, wg[j]);
        exl3::lane_words<bits>(tile_at(tu, kt_begin + j), lane, wu[j]);
    }
    auto accum = [&](int kt, const u32 (&wg_)[4], const u32 (&wu_)[4]) {
        __half2 fg[4], fu[4];
        exl3::lane_frags_from_words<bits>(wg_, lane, fg);
        exl3::lane_frags_from_words<bits>(wu_, lane, fu);
        const int kbase  = kt * 16 + 2 * a;
        const __half2 ga = *reinterpret_cast<const __half2*>(xg + kbase);
        const __half2 gb = *reinterpret_cast<const __half2*>(xg + kbase + 8);
        const __half2 ua = *reinterpret_cast<const __half2*>(xu + kbase);
        const __half2 ub = *reinterpret_cast<const __half2*>(xu + kbase + 8);
        acc_g[0]         = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[0], false);
        acc_g[0]         = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[0], false);
        acc_g[1]         = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[1], false);
        acc_g[1]         = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[1], false);
        acc_u[0]         = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[0], false);
        acc_u[0]         = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[0], false);
        acc_u[1]         = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[1], false);
        acc_u[1]         = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[1], false);
    };
#pragma unroll
    for (int j = 0; j < kShexpUpKt; ++j) accum(kt_begin + j, wg[j], wu[j]);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc_g[i] += __shfl_xor(acc_g[i], 1);
        acc_g[i] += __shfl_xor(acc_g[i], 2);
        acc_u[i] += __shfl_xor(acc_u[i], 1);
        acc_u[i] += __shfl_xor(acc_u[i], 2);
    }
    if (a == 0) {
        const std::size_t plane = static_cast<std::size_t>(kShexpUpSlices) * n;
        float* pg = part + static_cast<std::size_t>(slice) * n + ntile * 16 + g;
        pg[0]     = acc_g[0];
        pg[8]     = acc_g[1];
        float* pu = pg + plane;
        pu[0]     = acc_u[0];
        pu[8]     = acc_u[1];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr unsigned kLast = static_cast<unsigned>(kShexpUpSlices) - 1u;
        sWin = atomicInc(ctr + blockIdx.x, kLast) == kLast ? 1 : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin) return;

    // Slice-plane pre-reduce with all eight warps (four planes each, ascending), then warp 0
    // folds the eight group sums and runs out_had + swiglu + rot_rows(down).
    float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::size_t plane = static_cast<std::size_t>(kShexpUpSlices) * n;
#pragma unroll
    for (int j = 0; j < kShexpUpSlices / 8; ++j) {
        const std::size_t s = static_cast<std::size_t>(warp + j * 8);
        const float* pg     = part + s * n + chunk + lane * 4;
        const float* pu     = pg + plane;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += pg[i];
            vu[i] += pu[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sRed[0][warp][lane * 4 + i] = vg[i];
        sRed[1][warp][lane * 4 + i] = vu[i];
    }
    __syncthreads();
    if (warp != 0) return;
    vg[0] = vg[1] = vg[2] = vg[3] = 0.0f;
    vu[0] = vu[1] = vu[2] = vu[3] = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] += sRed[0][w][lane * 4 + i];
            vu[i] += sRed[1][w][lane * 4 + i];
        }
    }
    exl3::had128_wave_scaled(vg, lane);
    exl3::had128_wave_scaled(vu, lane);
    const __half* svg = gate.svh + chunk;
    const __half* svu = up.svh + chunk;
    const __half* sud = down_suh + chunk;
    float vr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c    = lane * 4 + i;
        const float gv = vg[i] * __half2float(svg[c]);
        const float uv = vu[i] * __half2float(svu[c]);
        // out_had(StoreBf16) stores bf16(gv)/bf16(uv); swiglu_kernel then reads them back.
        const float gb = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(gv)));
        const float ub = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(uv)));
        const std::uint16_t ab = bf16_bits_of(gb / (1.0f + __expf(-gb)) * ub);
        act[chunk + c]         = ab;
        vr[i] = bf16_to_float_d(bf16_dev_from_bits(ab)) * __half2float(sud[c]);
    }
    exl3::had128_wave_scaled(vr, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) xr_down[chunk + lane * 4 + i] = h_bits(__float2half_rn(vr[i]));
}

// Launch 3: down GEMV. Grid (16 128-column tiles, 8 k slices), the same 4-k-tile split and
// batched trellis loads. The combine kernel consumes the [slices][n] FP32 partials.
template <int bits>
__global__ __launch_bounds__(256) void shared_t1_down_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Weight down, float* __restrict__ part) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    const int ntile = (chunk >> 4) + warp;
    const int g     = lane >> 2;
    const int a     = lane & 3;
    const int n     = down.n;
    const int ntiles = n >> 4;
    const int slice  = static_cast<int>(blockIdx.y);
    const int kt_begin = slice * kShexpDnKt;

    float acc[2] = {0.0f, 0.0f};
    const u32* td = reinterpret_cast<const u32*>(down.trellis);
    const __half* xd = reinterpret_cast<const __half*>(xr);
    u32 w[kShexpDnKt][4];
#pragma unroll
    for (int j = 0; j < kShexpDnKt; ++j) {
        const u32* tile =
            td + (static_cast<std::size_t>(kt_begin + j) * ntiles + ntile) * (8 * bits);
        exl3::lane_words<bits>(tile, lane, w[j]);
    }
    auto accum = [&](int kt, const u32 (&w_)[4]) {
        __half2 f[4];
        exl3::lane_frags_from_words<bits>(w_, lane, f);
        const int kbase  = kt * 16 + 2 * a;
        const __half2 xa = *reinterpret_cast<const __half2*>(xd + kbase);
        const __half2 xb = *reinterpret_cast<const __half2*>(xd + kbase + 8);
        acc[0] = __builtin_amdgcn_fdot2(f[0], xa, acc[0], false);
        acc[0] = __builtin_amdgcn_fdot2(f[1], xb, acc[0], false);
        acc[1] = __builtin_amdgcn_fdot2(f[2], xa, acc[1], false);
        acc[1] = __builtin_amdgcn_fdot2(f[3], xb, acc[1], false);
    };
#pragma unroll
    for (int j = 0; j < kShexpDnKt; ++j) accum(kt_begin + j, w[j]);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc[i] += __shfl_xor(acc[i], 1);
        acc[i] += __shfl_xor(acc[i], 2);
    }
    if (a == 0) {
        float* dst = part + static_cast<std::size_t>(slice) * n + ntile * 16 + g;
        dst[0]     = acc[0];
        dst[8]     = acc[1];
    }
}

// ------------------------------------------------------------ shared-expert T=2..4 fusion
// QWR_SHEXP_BW_TN=1 (default OFF): eliminates the 9..11 tiny serial launches per layer on verify
// steps (T = 2..4) where 44/60 CUs sit idle on n = 512. Streams the 2.36 MB 6-bit shared-expert
// trellis ONCE across all T tokens with 32/8 split-K slices (128 CTAs = 1024 warps), fuses
// out_had + BF16 SwiGLU + down_rot in the last-arriving CTA, and hands [8][T][kHidden] partials
// directly to combine_shared_kernel (using w.shared_down_w.svh).
template <int TN>
__global__ __launch_bounds__(32) void shared_tn_rot_gate_kernel(
    const Bf16* __restrict__ x, const __half* __restrict__ gate_suh,
    const __half* __restrict__ up_suh, const float* __restrict__ gate_w,
    std::uint16_t* __restrict__ xr_gate, std::uint16_t* __restrict__ xr_up,
    float* __restrict__ gate_logit) {
    static_assert(TN >= 2 && TN <= 4);
    const int lane  = static_cast<int>(threadIdx.x);
    const int chunk = static_cast<int>(blockIdx.x) * 128;
    if (blockIdx.y == 2) {
        if (blockIdx.x != 0) return;
        float acc[TN];
#pragma unroll
        for (int t = 0; t < TN; ++t) acc[t] = 0.0f;
        for (int i = lane; i < dims::kHidden; i += 32) {
            const float gw = gate_w[i];
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                acc[t] = fmaf(bf16_to_float_d(x[static_cast<std::size_t>(t) * dims::kHidden + i]),
                              gw, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor(acc[t], o);
            if (lane == 0) gate_logit[t] = acc[t];
        }
        return;
    }
    const bool gate  = blockIdx.y == 0;
    const __half* su = (gate ? gate_suh : up_suh) + chunk;
    float s_su[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s_su[i] = __half2float(su[lane * 4 + i]);
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        std::uint16_t* dst =
            (gate ? xr_gate : xr_up) + static_cast<std::size_t>(t) * dims::kHidden + chunk;
        const Bf16* src = x + static_cast<std::size_t>(t) * dims::kHidden + chunk;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = bf16_to_float_d(src[lane * 4 + i]) * s_su[i];
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = h_bits(__float2half_rn(v[i]));
    }
}

template <int bits, int TN>
__global__ __launch_bounds__(256) void shared_tn_gate_up_kernel(
    const std::uint16_t* __restrict__ xr_gate, const std::uint16_t* __restrict__ xr_up,
    const Exl3Weight gate, const Exl3Weight up, float* __restrict__ part,
    std::uint32_t* __restrict__ ctr, std::uint16_t* __restrict__ act,
    const __half* __restrict__ down_suh, std::uint16_t* __restrict__ xr_down) {
    static_assert(TN >= 2 && TN <= 4);
    __shared__ std::int32_t sWin;
    __shared__ float sRed[2][8][128];
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int chunk    = static_cast<int>(blockIdx.x) * 128;
    const int ntile    = (chunk >> 4) + warp;
    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int n        = gate.n;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    const int kt_begin = slice * kShexpUpKt;

    float acc_g[TN][2];
    float acc_u[TN][2];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        acc_g[t][0] = acc_g[t][1] = 0.0f;
        acc_u[t][0] = acc_u[t][1] = 0.0f;
    }

    const u32* tg = reinterpret_cast<const u32*>(gate.trellis);
    const u32* tu = reinterpret_cast<const u32*>(up.trellis);
    auto tile_at  = [&](const u32* base, int kt) {
        return base + (static_cast<std::size_t>(kt) * ntiles + ntile) * (8 * bits);
    };
    const __half* xg = reinterpret_cast<const __half*>(xr_gate);
    const __half* xu = reinterpret_cast<const __half*>(xr_up);

    u32 wg[kShexpUpKt][4], wu[kShexpUpKt][4];
#pragma unroll
    for (int j = 0; j < kShexpUpKt; ++j) {
        exl3::lane_words<bits>(tile_at(tg, kt_begin + j), lane, wg[j]);
        exl3::lane_words<bits>(tile_at(tu, kt_begin + j), lane, wu[j]);
    }
    auto accum = [&](int kt, const u32 (&wg_)[4], const u32 (&wu_)[4]) {
        __half2 fg[4], fu[4];
        exl3::lane_frags_from_words<bits>(wg_, lane, fg);
        exl3::lane_frags_from_words<bits>(wu_, lane, fu);
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * dims::kHidden + kbase;
            const __half2 ga      = *reinterpret_cast<const __half2*>(xg + off);
            const __half2 gb      = *reinterpret_cast<const __half2*>(xg + off + 8);
            const __half2 ua      = *reinterpret_cast<const __half2*>(xu + off);
            const __half2 ub      = *reinterpret_cast<const __half2*>(xu + off + 8);
            acc_g[t][0] = __builtin_amdgcn_fdot2(fg[0], ga, acc_g[t][0], false);
            acc_g[t][0] = __builtin_amdgcn_fdot2(fg[1], gb, acc_g[t][0], false);
            acc_g[t][1] = __builtin_amdgcn_fdot2(fg[2], ga, acc_g[t][1], false);
            acc_g[t][1] = __builtin_amdgcn_fdot2(fg[3], gb, acc_g[t][1], false);
            acc_u[t][0] = __builtin_amdgcn_fdot2(fu[0], ua, acc_u[t][0], false);
            acc_u[t][0] = __builtin_amdgcn_fdot2(fu[1], ub, acc_u[t][0], false);
            acc_u[t][1] = __builtin_amdgcn_fdot2(fu[2], ua, acc_u[t][1], false);
            acc_u[t][1] = __builtin_amdgcn_fdot2(fu[3], ub, acc_u[t][1], false);
        }
    };
#pragma unroll
    for (int j = 0; j < kShexpUpKt; ++j) accum(kt_begin + j, wg[j], wu[j]);

#pragma unroll
    for (int t = 0; t < TN; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            acc_g[t][i] += dpp_xor1(acc_g[t][i]);
            acc_g[t][i] += dpp_xor2(acc_g[t][i]);
            acc_u[t][i] += dpp_xor1(acc_u[t][i]);
            acc_u[t][i] += dpp_xor2(acc_u[t][i]);
        }
    }
    const std::size_t plane = static_cast<std::size_t>(kShexpUpSlices) * TN * n;
    if (a == 0) {
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            float* pg = part + (static_cast<std::size_t>(slice) * TN + t) * n + ntile * 16 + g;
            pg[0]     = acc_g[t][0];
            pg[8]     = acc_g[t][1];
            float* pu = pg + plane;
            pu[0]     = acc_u[t][0];
            pu[8]     = acc_u[t][1];
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr unsigned kLast = static_cast<unsigned>(kShexpUpSlices) - 1u;
        sWin = atomicInc(ctr + blockIdx.x, kLast) == kLast ? 1 : 0;
    }
    __threadfence();
    __syncthreads();
    if (!sWin) return;

    const __half* svg = gate.svh + chunk;
    const __half* svu = up.svh + chunk;
    const __half* sud = down_suh + chunk;
    for (int t = 0; t < TN; ++t) {
        float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < kShexpUpSlices / 8; ++j) {
            const std::size_t s = static_cast<std::size_t>(warp + j * 8);
            const float* pg     = part + (s * TN + t) * n + chunk + lane * 4;
            const float* pu     = pg + plane;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vg[i] += pg[i];
                vu[i] += pu[i];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sRed[0][warp][lane * 4 + i] = vg[i];
            sRed[1][warp][lane * 4 + i] = vu[i];
        }
        __syncthreads();
        if (warp == 0) {
            vg[0] = vg[1] = vg[2] = vg[3] = 0.0f;
            vu[0] = vu[1] = vu[2] = vu[3] = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] += sRed[0][w][lane * 4 + i];
                    vu[i] += sRed[1][w][lane * 4 + i];
                }
            }
            exl3::had128_wave_scaled(vg, lane);
            exl3::had128_wave_scaled(vu, lane);
            std::uint16_t* act_row = act + static_cast<std::size_t>(t) * n + chunk;
            std::uint16_t* xrd_row = xr_down + static_cast<std::size_t>(t) * n + chunk;
            float vr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c    = lane * 4 + i;
                const float gv = vg[i] * __half2float(svg[c]);
                const float uv = vu[i] * __half2float(svu[c]);
                const float gb = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(gv)));
                const float ub = bf16_to_float_d(bf16_dev_from_bits(bf16_bits_of(uv)));
                const std::uint16_t ab = bf16_bits_of(gb / (1.0f + __expf(-gb)) * ub);
                act_row[c]             = ab;
                vr[i] = bf16_to_float_d(bf16_dev_from_bits(ab)) * __half2float(sud[c]);
            }
            exl3::had128_wave_scaled(vr, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) xrd_row[lane * 4 + i] = h_bits(__float2half_rn(vr[i]));
        }
        __syncthreads();
    }
}

template <int bits, int TN>
__global__ __launch_bounds__(256) void shared_tn_down_kernel(
    const std::uint16_t* __restrict__ xr, const Exl3Weight down, float* __restrict__ part) {
    static_assert(TN >= 2 && TN <= 4);
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int chunk    = static_cast<int>(blockIdx.x) * 128;
    const int ntile    = (chunk >> 4) + warp;
    const int g        = lane >> 2;
    const int a        = lane & 3;
    const int n        = down.n;
    const int ntiles   = n >> 4;
    const int slice    = static_cast<int>(blockIdx.y);
    const int kt_begin = slice * kShexpDnKt;

    float acc[TN][2];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const u32* td    = reinterpret_cast<const u32*>(down.trellis);
    const __half* xd = reinterpret_cast<const __half*>(xr);
    u32 w[kShexpDnKt][4];
#pragma unroll
    for (int j = 0; j < kShexpDnKt; ++j) {
        const u32* tile =
            td + (static_cast<std::size_t>(kt_begin + j) * ntiles + ntile) * (8 * bits);
        exl3::lane_words<bits>(tile, lane, w[j]);
    }
    auto accum = [&](int kt, const u32 (&w_)[4]) {
        __half2 f[4];
        exl3::lane_frags_from_words<bits>(w_, lane, f);
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * dims::kSharedInter + kbase;
            const __half2 xa      = *reinterpret_cast<const __half2*>(xd + off);
            const __half2 xb      = *reinterpret_cast<const __half2*>(xd + off + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };
#pragma unroll
    for (int j = 0; j < kShexpDnKt; ++j) accum(kt_begin + j, w[j]);

#pragma unroll
    for (int t = 0; t < TN; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            acc[t][i] += dpp_xor1(acc[t][i]);
            acc[t][i] += dpp_xor2(acc[t][i]);
        }
    }
    if (a == 0) {
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            float* dst = part + (static_cast<std::size_t>(slice) * TN + t) * n + ntile * 16 + g;
            dst[0]     = acc[t][0];
            dst[8]     = acc[t][1];
        }
    }
}

// ------------------------------------------------------------------------------------ WMMA prefill
// One block: 16 tokens x 128 output columns. Each wave owns one 16x16 tile, decodes it into a
// private LDS tile (the tensor-core B fragment wants [k][n] rows), and accumulates over all k.
// The 128 columns are a whole H128 chunk, so the output transform and the epilogue run in-block.
template <int bits, int CB = 1>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;
    const int ntiles = n >> 4;

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;
    for (int kt = 0; kt < kt_end; ++kt) {
        const u32* tile =
            reinterpret_cast<const u32*>(trellis) +
            (static_cast<std::size_t>(kt) * ntiles + (col0 >> 4) + warp) * (8 * bits);
        __half2 f[4];
        lane_frags<bits, CB>(tile, lane, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // The wave32 WMMA A operand is [n][k] row-major: lane%16 is the n row and the lane
            // holds 16 contiguous k values. D[c_row = B row][c_col = A row].
            const __half2 hv = f[j >> 1];
            sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                (j & 1) ? __high2half(hv) : __low2half(hv);
        }
        __syncwarp();

        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                          static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
    }
}

// ------------------------------------------- W12 RAIL VERHEAD: streaming verify lm_head (T = 2..8)
// QWR_W12_RAIL_VERHEAD (default OFF). The sampled-MTP verify reads the full 248320 x 2048 6-bit
// head (381 MB) at T = 2..4 through gemm_prefill_kernel, and that kernel is a pure latency chain:
// each k step decodes one tile, waits ~600 ns for its 192-byte trellis fetch, does one MMA, and
// repeats 128 times. Measured 3.5-3.6 ms per round = 109 GB/s on a 624 GB/s card, i.e. the grid
// (1940 CTAs x 8 warps) simply never keeps enough bytes in flight, and the same 381 MB stream
// walks the 12-way-set 64 MB Infinity Cache so the 25 MB draft-only shortlist the drafter re-reads
// every round is evicted for free.
//
// This kernel is gemm_prefill_kernel with two changes and no arithmetic change:
//   * the four tile words a lane needs are loaded four k steps ahead into registers (D = 4), so
//     each warp keeps 4 x 16 B x 32 lanes = 2 KiB in flight instead of 512 B;
//   * those loads are non-temporal (evict-first / streaming), which lowers to a sc0 global load
//     on gfx11: the head stream no longer allocates in the Infinity Cache, so the resident
//     shortlist survives the verify.
// The decode is exl3::lane_frags_from_words over the very same four words lane_frags would have
// loaded (lane_states_words == lane_states, pinned by the repack selftest), and the kt order, the
// sB staging, the ldmatrix pair and the mma_f32 order are unchanged, so `logits` is bit-identical
// to the master wmma path.
__device__ __forceinline__ std::uint32_t rail_ld_u32(const std::uint32_t* p) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
    return __builtin_nontemporal_load(p);
#endif
#endif
    return *p;
}

// The four consecutive words lane_states / lane_frags would read, with the cyclic wrap folded in
// (i0 may be -1 and i0 + 3 may pass the tile end, exactly as in lane_states).
template <int bits>
__device__ __forceinline__ void rail_load_tile(const std::uint32_t* __restrict__ tile,
                                               std::int32_t lane, std::uint32_t (&w)[4]) {
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t i          = (lane * 8 * bits + bits - 16) >> 5;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        std::int32_t idx = i + m;
        if (idx < 0) idx += kWords;
        if (idx >= kWords) idx -= kWords;
        w[m] = rail_ld_u32(tile + idx);
    }
}

template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_rail_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;

    constexpr int D        = 4;
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t ntiles     = n >> 4;
    const std::size_t stride      = static_cast<std::size_t>(ntiles) * kWords;
    const std::uint32_t* base =
        reinterpret_cast<const std::uint32_t*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + static_cast<std::size_t>(warp)) * kWords;

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;

    auto stage = [&](int kt, const __half2 (&f)[4]) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 hv = f[j >> 1];
            sB[warp][exl3::tile_col(lane, j)][exl3::tile_row(lane, j)] =
                (j & 1) ? __high2half(hv) : __low2half(hv);
        }
        __syncwarp();

        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sB[warp][0][0]), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
    };

    std::uint32_t W[D][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kk = std::min(d, std::max(0, kt_end - 1));
        rail_load_tile<bits>(base + static_cast<std::size_t>(kk) * stride, lane, W[d]);
    }

    int kb = 0;
    for (; kb + D <= kt_end; kb += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 f[4];
            exl3::lane_frags_from_words<bits>(W[d], lane, f);
            const int nk = std::min(kb + D + d, kt_end - 1);
            rail_load_tile<bits>(base + static_cast<std::size_t>(nk) * stride, lane, W[d]);
            stage(kb + d, f);
        }
    }
    for (int kt = kb; kt < kt_end; ++kt) {  // tail (kt_end % D), no pipelining
        std::uint32_t w[4];
        rail_load_tile<bits>(base + static_cast<std::size_t>(kt) * stride, lane, w);
        __half2 f[4];
        exl3::lane_frags_from_words<bits>(w, lane, f);
        stage(kt, f);
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                          static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
    }
}

// QWR_SUP4_RAIL_U2=1 (default OFF): gemm_prefill_rail_kernel with 2x aligned 8-byte non-temporal
// loads (global_load_b64 sc0) + 32-bit dword_field_words instead of 4x 4-byte scalar loads + 64-bit
// lane_frags_from_words. Keeps exact WMMA tensor core math and bit-identical logits.
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_rail_u2_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, Exl3HeadChunk* __restrict__ head_chunks) {
    static_assert(bits >= 5, "SUP4 rail_u2: bits >= 5");
    __shared__ __align__(16) __half sB[kPrefillWarps][16][16];
    __shared__ float sY[16][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 16;

    constexpr int D               = 4;
    constexpr std::int32_t kWords = 8 * bits;
    const std::int32_t ntiles     = n >> 4;
    const std::size_t stride      = static_cast<std::size_t>(ntiles) * kWords;
    const std::uint32_t* base =
        reinterpret_cast<const std::uint32_t*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + static_cast<std::size_t>(warp)) * kWords;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;

    auto load_u2 = [&](const u32* t, uint2& av, uint2& bv) {
        const auto* qp = reinterpret_cast<const std::uint64_t*>(t + p);
        const auto* qq = reinterpret_cast<const std::uint64_t*>(t + q);
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
        const std::uint64_t va = __builtin_nontemporal_load(qp);
        const std::uint64_t vb = __builtin_nontemporal_load(qq);
#else
        const std::uint64_t va = *qp, vb = *qq;
#endif
#else
        const std::uint64_t va = *qp, vb = *qq;
#endif
        av = make_uint2(static_cast<u32>(va), static_cast<u32>(va >> 32));
        bv = make_uint2(static_cast<u32>(vb), static_cast<u32>(vb >> 32));
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    wmma::FragmentC acc{};
    const int kt_end = k >> 4;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    auto stage = [&](int kt, const __half2 (&f)[4]) {
        __half* dst = &sB[warp][0][0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a)           = f[0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a + 8)       = f[1];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a)     = f[2];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a + 8) = f[3];
        __syncwarp();
        wmma::FragmentAB<_Float16> fa;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(dst), 16);
        wmma::load_ldmatrix(
            fb, reinterpret_cast<const _Float16*>(xr) + static_cast<std::size_t>(row0) * k + kt * 16,
            k);
        wmma::mma_f32(acc, fa, fb);
        __syncwarp();
    };

    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const int kk = std::min(d, std::max(0, kt_end - 1));
        load_u2(base + static_cast<std::size_t>(kk) * stride, A[d], B[d]);
    }
    int kb = 0;
    for (; kb + D <= kt_end; kb += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            __half2 f[4];
            frags(A[d], B[d], f);
            const int nk = std::min(kb + D + d, kt_end - 1);
            load_u2(base + static_cast<std::size_t>(nk) * stride, A[d], B[d]);
            stage(kb + d, f);
        }
    }
    for (int kt = kb; kt < kt_end; ++kt) {
        uint2 av, bv;
        load_u2(base + static_cast<std::size_t>(kt) * stride, av, bv);
        __half2 f[4];
        frags(av, bv, f);
        stage(kt, f);
    }

    wmma::store_c(&sY[0][warp * 16], 128, acc, lane);
    __syncthreads();

    const __half* sv = svh + col0;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 2 + rr;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        if (row0 + r >= rows) continue;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (head_epilogue(ep, head_chunks, row0 + r, static_cast<std::int32_t>(blockIdx.x),
                          static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, row0 + r, y[i]);
    }
}

// ------------------------------------------- SUP4: zero-barrier fdot2 lm_head (T = 1..4)
// QWR_SUP4_HEAD_FDOT2 (default OFF): replaces the 16-row padded WMMA gemm_prefill_rail_kernel
// (4 scalar 4B non-temporal loads + sB LDS scatter + ldmatrix + 16x16x16 WMMA on 12-13 zero rows)
// and the T=1 shortlist split-K + out_had pair with a single zero-barrier fdot2 kernel:
//   * 2 aligned 8-byte uint2 loads per kt (global_load_b64 sc0 for the 381 MB full verify head so
//     the 64 MB Infinity Cache stays hot; temporal uint2 for the 50 MB T=1 shortlist)
//   * direct register fdot2 over xr (16 KB total, 100% L0/L1 hit) with ZERO sB LDS, ZERO barriers
//     in the k loop, and only 2 KB LDS (sY[Tokens][128]) for max RDNA3 occupancy
//   * in-block H128 * svh + epi_store/head_epilogue (no global partial plane, no out_had launch).
// Mode 1: verify T=2..4 (D=2); Mode 2: verify T=2..4 + shortlist T=1 (D=2);
// Mode 3: verify T=2..4 (D=4); Mode 4: verify T=2..4 + shortlist T=1 (D=4).
__device__ __forceinline__ uint2 sup4_ld_u2(const std::uint32_t* p, bool non_temporal) {
    const auto* q = reinterpret_cast<const std::uint64_t*>(p);
    std::uint64_t v;
    if (non_temporal) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
        v = __builtin_nontemporal_load(q);
#else
        v = *q;
#endif
#else
        v = *q;
#endif
    } else {
        v = *q;
    }
    return make_uint2(static_cast<std::uint32_t>(v), static_cast<std::uint32_t>(v >> 32));
}

template <int bits, int Tokens, bool NonTemporal, int D>
__global__ __launch_bounds__(256) void lm_head_sup4_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, LinearEpilogueParams ep,
    Exl3HeadChunk* __restrict__ head_chunks) {
    static_assert(bits >= 5, "SUP4 head: bits >= 5 (aligned dwordx2 window)");
    static_assert(Tokens >= 1 && Tokens <= 4, "SUP4 head: Tokens in 1..4");
    __shared__ float sY[Tokens][128];

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int ntile  = (col0 >> 4) + warp;
    const int g      = lane >> 2;
    const int a      = lane & 3;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;

    constexpr int kWords          = 8 * bits;
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tp = reinterpret_cast<const u32*>(trellis) + static_cast<std::size_t>(ntile) * kWords;
    const u32* last = tp + static_cast<std::size_t>(kt_end - 1) * tile_stride;

    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;

    auto load = [&](const u32* t, uint2& av, uint2& bv) {
        av = sup4_ld_u2(t + p, NonTemporal);
        bv = sup4_ld_u2(t + q, NonTemporal);
    };
    auto frags = [&](const uint2& av, const uint2& bv, __half2 (&f)[4]) {
        const u32 w0 = odd ? av.y : av.x;
        const u32 w1 = odd ? bv.x : av.y;
        const u32 w2 = odd ? bv.y : bv.x;
        u32 fw[3];
        dword_field_words(w0, w1, w2, qsh, fw);
        dword_field_frags<bits>(fw, f);
    };

    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;

    const __half* xh = reinterpret_cast<const __half*>(xr);
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = xh + static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa   = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb   = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };

    uint2 A[D], B[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
        if (src > last) src = last;
        load(src, A[d], B[d]);
    }
    int kt = 0;
    for (; kt + D <= kt_end; kt += D) {
        const int lim = kt_end - 1 - kt;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int pd   = (D + d) <= lim ? (D + d) : lim;
            const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
            uint2 An, Bn;
            load(src, An, Bn);
            __half2 f[4];
            frags(A[d], B[d], f);
            dot(kt + d, f);
            A[d] = An;
            B[d] = Bn;
        }
        tp += static_cast<std::size_t>(D) * tile_stride;
    }
    for (; kt < kt_end; ++kt) {
        uint2 Av, Bv;
        load(tp, Av, Bv);
        __half2 f[4];
        frags(Av, Bv, f);
        dot(kt, f);
        tp += tile_stride;
    }

#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
    }
    if (a == 0) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            sY[t][warp * 16 + g]     = acc[t][0];
            sY[t][warp * 16 + g + 8] = acc[t][1];
        }
    }
    __syncthreads();

    if (warp < Tokens) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sY[warp][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = v[i] * __half2float(sv[lane * 4 + i]);
        if (!head_epilogue(ep, head_chunks, warp, static_cast<std::int32_t>(blockIdx.x),
                           static_cast<std::int32_t>(gridDim.x), col0, y, n)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) epi_store(ep, n, col0 + lane * 4 + i, warp, y[i]);
        }
    }
}

int sup4_head_mode() {
    static const int mode = [] {
        const char* v = std::getenv("QWR_SUP4_HEAD_FDOT2");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 0;
    }();
    return mode;
}

template <int bits>
void launch_lm_head_sup4(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                         std::int32_t ncols, const LinearEpilogueParams& ep,
                         Exl3HeadChunk* head_chunks, bool non_temporal, bool deep4,
                         hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(ncols / 128), 1u);
#define QWR_SUP4_HEAD_LAUNCH(Tok, NT, Dep)                                                     \
    lm_head_sup4_kernel<bits, Tok, NT, Dep><<<grid, 256, 0, stream>>>(                         \
        xr, w.trellis, w.svh, w.k, w.n, ep, head_chunks)
    if (non_temporal) {
        if (deep4) {
            switch (tokens) {
            case 1: QWR_SUP4_HEAD_LAUNCH(1, true, 4); break;
            case 2: QWR_SUP4_HEAD_LAUNCH(2, true, 4); break;
            case 3: QWR_SUP4_HEAD_LAUNCH(3, true, 4); break;
            default: QWR_SUP4_HEAD_LAUNCH(4, true, 4); break;
            }
        } else {
            switch (tokens) {
            case 1: QWR_SUP4_HEAD_LAUNCH(1, true, 2); break;
            case 2: QWR_SUP4_HEAD_LAUNCH(2, true, 2); break;
            case 3: QWR_SUP4_HEAD_LAUNCH(3, true, 2); break;
            default: QWR_SUP4_HEAD_LAUNCH(4, true, 2); break;
            }
        }
    } else {
        if (deep4) {
            switch (tokens) {
            case 1: QWR_SUP4_HEAD_LAUNCH(1, false, 4); break;
            case 2: QWR_SUP4_HEAD_LAUNCH(2, false, 4); break;
            case 3: QWR_SUP4_HEAD_LAUNCH(3, false, 4); break;
            default: QWR_SUP4_HEAD_LAUNCH(4, false, 4); break;
            }
        } else {
            switch (tokens) {
            case 1: QWR_SUP4_HEAD_LAUNCH(1, false, 2); break;
            case 2: QWR_SUP4_HEAD_LAUNCH(2, false, 2); break;
            case 3: QWR_SUP4_HEAD_LAUNCH(3, false, 2); break;
            default: QWR_SUP4_HEAD_LAUNCH(4, false, 2); break;
            }
        }
    }
#undef QWR_SUP4_HEAD_LAUNCH
}

// ------------------------------------------------------- weight-stationary prefill (128 x 128)
// One block: up to 128 tokens x 128 output columns, eight waves, each wave owns 16 token rows.
// The eight 16x16 weight tiles of a k step are decoded ONCE cooperatively (one wave per tile),
// staged in LDS, and reused by every wave, so the trellis is decoded once per 128-token tile
// instead of once per 16-token tile. Accumulators stay in registers (8 C fragments per wave).
//
// The 4-k-step stage is double buffered: stage s+1 is decoded into the other sB bank while the
// tensor cores chew through stage s, so the trellis load + mcg decode overlaps the WMMA work
// instead of serialising with it, and one __syncthreads per stage replaces the old two. The FP32
// output staging shares the same 32 KiB (sY overlaps the weight banks, which are dead once the last
// stage's MMAs have retired).
template <int bits, bool UseU2 = false, int CB = 1>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_ws_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep, std::int32_t mode) {
    // k is a multiple of 128, so kt_end is a multiple of 8 and kStage divides it exactly.
    constexpr int kStage = 4;
    union SharedWs {
        __half b[2][kStage][kPrefillWarps][16][16];  // decoded weight tiles (one per wave)
        float y[16][132];                            // output staging
    };
    __shared__ __align__(16) SharedWs sm;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int row0   = static_cast<int>(blockIdx.y) * 128 + warp * 16;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;
    const bool has_rows = row0 < rows;
    const bool do_mma   = (mode & 2) != 0 && has_rows;

    wmma::FragmentC acc[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt] = wmma::FragmentC{};

    // lane l of wave w decodes the states of tile (col0/16 + w) and scatters them straight into the
    // tensor-core [k][n] layout: four 4-byte stores, bank-conflict free (8*g + a covers 0..31).
    const u32* tile_row_base =
        reinterpret_cast<const u32*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + warp) * (8 * bits);
    const __half* xrow = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(row0) * k;
    const int g = lane >> 2;
    const int a = lane & 3;

    // QWR_C14_WS_U2=1: precomputed aligned uint2 window (bits >= 5) or 2-dword fast window
    // (bits <= 4), halving global load count and replacing 64-bit bitfield shifts with 32-bit
    // alignbit across all 180+ dense EXL3 prefill projections.
    constexpr int kWords = 8 * bits;
    int u2_p = 0, u2_q = 0, u2_qsh = 0;
    bool u2_odd = false;
    if constexpr (UseU2 && bits >= 5) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        u2_p         = r0 & ~1;
        if (u2_p < 0) u2_p += kWords;
        u2_q = u2_p + 2;
        if (u2_q >= kWords) u2_q -= kWords;
        u2_odd = (r0 & 1) != 0;
        u2_qsh = 80 - o0 - 7 * bits;
    }

    auto decode_tile = [&](int ks, int i, int buf) {
        if (!(mode & 1)) return;
        const u32* tile =
            tile_row_base + static_cast<std::size_t>(ks + i) * ntiles * (8 * bits);
        __half2 f[4];
        if constexpr (UseU2 && bits >= 5) {
            const uint2 av = *reinterpret_cast<const uint2*>(tile + u2_p);
            const uint2 bv = *reinterpret_cast<const uint2*>(tile + u2_q);
            const u32 w0   = u2_odd ? av.y : av.x;
            const u32 w1   = u2_odd ? bv.x : av.y;
            const u32 w2   = u2_odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, u2_qsh, fw);
            dword_field_frags<bits, CB>(fw, f);
        } else {
            exl3::lane_frags<bits, CB>(tile, lane, f);
        }
        __half* dst = &sm.b[buf][i][warp][0][0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a)           = f[0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a + 8)       = f[1];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a)     = f[2];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a + 8) = f[3];
    };
    // One 16-wide K step against the eight staged column tiles; the 32 B activation fragment is
    // loaded once and reused by all eight MMAs.
    auto mma_tile = [&](int ks, int i, int buf) {
        if (!do_mma) return;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(xrow) + (ks + i) * 16, k);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sm.b[buf][i][nt][0][0]), 16);
            wmma::mma_f32(acc[nt], fa, fb);
        }
    };
    const auto barrier = [&] {
        if (mode & 16) {
            __syncwarp();
        } else {
            __syncthreads();
        }
    };

    const int nstages = kt_end / kStage;
    if (nstages > 0) {
        for (int i = 0; i < kStage; ++i) decode_tile(0, i, 0);
        // Stage s + 1 is decoded into the other bank in the same unrolled body that runs stage s; the
        // prologue decodes, the steady state decodes + MMAs, the tail only runs the last MMAs.
        for (int st = 0; st + 1 < nstages; ++st) {
            barrier();
            // Kept as a rolled 1-K-step body: 32 chained MMAs in one basic block schedule worse on
            // this target than eight, and the barrier already amortises over kStage steps.
#pragma unroll 1
            for (int i = 0; i < kStage; ++i) {
                decode_tile((st + 1) * kStage, i, (st + 1) & 1);
                mma_tile(st * kStage, i, st & 1);
            }
        }
        barrier();
        const int last = nstages - 1;
#pragma unroll
        for (int i = 0; i < kStage; ++i) mma_tile(last * kStage, i, last & 1);
    }

    if ((mode & 8) && lane == 0 && warp == 0) {
        static_cast<float*>(ep.out)[0] = acc[0].x[0];
    }

    // Output transform. The fragment scatter uses a 132-float row pitch (132 % 32 = 4) so the 16
    // rows writing the same column hit 8 banks instead of one; the readback then covers each row
    // in natural order and writes 4 contiguous columns per lane (one 8/16-byte store per lane).
    // The staging overlays the weight banks (dead after the last stage's MMAs), which is why the
    // phase loop opens with a barrier.
    if (!(mode & 4)) {
        float* sY = &sm.y[0][0];
        for (int phase = 0; phase < 8; ++phase) {
            const int base_row = static_cast<int>(blockIdx.y) * 128 + phase * 16;
            if (base_row >= rows) break;
            __syncthreads();
            if (warp == phase) {
                const int r = lane & 15;
                const int p = lane >> 4;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    float* dst = sY + r * 132 + nt * 16;
#pragma unroll
                    for (int l = 0; l < 8; ++l) dst[2 * l + p] = acc[nt].x[l];
                }
            }
            __syncthreads();
            const __half* sv = svh + col0;
            float checksum = 0.0f;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = warp * 2 + rr;
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = sY[r * 132 + lane * 4 + i];
                if (!(mode & 32)) exl3::had128_wave_scaled(v, lane);
                const int gr = base_row + r;
                if (gr >= rows) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= __half2float(sv[lane * 4 + i]);
                if (mode & 64) {
                    checksum += v[0] + v[1] + v[2] + v[3];
                } else if (ep.kind == LinearEpilogue::TopKTiles) {
                    topk16_store(ep, gr, static_cast<std::int32_t>(blockIdx.x),
                                 static_cast<std::int32_t>(gridDim.x), col0, v);
                } else {
                    epi_store4(ep, n, col0 + lane * 4, gr, v);
                }
            }
            if ((mode & 64) && (mode & 8) && lane == 0) {
                static_cast<float*>(ep.out)[1] += checksum;
            }
        }
    }
}

// QWR_C14_SMALLN_WS=1 (default OFF): 32-row x 128-col Weight-Stationary WMMA prefill kernel
// for small-n dense projections (80x gr.down n=256, 40x shared_gate/up n=512, 10x qsa.k/v/idx
// n=512/640) that previously fell back to 16-row gemm_prefill_kernel (32x weight re-reads!).
// Uses kStage=2 double-buffered LDS (16 KB -> 3-4 CTAs/CU), only 2 FragmentC/warp (16 VGPRs),
// coalesced single-load warp-shuffle decode for bits 6/8, bank-conflict-free half2 scatter, and
// epi_store4 output.
template <int bits>
__global__ __launch_bounds__(kPrefillThreads) void gemm_prefill_ws32_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, std::int32_t rows,
    LinearEpilogueParams ep) {
    constexpr int kStage = 2;
    union SharedWs32 {
        __half b[2][kStage][kPrefillWarps][16][16];  // 16 KB
        float y[16][132];                            // 8.4 KB
    };
    __shared__ __align__(16) SharedWs32 sm;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int col0   = static_cast<int>(blockIdx.x) * 128;
    const int w_row  = warp >> 2;  // 0..1 (rows 0..15 or 16..31)
    const int w_col  = warp & 3;   // 0..3 (owns col tiles w_col*2, w_col*2+1)
    const int row0   = static_cast<int>(blockIdx.y) * 32 + w_row * 16;
    const int ntiles = n >> 4;
    const int kt_end = k >> 4;
    const bool has_rows = row0 < rows;

    wmma::FragmentC acc[2];
    acc[0] = wmma::FragmentC{};
    acc[1] = wmma::FragmentC{};

    const u32* tile_row_base =
        reinterpret_cast<const u32*>(trellis) +
        (static_cast<std::size_t>(col0 >> 4) + warp) * (8 * bits);
    const __half* xrow = reinterpret_cast<const __half*>(xr) + static_cast<std::size_t>(row0) * k;
    const int g = lane >> 2;
    const int a = lane & 3;

    // Precompute shuffle geometry for bits==6.
    constexpr int kWords = 8 * bits;
    const int at = lane * 8 * bits + bits - 16;
    const int r0 = at >> 5;
    const int o0 = at & 31;
    int p = r0 & ~1;
    if (p < 0) p += kWords;
    int q = p + 2;
    if (q >= kWords) q -= kWords;
    const int lp   = p >> 1;
    const int lq   = q >> 1;
    const bool odd = (r0 & 1) != 0;
    const int qsh  = 80 - o0 - 7 * bits;

    auto decode_tile = [&](int ks, int i, int buf) {
        const u32* tile =
            tile_row_base + static_cast<std::size_t>(ks + i) * ntiles * (8 * bits);
        __half2 f[4];
        if constexpr (bits == 6 || bits == 8) {
            const uint2 v = shfl_load_68<bits>(tile, lane);
            shfl_frags_68<bits>(v, lane, lp, lq, odd, qsh, f);
        } else {
            exl3::lane_frags<bits>(tile, lane, f);
        }
        __half* dst = &sm.b[buf][i][warp][0][0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a)           = f[0];
        *reinterpret_cast<__half2*>(dst + g * 16 + 2 * a + 8)       = f[1];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a)     = f[2];
        *reinterpret_cast<__half2*>(dst + (g + 8) * 16 + 2 * a + 8) = f[3];
    };
    auto mma_tile = [&](int ks, int i, int buf) {
        if (!has_rows) return;
        wmma::FragmentAB<_Float16> fb;
        wmma::load_ldmatrix(fb, reinterpret_cast<const _Float16*>(xrow) + (ks + i) * 16, k);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            wmma::FragmentAB<_Float16> fa;
            wmma::load_ldmatrix(fa, reinterpret_cast<const _Float16*>(&sm.b[buf][i][w_col * 2 + c][0][0]), 16);
            wmma::mma_f32(acc[c], fa, fb);
        }
    };

    const int nstages = kt_end / kStage;
    if (nstages > 0) {
#pragma unroll
        for (int i = 0; i < kStage; ++i) decode_tile(0, i, 0);
        for (int st = 0; st + 1 < nstages; ++st) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kStage; ++i) {
                decode_tile((st + 1) * kStage, i, (st + 1) & 1);
                mma_tile(st * kStage, i, st & 1);
            }
        }
        __syncthreads();
        const int last = nstages - 1;
#pragma unroll
        for (int i = 0; i < kStage; ++i) mma_tile(last * kStage, i, last & 1);
    }

    float* sY = &sm.y[0][0];
    const __half* sv = svh + col0;
#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        const int base_row = static_cast<int>(blockIdx.y) * 32 + phase * 16;
        if (base_row >= rows) break;
        __syncthreads();
        if (w_row == phase) {
            const int r = lane & 15;
            const int pp = lane >> 4;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float* dst = sY + r * 132 + (w_col * 2 + c) * 16;
#pragma unroll
                for (int l = 0; l < 8; ++l) dst[2 * l + pp] = acc[c].x[l];
            }
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 2 + rr;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sY[r * 132 + lane * 4 + i];
            exl3::had128_wave_scaled(v, lane);
            const int gr = base_row + r;
            if (gr >= rows) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= __half2float(sv[lane * 4 + i]);
            epi_store4(ep, n, col0 + lane * 4, gr, v);
        }
    }
}

// ---------------------------------------------------------------------------------- reconstruct
// Original-basis weights for one 128x128 block: decode into LDS, transform over n (row-wise) with
// svh, then over k (column-wise) with suh. Output is fp16 [k][n_count] row-major.
template <int bits>
__global__ __launch_bounds__(256) void reconstruct_block_kernel(
    const std::uint16_t* __restrict__ trellis, const __half* __restrict__ suh,
    const __half* __restrict__ svh, std::uint16_t* __restrict__ out, std::int32_t n,
    std::int32_t n_offset, std::int32_t n_count) {
    __shared__ float sW[128][128];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int kb    = static_cast<int>(blockIdx.y);
    const int nb    = static_cast<int>(blockIdx.x);
    const int ntiles = n >> 4;

    // 64 tiles of the block: wave w decodes tile row w, all eight column tiles.
    for (int q = 0; q < 8; ++q) {
        const u32* tile = reinterpret_cast<const u32*>(trellis) +
                          (static_cast<std::size_t>(kb * 8 + warp) * ntiles + (n_offset >> 4) +
                           nb * 8 + q) *
                              (8 * bits);
        __half2 f[4];
        lane_frags<bits>(tile, lane, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 hv = f[j >> 1];
            sW[warp * 16 + exl3::tile_row(lane, j)][q * 16 + exl3::tile_col(lane, j)] =
                __half2float((j & 1) ? __high2half(hv) : __low2half(hv));
        }
    }
    __syncthreads();

    // Row transform over n, fused with svh.
    const __half* sv = svh + n_offset + nb * 128;
    for (int q = 0; q < 16; ++q) {
        const int r = warp * 16 + q;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sW[r][lane * 4 + i];
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = lane * 4 + i;
            sW[r][c]    = v[i] * __half2float(sv[c]);
        }
    }
    __syncthreads();

    // Column transform over k, fused with suh and the store.
    const __half* su = suh + kb * 128;
    for (int q = 0; q < 16; ++q) {
        const int c = warp * 16 + q;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sW[lane * 4 + i][c];
        exl3::had128_wave_scaled(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane * 4 + i;
            out[static_cast<std::size_t>(kb * 128 + r) * n_count + nb * 128 + c] =
                h_bits(__float2half_rn(v[i] * __half2float(su[r])));
        }
    }
}

// ---------------------------------------------------------------------------------- host helpers
// k tiles per CTA slice: the intersection of "enough CTAs to clear the DRAM knee" and "at least
// kGemvMinKtPerSlice tiles per warp". gemv_slices() derives the slice count from this rather than
// the other way round, so ceil(kt / per) slices always cover kt and no slice is ever empty (an empty
// slice would leave its fp32 plane unwritten and out_had would add stale workspace memory to the
// output).
int gemv_kt_per_slice(std::int32_t n, std::int32_t k) {
    const int blocks = std::max(1, n / kGemvColsPerBlock);
    const int kt     = k >> 4;
    const int knee   = (kGemvKneeCtas + blocks - 1) / blocks;
    const int want =
        std::max(knee, std::min(8, (kGemvTargetCtas + blocks - 1) / blocks));
    return std::max(1, std::min(kt, std::max(kGemvMinKtPerSlice, (kt + want - 1) / want)));
}

int gemv_slices(std::int32_t n, std::int32_t k) {
    const int per = gemv_kt_per_slice(n, k);
    const int kt  = k >> 4;
    return std::max(1, (kt + per - 1) / per);
}

void check_weight(const Exl3Weight& w, const char* what) {
    if (w.trellis == nullptr || w.suh == nullptr || w.svh == nullptr) {
        throw std::invalid_argument(std::string(what) + ": null weight pointers");
    }
    if (w.k <= 0 || w.n <= 0) throw std::invalid_argument(std::string(what) + ": empty weight");
    if ((w.k % 128) != 0 || (w.n % 128) != 0) {
        throw std::invalid_argument(std::string(what) + ": k and n must be multiples of 128");
    }
    if (w.k_bits < 1 || w.k_bits > 8) {
        throw std::invalid_argument(std::string(what) + ": trellis bitrate must be 1..8");
    }
    if (w.mul1 || w.half_k) {
        throw std::runtime_error(std::string(what) +
                                 ": EXL3 v2 mul1 codebook / half-integer bitrate GPU decode is "
                                 "not implemented in this build (only mcg integer-bitrate "
                                 "kernels are compiled)");
    }
}

// Dense-linear validation that also accepts integer-bitrate mul1 (CB=2) weights, which the tuned
// CB-templated gemv/prefill kernels below decode. Half-integer (2.5 bpw) dense weights stay
// unsupported here. check_weight() above stays strict for the mcg-only callers (reconstruct,
// shared-expert fusions) so those paths still refuse mul1 instead of misdecoding it.
void check_dense_weight(const Exl3Weight& w, const char* what) {
    if (w.trellis == nullptr || w.suh == nullptr || w.svh == nullptr) {
        throw std::invalid_argument(std::string(what) + ": null weight pointers");
    }
    if (w.k <= 0 || w.n <= 0) throw std::invalid_argument(std::string(what) + ": empty weight");
    if ((w.k % 128) != 0 || (w.n % 128) != 0) {
        throw std::invalid_argument(std::string(what) + ": k and n must be multiples of 128");
    }
    if (w.k_bits < 1 || w.k_bits > 8) {
        throw std::invalid_argument(std::string(what) + ": trellis bitrate must be 1..8");
    }
    if (w.half_k) {
        throw std::runtime_error(std::string(what) +
                                 ": half-integer (2.5 bpw) dense trellis is not supported");
    }
}

// The checkpoint's integer-bitrate mul1 dense tensors are 4/5/6 bit (mtp 4, main 5, lm_head 6);
// CB=2 instantiations are compiled only for those. Any other mul1 bitrate keeps the legacy
// exl3_v2_dense fallback behavior (which throws).
inline bool mul1_tuned_bits(const Exl3Weight& w) noexcept {
    return w.mul1 != 0 && !w.half_k && (w.k_bits == 4 || w.k_bits == 5 || w.k_bits == 6);
}

void check_epilogue(LinearEpilogue kind, const char* what) {
    if (kind != LinearEpilogue::StoreBf16 && kind != LinearEpilogue::StoreF32 &&
        kind != LinearEpilogue::GrWrite && kind != LinearEpilogue::TopKTiles) {
        throw std::invalid_argument(std::string(what) + ": epilogue not supported");
    }
}

// --------------------------------------------------------------- staged GEMV / output transform
// The two launches the T <= 8 dense path keeps after the caller owns the rotate and the epilogue.
// Shared by launch_dense() and the public staged API so both use the same per-shape geometry.

template <int bits, int CB = 1>
void launch_gemv(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w, float* part,
                 hipStream_t stream, std::int32_t n_out = 0) {
    const int per    = gemv_kt_per_slice(w.n, w.k);
    const int slices = gemv_slices(w.n, w.k);
    if constexpr (CB == 2) {
        // mul1: same tuned reader families as mcg, templated on the mul1 codebook. The two-word
        // field reader (bits <= 4) and aligned dwordx2 reader (bits >= 5) reproduce the exact
        // state order; outputs stay bit-identical to gemv_kernel<..., CB=2>.
        const int ncols2 = n_out > 0 ? n_out : w.n;
        const dim3 grid2(static_cast<unsigned>((ncols2 + kGemvColsPerBlock - 1) / kGemvColsPerBlock),
                         static_cast<unsigned>(slices));
        static const bool fast_reader = [] {
            const char* v = std::getenv("QWR_V2_FAST_READER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const int ctas2 = static_cast<int>((w.n + kGemvColsPerBlock - 1) / kGemvColsPerBlock) *
                          slices;
        if (fast_reader && tokens == 1) {
            ++g_gemv_pair_launches;
            if (ctas2 <= kGemvDeepMaxCtas) {
                gemv_pair_kernel<bits, 4, 2><<<grid2, kGemvWarps * 32, 0, stream>>>(
                    xr, w.trellis, part, w.k, w.n, per, dense_fast_enabled());
            } else {
                gemv_pair_kernel<bits, 3, 2><<<grid2, kGemvWarps * 32, 0, stream>>>(
                    xr, w.trellis, part, w.k, w.n, per, dense_fast_enabled());
            }
            return;
        }
#define QWR_EXL3_GEMV_ROWS2(Tok)                                                                 \
    if (fast_reader) {                                                                           \
        gemv_rows_kernel<bits, Tok, false, 2><<<grid2, kGemvWarps * 32, 0, stream>>>(            \
            xr, w.trellis, part, w.k, w.n, per, dense_fast_enabled());                            \
        return;                                                                                  \
    }
        switch (tokens) {
        case 2: QWR_EXL3_GEMV_ROWS2(2); break;
        case 3: QWR_EXL3_GEMV_ROWS2(3); break;
        case 4: QWR_EXL3_GEMV_ROWS2(4); break;
        case 5: QWR_EXL3_GEMV_ROWS2(5); break;
        case 6: QWR_EXL3_GEMV_ROWS2(6); break;
        default: break;
        }
#undef QWR_EXL3_GEMV_ROWS2
#define QWR_EXL3_GEMV_MUL1(Tok)                                                                  \
    gemv_kernel<bits, Tok, true, 2><<<grid2, kGemvWarps * 32, 0, stream>>>(                     \
        xr, w.trellis, part, w.k, w.n, tokens, per)
        switch (tokens) {
        case 1: QWR_EXL3_GEMV_MUL1(1); break;
        case 2: QWR_EXL3_GEMV_MUL1(2); break;
        case 3: QWR_EXL3_GEMV_MUL1(3); break;
        case 4: QWR_EXL3_GEMV_MUL1(4); break;
        case 5: QWR_EXL3_GEMV_MUL1(5); break;
        case 6: QWR_EXL3_GEMV_MUL1(6); break;
        case 7: QWR_EXL3_GEMV_MUL1(8); break;  // kernel breaks at t >= tokens, as in the CB=1 path
        default: QWR_EXL3_GEMV_MUL1(8); break;
        }
#undef QWR_EXL3_GEMV_MUL1
        return;
    }
    // n_out truncates the *launched* output-column range only. The kernel still steps the trellis
    // with the full w.n (tile row stride) and the fp32 partials keep the full w.n plane stride, so
    // every retained column is the bit-identical value of the full launch. QWR_W12_MOON_SHORTHEAD
    // uses this for the draft-only head (the H128 output transform is per 128-column chunk, so a
    // 128-multiple prefix is exact, not an approximation).
    const int ncols = n_out > 0 ? n_out : w.n;
    const dim3 grid(static_cast<unsigned>((ncols + kGemvColsPerBlock - 1) / kGemvColsPerBlock),
                    static_cast<unsigned>(slices));
#define QWR_EXL3_GEMV(Tok)                                                                    \
    gemv_kernel<bits, Tok><<<grid, kGemvWarps * 32, 0, stream>>>(xr, w.trellis, part, w.k, w.n, \
                                                                 tokens, per)
    static const bool t1_prefetch = [] {
        const char* v = std::getenv("QWR_EXL3_T1_PREFETCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // Kernel-family selection must match the *untruncated* launch so the retained columns keep the
    // exact arithmetic (and kernel) of the full head; only the grid extent shrinks.
    const int ctas = static_cast<int>((w.n + kGemvColsPerBlock - 1) / kGemvColsPerBlock) *
                     static_cast<int>(slices);
    const bool deep = deep_prefetch_enabled() && ctas <= kGemvDeepMaxCtas;
    const bool verify_t4 = verify_t4_enabled();
    // W12 OV2 dense (QWR_W12_OV2_DENSE=1): the staged-activation + pair-decode T = 2..4 GEMV.
    const bool ov2_dense = ov2_dense_enabled();
#define QWR_EXL3_OV2(Tok)                                                                     \
    gemv_ov2_kernel<bits, Tok><<<grid, kGemvWarps * 32, 0, stream>>>(xr, w.trellis, part, w.k, \
                                                                    w.n, per)
#define QWR_EXL3_VERIFY(Tok)                                                                  \
    do {                                                                                      \
        if constexpr (bits == 6 || bits == 8) {                                               \
            if (c14_dense_shfl_enabled() || w18_head_mode() == 1) {                           \
                gemv_rows_kernel<bits, Tok, true><<<grid, kGemvWarps * 32, 0, stream>>>(      \
                    xr, w.trellis, part, w.k, w.n, per, false);                                \
            } else {                                                                          \
                gemv_rows_kernel<bits, Tok, false><<<grid, kGemvWarps * 32, 0, stream>>>(     \
                    xr, w.trellis, part, w.k, w.n, per, false);                                \
            }                                                                                 \
        } else {                                                                              \
            gemv_rows_kernel<bits, Tok, false><<<grid, kGemvWarps * 32, 0, stream>>>(         \
                xr, w.trellis, part, w.k, w.n, per, false);                                    \
        }                                                                                     \
    } while (0)
    static const bool gr_wide = [] {
        const char* v = std::getenv("QWR_SUP6_GR_WIDE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if constexpr (bits >= 5) {
        if (gr_wide && n_out == 0 && tokens >= 2 && tokens <= 8 && (ncols % 32) == 0) {
            const dim3 w2grid(static_cast<unsigned>(ncols / 32), static_cast<unsigned>(slices));
            switch (tokens) {
            case 2: gemv_rows_w2_kernel<bits, 2><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            case 3: gemv_rows_w2_kernel<bits, 3><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            case 4: gemv_rows_w2_kernel<bits, 4><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            case 5: gemv_rows_w2_kernel<bits, 5><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            case 6: gemv_rows_w2_kernel<bits, 6><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            case 7: gemv_rows_w2_kernel<bits, 7><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            default: gemv_rows_w2_kernel<bits, 8><<<w2grid, 64, 0, stream>>>(xr, w.trellis, part, w.k, w.n, per); return;
            }
        }
    }
    switch (tokens) {
    case 1:
        if (pair_decode_enabled() && deep) {
            ++g_gemv_pair_launches;
            gemv_pair_kernel<bits, 4><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, per, false);
        } else if (pair_decode_enabled()) {
            ++g_gemv_pair_launches;
            gemv_pair_kernel<bits, 3><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, per, false);
        } else if (deep) {
            ++g_gemv_deep_launches;
            if (rail_mixbase_enabled()) {
                gemv_deep_kernel<bits, true><<<grid, kGemvWarps * 32, 0, stream>>>(
                    xr, w.trellis, part, w.k, w.n, per);
            } else {
                gemv_deep_kernel<bits, false><<<grid, kGemvWarps * 32, 0, stream>>>(
                    xr, w.trellis, part, w.k, w.n, per);
            }
        } else if (t1_prefetch) {
            gemv_kernel<bits, 1, true><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, tokens, per);
        } else {
            gemv_kernel<bits, 1, false><<<grid, kGemvWarps * 32, 0, stream>>>(
                xr, w.trellis, part, w.k, w.n, tokens, per);
        }
        break;
    case 2:
        if (ov2_dense) QWR_EXL3_OV2(2); else if (verify_t4) QWR_EXL3_VERIFY(2); else QWR_EXL3_GEMV(2);
        break;
    case 3:
        if (ov2_dense) QWR_EXL3_OV2(3); else if (verify_t4) QWR_EXL3_VERIFY(3); else QWR_EXL3_GEMV(3);
        break;
    case 4:
        if (ov2_dense) QWR_EXL3_OV2(4); else if (verify_t4) QWR_EXL3_VERIFY(4); else QWR_EXL3_GEMV(4);
        break;
    case 5:
        if (verify_t4) QWR_EXL3_VERIFY(5); else QWR_EXL3_GEMV(5);
        break;
    case 6:
        if (verify_t4) QWR_EXL3_VERIFY(6); else QWR_EXL3_GEMV(6);
        break;
    // 7 rows uses the 8-row instantiation: the 7-row template spills (47 ms vs 7 ms at T=8 on
    // lm_head) and the kernel already breaks at `t >= tokens`.
    case 7: QWR_EXL3_GEMV(8); break;
    default: QWR_EXL3_GEMV(8); break;
    }
#undef QWR_EXL3_OV2
#undef QWR_EXL3_VERIFY
#undef QWR_EXL3_GEMV
}

void launch_out_had(const float* part, std::int32_t tokens, const Exl3Weight& w,
                    std::int32_t slices, const LinearEpilogueParams& ep, hipStream_t stream,
                    Exl3HeadChunk* head_chunks = nullptr, std::int32_t n_out = 0) {
    // `n` stays the full head width: it is the row stride of the caller's logits and of the fp32
    // partials. Only the number of 128-column chunks is shortened, and out_had's H128 + svh
    // transform is confined to one chunk, so the prefix columns are bit-identical.
    const std::int32_t ncols = n_out > 0 ? n_out : w.n;
    const dim3 ogrid(static_cast<unsigned>(ncols / 128), static_cast<unsigned>(tokens));
    out_had_kernel<<<ogrid, 32, 0, stream>>>(part, w.svh, w.n, tokens, slices, ep, head_chunks);
}

// QWR_SUP_DENSE=1: the folded rotate + GEMV launch. `part` keeps the master [slice][token][n]
// plane and the same slice count, so launch_out_had, exl3_dense_part_bytes and every other caller
// see exactly the layout they already size and read.
template <int bits, int MaxChunks = 2, int CB = 1>
void launch_gemv_sup(const Bf16* x, std::int32_t tokens, const Exl3Weight& w, float* part,
                     hipStream_t stream, int per_override = 0, int slices_override = 0) {
    const int per    = per_override > 0 ? per_override : gemv_kt_per_slice(w.n, w.k);
    const int slices = slices_override > 0 ? slices_override : gemv_slices(w.n, w.k);
    constexpr int kCols = kSupWarps * 16;   // 32 output columns per workgroup
    const dim3 grid(static_cast<unsigned>(w.n / kCols), static_cast<unsigned>(slices));
    const bool use_tri = CB == 2 && dense_fast_enabled();
    const bool use_shfl = CB == 1 && (bits == 6 || bits == 8) &&
                          (c14_dense_shfl_enabled() || w18_head_mode() == 1);
#define QWR_SUP_LAUNCH(Tok)                                                                    \
    do {                                                                                       \
        if constexpr (CB == 1 && (bits == 6 || bits == 8)) {                                   \
            if (use_shfl) {                                                                    \
                gemv_sup_kernel<bits, Tok, MaxChunks, true, CB><<<grid, kSupThreads, 0, stream>>>( \
                    x, w.suh, w.trellis, part, w.k, w.n, per, use_tri);                                 \
            } else {                                                                           \
                gemv_sup_kernel<bits, Tok, MaxChunks, false, CB><<<grid, kSupThreads, 0, stream>>>( \
                    x, w.suh, w.trellis, part, w.k, w.n, per, use_tri);                                 \
            }                                                                                  \
        } else {                                                                               \
            gemv_sup_kernel<bits, Tok, MaxChunks, false, CB><<<grid, kSupThreads, 0, stream>>>(    \
                x, w.suh, w.trellis, part, w.k, w.n, per, use_tri);                                     \
        }                                                                                      \
    } while (0)
    switch (tokens) {
    case 2: QWR_SUP_LAUNCH(2); break;
    case 3: QWR_SUP_LAUNCH(3); break;
    case 4: QWR_SUP_LAUNCH(4); break;
    case 5: QWR_SUP_LAUNCH(5); break;
    case 6: QWR_SUP_LAUNCH(6); break;
    case 7: QWR_SUP_LAUNCH(7); break;
    default: QWR_SUP_LAUNCH(8); break;
    }
#undef QWR_SUP_LAUNCH
}

template <int bits>
void launch_gemv_sup2(const Bf16* x, std::int32_t tokens, const Exl3Weight& w, float* part,
                      hipStream_t stream) {
    const int per    = gemv_kt_per_slice(w.n, w.k);
    const int slices = gemv_slices(w.n, w.k);
    constexpr int kCols = kSup2Warps * 16;   // 32 output columns per workgroup
    const dim3 grid(static_cast<unsigned>(w.n / kCols), static_cast<unsigned>(slices));
    switch (tokens) {
    case 2:
        gemv_sup2_kernel<bits, 2><<<grid, kSup2Threads, 0, stream>>>(x, w.suh, w.trellis, part, w.k,
                                                                    w.n, per);
        break;
    case 3:
        gemv_sup2_kernel<bits, 3><<<grid, kSup2Threads, 0, stream>>>(x, w.suh, w.trellis, part, w.k,
                                                                    w.n, per);
        break;
    default:
        gemv_sup2_kernel<bits, 4><<<grid, kSup2Threads, 0, stream>>>(x, w.suh, w.trellis, part, w.k,
                                                                    w.n, per);
        break;
    }
}

template <int bits, int CB = 1>
void launch_dense(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                  const LinearEpilogueParams& ep, void* workspace, hipStream_t stream,
                  Exl3HeadChunk* head_chunks = nullptr, std::int32_t n_out = 0) {
    static const int ws_min = [] {
        const char* v = std::getenv("QWR_EXL3_PREFILL_WS");
        return v != nullptr ? std::atoi(v) : 64;
    }();
    // The weight-stationary kernel is only a win when there are enough output columns to amortise
    // its 128-row activation tile: n = 256/512/640 regress (measured 2026-12-08), n >= 2048 wins.
    static const int ws_n_min = [] {
        const char* v = std::getenv("QWR_EXL3_WS_NMIN");
        return v != nullptr ? std::atoi(v) : 2048;
    }();
    static const int wmma_min = [] {
        const char* v = std::getenv("QWR_EXL3_WMMA_MIN");
        return v != nullptr ? std::atoi(v) : 9;
    }();
    static const bool head_wmma = [] {
        const char* v = std::getenv("QWR_EXL3_HEAD_WMMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // The draft head is the only TopKTiles caller. It keeps the plain WMMA prefill geometry by
    // default (1940 one-tile CTAs, the same shape the dense head uses): the stage-1 A/B on
    // 61f4a0e measured the weight-stationary variant of this head *slower* at S <= 8, because its
    // 128-row activation tile does 8x the MMA work while the 382 MB trellis sweep is already at
    // DRAM peak. QWR_DFLASH_HEAD_WS=1 re-enables the weight-stationary variant.
    static const bool head_ws = [] {
        const char* v = std::getenv("QWR_DFLASH_HEAD_WS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool smalln_ws_env = [] {
        const char* v = std::getenv("QWR_C14_SMALLN_WS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    const bool ws = n_out == 0 && head_chunks == nullptr &&
                    ((tokens >= ws_min && w.n >= ws_n_min) ||
                     (head_ws && ep.kind == LinearEpilogue::TopKTiles));
    const bool ws32 = smalln_ws_env && !ws && n_out == 0 && head_chunks == nullptr &&
                      ep.kind != LinearEpilogue::TopKTiles && tokens >= ws_min &&
                      w.n >= 256 && w.n < ws_n_min && (w.n % 128) == 0;
    const bool wmma =
        n_out == 0 && !ws && !ws32 &&
        (tokens >= wmma_min || (head_wmma && w.n >= 100000 && tokens >= 2));
    // Row padding is a prefill requirement only. The GEMV path (T <= 8) reads rows [0, tokens) and
    // nothing else, so it pads to `tokens`: the T <= 8 rot_rows used to launch 16 rows of which 15
    // only wrote zeros - 1024 single-warp CTAs and 240 KB of dead stores per GR down call at
    // k = 8192.
    const std::int32_t rows_pad =
        ws ? static_cast<std::int32_t>(round_up(tokens, 128))
           : (ws32 ? static_cast<std::int32_t>(round_up(tokens, 32))
                   : (wmma ? static_cast<std::int32_t>(round_up(tokens, 16)) : tokens));
    auto* xr   = static_cast<std::uint16_t*>(workspace);
    auto* part = reinterpret_cast<float*>(xr + static_cast<std::size_t>(rows_pad) * w.k);

    const dim3 rot_grid(static_cast<unsigned>(w.k / 128), static_cast<unsigned>(rows_pad));

    if constexpr (CB == 2) {
        // mul1 (EXL3 v2 integer-bitrate dense): the tuned master geometry only -- rot_rows ->
        // weight-stationary WMMA prefill (large n, T >= ws_min), plain WMMA prefill (T >= 9), or
        // the staged GEMV + out_had (T <= 8). Every env-gated mcg-only reader/fusion below (sup,
        // sup2, rail, ov2, w18, slice fusions) is skipped, so CB=1 launches are untouched. The
        // slice geometry, kt order and epilogues are the CB=1 ones; only exl3_cb_2<2> differs.
        const bool ws2 = n_out == 0 && head_chunks == nullptr &&
                         ep.kind != LinearEpilogue::TopKTiles && tokens >= ws_min &&
                         w.n >= ws_n_min;
        const bool wmma2 = !ws2 && n_out == 0 && head_chunks == nullptr && tokens >= wmma_min;
        const std::int32_t rows_pad2 =
            ws2 ? static_cast<std::int32_t>(round_up(tokens, 128))
                : (wmma2 ? static_cast<std::int32_t>(round_up(tokens, 16)) : tokens);
        auto* xr2   = static_cast<std::uint16_t*>(workspace);
        auto* part2 = reinterpret_cast<float*>(xr2 + static_cast<std::size_t>(rows_pad2) * w.k);
        const dim3 rot_grid2(static_cast<unsigned>(w.k / 128),
                             static_cast<unsigned>(rows_pad2));
        rot_rows_kernel<<<rot_grid2, 32, 0, stream>>>(x, w.suh, xr2, w.k, tokens);
        if (ws2) {
            static const std::int32_t ws_mode2 = [] {
                const char* v = std::getenv("QWR_EXL3_WS_MODE");
                return v != nullptr ? std::atoi(v) : 3;
            }();
            const dim3 grid(static_cast<unsigned>(w.n / 128),
                            static_cast<unsigned>((rows_pad2 + 127) / 128));
            gemm_prefill_ws_kernel<bits, true, 2><<<grid, kPrefillThreads, 0, stream>>>(
                xr2, w.trellis, w.svh, w.k, w.n, tokens, ep, ws_mode2);
            return;
        }
        if (wmma2) {
            const dim3 grid(static_cast<unsigned>(w.n / 128),
                            static_cast<unsigned>(rows_pad2 / 16));
            gemm_prefill_kernel<bits, 2><<<grid, kPrefillThreads, 0, stream>>>(
                xr2, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
            return;
        }
        launch_gemv<bits, 2>(xr2, tokens, w, part2, stream, n_out);
        launch_out_had(part2, tokens, w, gemv_slices(w.n, w.k), ep, stream, head_chunks, n_out);
        return;
    }

    // QWR_SUP_DENSE=1 (default OFF): T = 2..4 dense verify/GDN projections run as ONE launch, with
    // the H128 input rotate folded into the GEMV workgroups (see gemv_sup_kernel). Gated to the
    // shapes the fold is exact for: a 16-k-tile slice (two whole 128-wide chunks, so the rotate is
    // confined to what the workgroup dots), a 64-column multiple (both warps always live, no
    // divergent __syncthreads) and the untruncated head. Everything else keeps the master launches.
    // QWR_SUP2_DENSE_UINT4=1 (default OFF): the QWR_SUP_DENSE fold with the trellis reader replaced by
    // the uint4 coalesced double-buffered LDS stage (gemv_sup2_kernel). Same grid, same 32-column /
    // 16-k-tile slicing, same folded rotate, same partial plane, so this is a pure reader swap and
    // `part` is bit-identical; the trellis base must be 16-byte aligned for the uint4 form.
    if constexpr (bits >= 4) {   // covers the 4-bit and 6/8-bit dense tensors
        if (sup2_dense_uint4_enabled() && tokens >= 2 && tokens <= 4 && n_out == 0 && !ws && !wmma &&
            (w.n % (kSup2Warps * 32)) == 0 && gemv_kt_per_slice(w.n, w.k) == kSupSliceKt &&
            (reinterpret_cast<std::uintptr_t>(w.trellis) % 16u) == 0) {
            launch_gemv_sup2<bits>(x, tokens, w, part, stream);
            launch_out_had(part, tokens, w, gemv_slices(w.n, w.k), ep, stream, head_chunks, n_out);
            return;
        }
    }
    if constexpr (bits >= 5) {   // dense EXL3 tensors are 6/8-bit; keep the instantiation count small
        if ((sup_dense_enabled() || sup4_dense_all_enabled()) && tokens >= 2 && tokens <= 8 &&
            n_out == 0 && !ws && !wmma && (w.n % (kSupWarps * 32)) == 0) {
            const int per    = gemv_kt_per_slice(w.n, w.k);
            const int slices = gemv_slices(w.n, w.k);
            if (per == kSupSliceKt) {
                launch_gemv_sup<bits, 2>(x, tokens, w, part, stream);
                launch_out_had(part, tokens, w, slices, ep, stream, head_chunks, n_out);
                return;
            }
            // QWR_SUP4_DENSE_ALL=1 (default OFF): extends the folded rotate + 32-col GEMV to the
            // 80+ largest dense projections that QWR_SUP_DENSE skipped (30x GDN qkv, 10x QSA q,
            // 30x GDN out, 10x QSA o, PLE key = 720 MB/rd + 80 rot_rows launches). Uses a 4-chunk
            // (32 k-tile, 4 KB LDS) slice when k is divisible by 512 and slices_use <= slices.
            if (sup4_dense_all_enabled()) {
                const int kt_total = w.k >> 4;
                const int sl32     = kt_total / kSupWideSliceKt;
                if (per == kSupWideSliceKt ||
                    (per > kSupSliceKt && per < kSupWideSliceKt &&
                     (kt_total % kSupWideSliceKt) == 0 && sl32 >= 1 && sl32 <= slices)) {
                    launch_gemv_sup<bits, 4>(x, tokens, w, part, stream, kSupWideSliceKt, sl32);
                    launch_out_had(part, tokens, w, sl32, ep, stream, head_chunks, n_out);
                    return;
                }
            }
        }
    }

    static const bool split = std::getenv("QWR_EXL3_SPLIT") != nullptr;
    static hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    if (split && ev0 == nullptr) {
        (void)hipEventCreate(&ev0);
        (void)hipEventCreate(&ev1);
        (void)hipEventCreate(&ev2);
    }
    if (split) (void)hipEventRecord(ev0, stream);
    rot_rows_kernel<<<rot_grid, 32, 0, stream>>>(x, w.suh, xr, w.k, tokens);
    if (split) (void)hipEventRecord(ev1, stream);

    if (ws32) {
        const dim3 grid(static_cast<unsigned>(w.n / 128),
                        static_cast<unsigned>((rows_pad + 31) / 32));
        gemm_prefill_ws32_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
            xr, w.trellis, w.svh, w.k, w.n, tokens, ep);
        return;
    }
    if (ws) {
        static const std::int32_t ws_mode = [] {
            const char* v = std::getenv("QWR_EXL3_WS_MODE");
            return v != nullptr ? std::atoi(v) : 3;
        }();
        static const bool c14_ws_u2 = [] {
            const char* v = std::getenv("QWR_C14_WS_U2");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        const dim3 grid(static_cast<unsigned>(w.n / 128),
                        static_cast<unsigned>((rows_pad + 127) / 128));
        if (c14_ws_u2) {
            gemm_prefill_ws_kernel<bits, true><<<grid, kPrefillThreads, 0, stream>>>(
                xr, w.trellis, w.svh, w.k, w.n, tokens, ep, ws_mode);
        } else {
            gemm_prefill_ws_kernel<bits, false><<<grid, kPrefillThreads, 0, stream>>>(
                xr, w.trellis, w.svh, w.k, w.n, tokens, ep, ws_mode);
        }
        if (split) {
            (void)hipEventRecord(ev2, stream);
            (void)hipStreamSynchronize(stream);
            float r = 0, g = 0;
            (void)hipEventElapsedTime(&r, ev0, ev1);
            (void)hipEventElapsedTime(&g, ev1, ev2);
            std::printf("[split] k=%d n=%d T=%d rot=%.3f gemm=%.3f ms\n", w.k, w.n, tokens, r, g);
        }
        return;
    }
    if constexpr (bits >= 5) {
        const int hmode = sup4_head_mode();
        if (hmode > 0 && !ws && w.n >= 100000 && tokens >= 1 && tokens <= 4) {
            const bool deep4 = (hmode >= 3);
            const bool do_shortlist = (hmode == 2 || hmode == 4);
            const bool is_verify = (n_out == 0 && tokens >= 2);
            const bool is_short  = (do_shortlist && n_out > 0 && (n_out % 128) == 0 && tokens == 1);
            if (is_verify || is_short) {
                const std::int32_t ncols = n_out > 0 ? n_out : w.n;
                launch_lm_head_sup4<bits>(xr, tokens, w, ncols, ep, head_chunks,
                                          /*non_temporal=*/is_verify, deep4, stream);
                return;
            }
        }
    }
    if (wmma) {
        const dim3 grid(static_cast<unsigned>(w.n / 128),
                        static_cast<unsigned>(rows_pad / 16));
        // W12 RAIL VERHEAD (default OFF): the T = 2..8 whole-head verify swaps the latency-bound
        // gemm_prefill_kernel (one 192 B fetch, then one MMA, 128 times) for the four-deep
        // non-temporal streaming variant. Same tile, same kt order, same mma order -> the logits
        // are bit-identical; only when the fetch is issued changes. head_chunks != nullptr (the
        // fused argmax head) keeps the master kernel, as does every prefill (tokens >= 9).
        const int w18m = w18_head_mode();
        if constexpr (bits == 6) {
            if (w18m == 4 && tokens >= 2 && tokens <= 8 && w.n >= 100000) {
                gemm_prefill_w18_direct_kernel<6><<<grid, kPrefillThreads, 0, stream>>>(
                    xr, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
                return;
            }
        }
        if constexpr (bits >= 5) {
            if ((w18m == 1 || w18m == 2) && tokens >= 2 && tokens <= 8 && w.n >= 100000) {
                gemm_prefill_w18_head_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
                    xr, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
                return;
            }
        }
        static const bool rail_u2 = [] {
            const char* v = std::getenv("QWR_SUP4_RAIL_U2");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if constexpr (bits >= 5) {
            if (rail_u2 && tokens >= 2 && tokens <= 8 && w.n >= 100000) {
                gemm_prefill_rail_u2_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
                    xr, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
                return;
            }
        }
        if constexpr (bits >= 5) {
            static const bool rail_u4 = [] {
                const char* v = std::getenv("QWR_SUP9_VERIFY_HEAD_U4");
                return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
            }();
            if (rail_u4 && tokens >= 2 && tokens <= 8 && head_chunks == nullptr && w.n >= 100000 &&
                ((8 * bits) % 4) == 0) {
                gemm_prefill_rail_u4_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
                    xr, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
                return;
            }
        }
        static const bool rail_verhead = [] {
            const char* v = std::getenv("QWR_W12_RAIL_VERHEAD");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (rail_verhead && tokens >= 2 && tokens <= 8 && head_chunks == nullptr) {
            gemm_prefill_rail_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(
                xr, w.trellis, w.svh, w.k, w.n, tokens, ep, head_chunks);
            return;
        }
        gemm_prefill_kernel<bits><<<grid, kPrefillThreads, 0, stream>>>(xr, w.trellis, w.svh, w.k,
                                                                       w.n, tokens, ep, head_chunks);
        return;
    }

    const int slices = gemv_slices(w.n, w.k);
    if constexpr (bits >= 5) {
        static const bool shorthead_fuse = [] {
            const char* v = std::getenv("QWR_SUP9_SHORTHEAD_FUSE");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (shorthead_fuse && tokens == 1 && slices == 1 && n_out > 0 && (n_out % 128) == 0 &&
            head_chunks == nullptr) {
            const unsigned blocks = static_cast<unsigned>(n_out / 128);
            const int w18m = w18_head_mode();
            const bool w18 = (w18m == 1 || w18m == 3);
            if constexpr (bits == 6 || bits == 8) {
                if (w18) {
                    gemv_pair_had_t1_kernel<bits, 4, true><<<blocks, 256, 0, stream>>>(
                        xr, w.trellis, w.svh, w.k, w.n, ep);
                    return;
                }
            }
            gemv_pair_had_t1_kernel<bits, 3, false><<<blocks, 256, 0, stream>>>(
                xr, w.trellis, w.svh, w.k, w.n, ep);
            return;
        }
        static const bool slice2_out = [] {
            const char* v = std::getenv("QWR_SUP11_SLICE2_OUT");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (slice2_out && slices >= 4 && w.n == 2048 && w.k == 4096 && tokens >= 2 && tokens <= 6 &&
            n_out == 0 && head_chunks == nullptr) {
            const dim3 grid(static_cast<unsigned>(w.n / 128), 4u);
            switch (tokens) {
            case 2: gemv_rows_had_s4_kernel<bits, 2><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, part, ep); return;
            case 3: gemv_rows_had_s4_kernel<bits, 3><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, part, ep); return;
            case 4: gemv_rows_had_s4_kernel<bits, 4><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, part, ep); return;
            case 5: gemv_rows_had_s4_kernel<bits, 5><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, part, ep); return;
            default: gemv_rows_had_s4_kernel<bits, 6><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, part, ep); return;
            }
        }
        static const bool slice1_fuse = [] {
            const char* v = std::getenv("QWR_SUP8_SLICE1_FUSE");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (slice1_fuse && (slices == 1 || (slices <= 2 && w.n >= 4096 && w.k == 2048)) &&
            tokens >= 2 && tokens <= 8 && n_out == 0 && head_chunks == nullptr &&
            ep.kind != LinearEpilogue::TopKTiles && (w.n % 128) == 0) {
            const unsigned blocks = static_cast<unsigned>(w.n / 128);
            switch (tokens) {
            case 2: gemv_rows_had_kernel<bits, 2><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            case 3: gemv_rows_had_kernel<bits, 3><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            case 4: gemv_rows_had_kernel<bits, 4><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            case 5: gemv_rows_had_kernel<bits, 5><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            case 6: gemv_rows_had_kernel<bits, 6><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            case 7: gemv_rows_had_kernel<bits, 7><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            default: gemv_rows_had_kernel<bits, 8><<<blocks, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k, w.n, ep); return;
            }
        }
    }
    launch_gemv<bits>(xr, tokens, w, part, stream, n_out);
    launch_out_had(part, tokens, w, slices, ep, stream, head_chunks, n_out);
}

template <int bits>
void launch_reconstruct(const Exl3Weight& w, std::uint16_t* out, std::int32_t n_offset,
                        std::int32_t n_count, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_count / 128), static_cast<unsigned>(w.k / 128));
    reconstruct_block_kernel<bits><<<grid, 256, 0, stream>>>(w.trellis, w.suh, w.svh, out, w.n,
                                                             n_offset, n_count);
}

}  // namespace

Exl3Weight Exl3Experts::gate_of(std::int32_t e) const {
    return Exl3Weight{gate.trellis + static_cast<std::size_t>(e) * gate_trellis_stride,
                      gate.suh + static_cast<std::size_t>(e) * gate_suh_stride,
                      gate.svh + static_cast<std::size_t>(e) * gate_svh_stride, gate.k_bits,
                      gate.n, gate.k, gate.mul1, gate.half_k};
}

Exl3Weight Exl3Experts::up_of(std::int32_t e) const {
    return Exl3Weight{up.trellis + static_cast<std::size_t>(e) * up_trellis_stride,
                      up.suh + static_cast<std::size_t>(e) * up_suh_stride,
                      up.svh + static_cast<std::size_t>(e) * up_svh_stride, up.k_bits, up.n,
                      up.k, up.mul1, up.half_k};
}

Exl3Weight Exl3Experts::down_of(std::int32_t e) const {
    return Exl3Weight{down.trellis + static_cast<std::size_t>(e) * down_trellis_stride,
                      down.suh + static_cast<std::size_t>(e) * down_suh_stride,
                      down.svh + static_cast<std::size_t>(e) * down_svh_stride, down.k_bits,
                      down.n, down.k, down.mul1, down.half_k};
}

namespace {

void fill_strides(Exl3Experts& ex, std::size_t g_t, std::size_t u_t, std::size_t d_t, std::size_t g_su,
                  std::size_t u_su, std::size_t d_su, std::size_t g_sv, std::size_t u_sv,
                  std::size_t d_sv) {
    ex.gate_trellis_stride = g_t;
    ex.up_trellis_stride   = u_t;
    ex.down_trellis_stride = d_t;
    ex.gate_suh_stride     = g_su;
    ex.up_suh_stride       = u_su;
    ex.down_suh_stride     = d_su;
    ex.gate_svh_stride     = g_sv;
    ex.up_svh_stride       = u_sv;
    ex.down_svh_stride     = d_sv;
}

}  // namespace

Exl3Experts exl3_experts_interleaved(const Exl3Weight& gate0, const Exl3Weight& up0,
                                     const Exl3Weight& down0, std::int32_t experts) {
    Exl3Experts ex{};
    ex.gate    = gate0;
    ex.up      = up0;
    ex.down    = down0;
    ex.experts = experts;
    const std::size_t gt = exl3_trellis_elems(gate0), ut = exl3_trellis_elems(up0),
                      dt = exl3_trellis_elems(down0);
    const std::size_t total = gt + ut + dt;
    fill_strides(ex, total, total, total, static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.k + up0.k + down0.k),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n),
                 static_cast<std::size_t>(gate0.n + up0.n + down0.n));
    // The up / down views live inside the same expert slot.
    ex.up.trellis   = gate0.trellis + gt;
    ex.down.trellis = gate0.trellis + gt + ut;
    ex.up.suh       = gate0.suh + gate0.k;
    ex.down.suh     = gate0.suh + gate0.k + up0.k;
    ex.up.svh       = gate0.svh + gate0.n;
    ex.down.svh     = gate0.svh + gate0.n + up0.n;
    return ex;
}

Exl3Experts exl3_experts_separate(const Exl3Weight& gate0, const Exl3Weight& up0,
                                  const Exl3Weight& down0, std::int32_t experts) {
    Exl3Experts ex{};
    ex.gate    = gate0;
    ex.up      = up0;
    ex.down    = down0;
    ex.experts = experts;
    fill_strides(ex, exl3_trellis_elems(gate0), exl3_trellis_elems(up0), exl3_trellis_elems(down0),
                 static_cast<std::size_t>(gate0.k), static_cast<std::size_t>(up0.k),
                 static_cast<std::size_t>(down0.k), static_cast<std::size_t>(gate0.n),
                 static_cast<std::size_t>(up0.n), static_cast<std::size_t>(down0.n));
    return ex;
}

void exl3_had128(const Bf16* x, std::int32_t rows, std::int32_t k, const __half* suh,
                 std::uint16_t* out, hipStream_t stream) {
    if (rows <= 0) return;
    if ((k % 128) != 0) throw std::invalid_argument("exl3_had128: k must be a multiple of 128");
    const std::int32_t rows_pad = static_cast<std::int32_t>(round_up(rows, 16));
    const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(rows_pad));
    rot_rows_kernel<<<grid, 32, 0, stream>>>(x, suh, out, k, rows);
}

std::size_t exl3_linear_workspace_bytes(const Exl3Weight& w, std::int32_t max_tokens) {
    if (max_tokens <= 0 || w.k <= 0 || w.n <= 0) return 0;
    // Integer-bitrate mul1 weights run the same tuned launches as mcg (CB-templated), so the
    // workspace layout is the mcg one: xr padded to 128 rows for the weight-stationary prefill,
    // plus the fp32 GEMV slice planes for T <= 8. (Half-integer weights never reach here.)
    // The weight-stationary prefill path rounds tokens to 128; always reserve that much.
    const std::int32_t rows_pad = static_cast<std::int32_t>(round_up(max_tokens, 128));
    std::size_t bytes = static_cast<std::size_t>(rows_pad) * w.k * sizeof(std::uint16_t);
    bytes             = (bytes + 255) & ~static_cast<std::size_t>(255);
    if (max_tokens <= 8) {
        bytes += static_cast<std::size_t>(gemv_slices(w.n, w.k)) * max_tokens * w.n * sizeof(float);
    }
    return bytes;
}

void exl3_reconstruct_f16(const Exl3Weight& w, std::uint16_t* out, std::int32_t n_offset,
                          std::int32_t n_count, hipStream_t stream) {
    check_weight(w, "exl3_reconstruct_f16");
    if (out == nullptr) throw std::invalid_argument("exl3_reconstruct_f16: null output");
    if (n_offset < 0 || (n_offset % 128) != 0 || n_count <= 0 || (n_count % 128) != 0 ||
        n_offset + n_count > w.n) {
        throw std::invalid_argument("exl3_reconstruct_f16: bad column slice");
    }
    switch (w.k_bits) {
    case 1: launch_reconstruct<1>(w, out, n_offset, n_count, stream); break;
    case 2: launch_reconstruct<2>(w, out, n_offset, n_count, stream); break;
    case 3: launch_reconstruct<3>(w, out, n_offset, n_count, stream); break;
    case 4: launch_reconstruct<4>(w, out, n_offset, n_count, stream); break;
    case 5: launch_reconstruct<5>(w, out, n_offset, n_count, stream); break;
    case 6: launch_reconstruct<6>(w, out, n_offset, n_count, stream); break;
    case 7: launch_reconstruct<7>(w, out, n_offset, n_count, stream); break;
    default: launch_reconstruct<8>(w, out, n_offset, n_count, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_reconstruct_f16: launch failed");
}

void exl3_linear(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                 const LinearEpilogueParams& ep, void* workspace, std::size_t workspace_bytes,
                 hipStream_t stream) {
    if (tokens <= 0) return;
    if (w.half_k) {
        throw std::runtime_error("exl3_linear: half-integer dense trellis is not supported");
    }
    if (w.mul1 && !mul1_tuned_bits(w)) {
        // Integer-bitrate mul1 outside the compiled 4/5/6-bit set: legacy path (throws, as before).
        exl3_v2_linear(x, tokens, w, ep, workspace, workspace_bytes, stream);
        return;
    }
    check_dense_weight(w, "exl3_linear");
    check_epilogue(ep.kind, "exl3_linear");
    if (x == nullptr || ep.out == nullptr) throw std::invalid_argument("exl3_linear: null buffer");
    if (ep.kind == LinearEpilogue::GrWrite && ep.inj == nullptr) {
        throw std::invalid_argument("exl3_linear: GrWrite needs inj");
    }
    const std::size_t need = exl3_linear_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_linear: workspace too small");
    }

    if (w.mul1) {
        switch (w.k_bits) {
        case 4: launch_dense<4, 2>(x, tokens, w, ep, workspace, stream); break;
        case 5: launch_dense<5, 2>(x, tokens, w, ep, workspace, stream); break;
        default: launch_dense<6, 2>(x, tokens, w, ep, workspace, stream); break;
        }
        if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_linear: launch failed");
        return;
    }
    switch (w.k_bits) {
    case 1: launch_dense<1>(x, tokens, w, ep, workspace, stream); break;
    case 2: launch_dense<2>(x, tokens, w, ep, workspace, stream); break;
    case 3: launch_dense<3>(x, tokens, w, ep, workspace, stream); break;
    case 4: launch_dense<4>(x, tokens, w, ep, workspace, stream); break;
    case 5: launch_dense<5>(x, tokens, w, ep, workspace, stream); break;
    case 6: launch_dense<6>(x, tokens, w, ep, workspace, stream); break;
    case 7: launch_dense<7>(x, tokens, w, ep, workspace, stream); break;
    default: launch_dense<8>(x, tokens, w, ep, workspace, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_linear: launch failed");
}

// QWR_W12_MOON_SHORTHEAD: StoreF32 dense projection over a 128-multiple prefix of the output
// columns. Same kernels, same k-slice split, same H128/svh order as exl3_linear, only the
// launched column count shrinks, so every written value is bit-identical to the full launch. The
// caller already owns the full-width workspace (checked here against the untruncated w.n).
void exl3_linear_cols(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                      std::int32_t n_cols, const LinearEpilogueParams& ep, void* workspace,
                      std::size_t workspace_bytes, hipStream_t stream) {
    if (tokens <= 0) return;
    if (w.half_k) {
        throw std::runtime_error("exl3_linear_cols: half-integer dense trellis unsupported");
    }
    if (w.mul1 && !mul1_tuned_bits(w)) {
        if (tokens > 8 || n_cols <= 0 || (n_cols % 128) != 0 || n_cols > w.n) {
            throw std::invalid_argument("exl3_linear_cols: bad geometry");
        }
        exl3_v2_linear(x, tokens, w, ep, workspace, workspace_bytes, stream, n_cols);
        return;
    }
    check_dense_weight(w, "exl3_linear_cols");
    check_epilogue(ep.kind, "exl3_linear_cols");
    if (x == nullptr || ep.out == nullptr) {
        throw std::invalid_argument("exl3_linear_cols: null buffer");
    }
    if (tokens > 8) {
        throw std::invalid_argument("exl3_linear_cols: tokens must be in [1, 8]");
    }
    if (n_cols <= 0 || (n_cols % 128) != 0 || n_cols > w.n) {
        throw std::invalid_argument("exl3_linear_cols: n_cols must be a 128-multiple of the head");
    }
    const std::size_t need = exl3_linear_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_linear_cols: workspace too small");
    }
    if (w.mul1) {
        switch (w.k_bits) {
        case 4: launch_dense<4, 2>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
        case 5: launch_dense<5, 2>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
        default: launch_dense<6, 2>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_linear_cols: launch failed");
        }
        return;
    }
    switch (w.k_bits) {
    case 1: launch_dense<1>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 2: launch_dense<2>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 3: launch_dense<3>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 4: launch_dense<4>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 5: launch_dense<5>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 6: launch_dense<6>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    case 7: launch_dense<7>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    default: launch_dense<8>(x, tokens, w, ep, workspace, stream, nullptr, n_cols); break;
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_linear_cols: launch failed");
    }
}

std::size_t exl3_head_chunk_count(const Exl3Weight& w) {
    check_dense_weight(w, "exl3_head_chunk_count");
    return static_cast<std::size_t>(w.n >> 7);
}

std::size_t exl3_dense_argmax_workspace_bytes(const Exl3Weight& w, std::int32_t tokens) {
    if (tokens <= 0 || w.k <= 0 || w.n <= 0) return 0;
    return exl3_linear_workspace_bytes(w, tokens);
}

void exl3_dense_argmax(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                       Exl3HeadChunk* chunks, void* workspace, std::size_t workspace_bytes,
                       hipStream_t stream) {
    if (tokens <= 0) return;
    check_dense_weight(w, "exl3_dense_argmax");
    if (tokens > 8) throw std::invalid_argument("exl3_dense_argmax: tokens must be in [1, 8]");
    if (w.mul1 && !mul1_tuned_bits(w)) {
        throw std::runtime_error("exl3_dense_argmax: mul1 bitrate not compiled (4/5/6 only)");
    }
    if (x == nullptr || chunks == nullptr) {
        throw std::invalid_argument("exl3_dense_argmax: null buffer");
    }
    const std::size_t need = exl3_dense_argmax_workspace_bytes(w, tokens);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("exl3_dense_argmax: workspace too small");
    }
    // The epilogue kind is unused (the chunk epilogue owns the store), but launch_dense still
    // branches on the geometry the same way exl3_linear(StoreF32) does, so the values are identical.
    const LinearEpilogueParams ep = linear_store_f32(nullptr);
    if (w.mul1) {
        switch (w.k_bits) {
        case 4: launch_dense<4, 2>(x, tokens, w, ep, workspace, stream, chunks); break;
        case 5: launch_dense<5, 2>(x, tokens, w, ep, workspace, stream, chunks); break;
        default: launch_dense<6, 2>(x, tokens, w, ep, workspace, stream, chunks); break;
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_dense_argmax: launch failed");
        }
        return;
    }
    switch (w.k_bits) {
    case 1: launch_dense<1>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 2: launch_dense<2>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 3: launch_dense<3>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 4: launch_dense<4>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 5: launch_dense<5>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 6: launch_dense<6>(x, tokens, w, ep, workspace, stream, chunks); break;
    case 7: launch_dense<7>(x, tokens, w, ep, workspace, stream, chunks); break;
    default: launch_dense<8>(x, tokens, w, ep, workspace, stream, chunks); break;
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_dense_argmax: launch failed");
    }
}

namespace {
__device__ unsigned int g_dense_out8_arrive[64];
template <int Tokens>
__global__ __launch_bounds__(256) void gemv_rows_had_s8_cb2_kernel(
    const std::uint16_t* __restrict__ xr, const std::uint16_t* __restrict__ trellis,
    const __half* __restrict__ svh, std::int32_t k, std::int32_t n, float* __restrict__ part,
    LinearEpilogueParams ep, bool tri = false) {
    static_assert(Tokens >= 2 && Tokens <= 6);
    constexpr int bits = 5;
    constexpr int kWords = 8 * bits;
    constexpr int kSlices = 8;
    constexpr int D = 2;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int colblk = static_cast<int>(blockIdx.x);
    const int slice = static_cast<int>(blockIdx.y);
    const int col0 = colblk * 128;
    const int ntile = colblk * 8 + warp;
    const int g = lane >> 2;
    const int a = lane & 3;
    const int ntiles = n >> 4;
    const int kt_total = k >> 4;
    const int kt_per = kt_total / kSlices;
    const int kt_begin = slice * kt_per;
    const int kt_end = kt_begin + kt_per;
    float acc[Tokens][2];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) acc[t][0] = acc[t][1] = 0.0f;
    auto dot = [&](int kt, const __half2 (&f)[4]) {
        const int kbase = kt * 16 + 2 * a;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const __half* xrow = reinterpret_cast<const __half*>(xr) +
                                 static_cast<std::size_t>(t) * k + kbase;
            const __half2 xa = *reinterpret_cast<const __half2*>(xrow);
            const __half2 xb = *reinterpret_cast<const __half2*>(xrow + 8);
            acc[t][0] = __builtin_amdgcn_fdot2(f[0], xa, acc[t][0], false);
            acc[t][0] = __builtin_amdgcn_fdot2(f[1], xb, acc[t][0], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[2], xa, acc[t][1], false);
            acc[t][1] = __builtin_amdgcn_fdot2(f[3], xb, acc[t][1], false);
        }
    };
    const u32* tbase = reinterpret_cast<const u32*>(trellis);
    const std::size_t tile_stride = static_cast<std::size_t>(ntiles) * kWords;
    const u32* tile0 = tbase + (static_cast<std::size_t>(kt_begin) * ntiles + ntile) * kWords;
    const u32* last = tile0 + static_cast<std::size_t>(kt_per - 1) * tile_stride;
    const u32* tp = tile0;
    uint2 V[D];
    if (tri) {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh  = 80 - o0 - 7 * bits;
        const int kp   = p >> 1;
        const int kq   = q >> 1;
        const int pairs = kWords >> 1;
        const int load_lane = lane < pairs ? lane : 0;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            field_frags_5_cb2(w0, w1, w2, qsh, f);
        };
        const u32* tp = tile0;
        uint2 V[D];
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
        }
        const std::size_t tri_strideD = static_cast<std::size_t>(D) * tile_stride;
        std::size_t tri_pre[D];
#pragma unroll
        for (int d = 0; d < D; ++d) tri_pre[d] = static_cast<std::size_t>(D + d) * tile_stride;
        int kt = kt_begin;
        for (; kt + 2 * D <= kt_end; kt += D) {
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const u32* src = tp + tri_pre[d];
                const uint2 Vn = *reinterpret_cast<const uint2*>(src + 2 * load_lane);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += tri_strideD;
        }
#pragma unroll
        for (int d = 0; d < D; ++d) {
            if (kt < kt_end) {
                __half2 f[4];
                frags(V[d], f);
                dot(kt, f);
                ++kt;
            }
        }
        if (kt < kt_end) {
            tp += tri_strideD;
            for (; kt < kt_end; ++kt) {
                const uint2 Vv = *reinterpret_cast<const uint2*>(tp + 2 * load_lane);
                __half2 f[4];
                frags(Vv, f);
                dot(kt, f);
                tp += tile_stride;
            }
        }
    } else {
        const int at = lane * 8 * bits + bits - 16;
        const int r0 = at >> 5;
        const int o0 = at & 31;
        int p = r0 & ~1;
        if (p < 0) p += kWords;
        int q = p + 2;
        if (q >= kWords) q -= kWords;
        const bool odd = (r0 & 1) != 0;
        const int qsh = 80 - o0 - 7 * bits;
        const int kp = p >> 1, kq = q >> 1, pairs = kWords >> 1;
        auto frags = [&](uint2 v, __half2 (&f)[4]) {
            uint2 av, bv;
            shfl_tile_window(v, kp, kq, av, bv);
            const u32 w0 = odd ? av.y : av.x;
            const u32 w1 = odd ? bv.x : av.y;
            const u32 w2 = odd ? bv.y : bv.x;
            u32 fw[3];
            dword_field_words(w0, w1, w2, qsh, fw);
            dword_field_frags<bits, 2>(fw, f);
        };
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const u32* src = tp + static_cast<std::size_t>(d) * tile_stride;
            if (src > last) src = last;
            V[d] = tile_pair_load(src, lane, pairs);
        }
        int kt = kt_begin;
        for (; kt + D <= kt_end; kt += D) {
            const int lim = kt_end - 1 - kt;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const int pd = (D + d) <= lim ? (D + d) : lim;
                const u32* src = tp + static_cast<std::size_t>(pd) * tile_stride;
                const uint2 Vn = tile_pair_load(src, lane, pairs);
                __half2 f[4];
                frags(V[d], f);
                dot(kt + d, f);
                V[d] = Vn;
            }
            tp += static_cast<std::size_t>(D) * tile_stride;
        }
        for (; kt < kt_end; ++kt) {
            const uint2 Vv = tile_pair_load(tp, lane, pairs);
            __half2 f[4];
            frags(Vv, f);
            dot(kt, f);
            tp += tile_stride;
        }
    }
    const std::size_t sstride = static_cast<std::size_t>(Tokens) * n;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        acc[t][0] += dpp_xor1(acc[t][0]);
        acc[t][0] += dpp_xor2(acc[t][0]);
        acc[t][1] += dpp_xor1(acc[t][1]);
        acc[t][1] += dpp_xor2(acc[t][1]);
        if (a == 0) {
            float* dst = part + static_cast<std::size_t>(slice) * sstride +
                         static_cast<std::size_t>(t) * n + col0 + warp * 16 + g;
            dst[0] = acc[t][0];
            dst[8] = acc[t][1];
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0)
        is_last = (atomicInc(&g_dense_out8_arrive[colblk], kSlices - 1u) == (kSlices - 1u)) ? 1 : 0;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp < Tokens) {
        const int t = warp;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* p0 = part + static_cast<std::size_t>(t) * n + col0 + lane * 4;
#pragma unroll
        for (int s = 0; s < kSlices; ++s) {
            const float* ps = p0 + static_cast<std::size_t>(s) * sstride;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += ps[i];
        }
        exl3::had128_wave_scaled(v, lane);
        const __half* sv = svh + col0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = col0 + lane * 4 + i;
            epi_store(ep, n, c, t, v[i] * __half2float(sv[lane * 4 + i]));
        }
    }
}

}  // namespace

bool exl3_dense_gemv_had8_supported(const Exl3Weight& w, std::int32_t tokens) {
    return tokens >= 2 && tokens <= 6 && w.mul1 && !w.half_k && w.k_bits == 5 &&
           w.k == 4096 && w.n == 2048 && w.trellis && w.suh && w.svh &&
           gemv_kt_per_slice(w.n, w.k) == 32 && gemv_slices(w.n, w.k) == 8;
}

void exl3_dense_gemv_had8(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                          const LinearEpilogueParams& ep, float* part, hipStream_t stream) {
    if (!exl3_dense_gemv_had8_supported(w, tokens) || xr == nullptr || part == nullptr) {
        throw std::invalid_argument("exl3_dense_gemv_had8: unsupported shape/pointers");
    }
    const dim3 grid(static_cast<unsigned>(w.n / 128), 8u);
#define QWR_DENSE_HAD8(Tok)                                                                   \
    gemv_rows_had_s8_cb2_kernel<Tok><<<grid, 256, 0, stream>>>(xr, w.trellis, w.svh, w.k,     \
                                                               w.n, part, ep, dense_fast_enabled())
    switch (tokens) {
    case 2: QWR_DENSE_HAD8(2); break;
    case 3: QWR_DENSE_HAD8(3); break;
    case 4: QWR_DENSE_HAD8(4); break;
    case 5: QWR_DENSE_HAD8(5); break;
    default: QWR_DENSE_HAD8(6); break;
    }
#undef QWR_DENSE_HAD8
    if (hipGetLastError() != hipSuccess)
        throw std::runtime_error("exl3_dense_gemv_had8: launch failed");
}

bool exl3_dense_linear_had8(const Bf16* x, std::int32_t tokens, const Exl3Weight& w,
                            const LinearEpilogueParams& ep, void* workspace,
                            std::size_t workspace_bytes, hipStream_t stream) {
    if (!exl3_dense_gemv_had8_supported(w, tokens) || x == nullptr || workspace == nullptr)
        return false;
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    const std::size_t xr_b = align256(static_cast<std::size_t>(tokens) * w.k * 2u);
    const std::size_t part_b = static_cast<std::size_t>(8) * tokens * w.n * sizeof(float);
    if (xr_b + part_b > workspace_bytes) return false;
    auto* base = static_cast<std::uint8_t*>(workspace);
    auto* xr = reinterpret_cast<std::uint16_t*>(base);
    auto* part = reinterpret_cast<float*>(base + xr_b);
    const dim3 rgrid(static_cast<unsigned>(w.k / 128), static_cast<unsigned>(tokens));
    rot_rows_kernel<<<rgrid, 32, 0, stream>>>(x, w.suh, xr, w.k, tokens);
    if (hipGetLastError() != hipSuccess) return false;
    exl3_dense_gemv_had8(xr, tokens, w, ep, part, stream);
    return true;
}

namespace {

void check_staged(const Exl3Weight& w, std::int32_t tokens, const char* what) {
    if (tokens <= 0 || tokens > 8) {
        throw std::invalid_argument(std::string(what) + ": tokens must be in [1, 8]");
    }
    check_dense_weight(w, what);
}

}  // namespace

std::size_t exl3_dense_xr_bytes(const Exl3Weight& w, std::int32_t tokens) {
    check_staged(w, tokens, "exl3_dense_xr_bytes");
    // GEMV path: rows_pad == tokens (only rows [0, tokens) are read; the prefill paths keep their
    // own 16/128-row padding inside launch_dense).
    return static_cast<std::size_t>(tokens) * w.k * sizeof(std::uint16_t);
}

std::size_t exl3_dense_part_bytes(const Exl3Weight& w, std::int32_t tokens) {
    check_staged(w, tokens, "exl3_dense_part_bytes");
    return static_cast<std::size_t>(gemv_slices(w.n, w.k)) * tokens * w.n * sizeof(float);
}

std::int32_t exl3_dense_slices(const Exl3Weight& w) {
    check_dense_weight(w, "exl3_dense_slices");
    return gemv_slices(w.n, w.k);
}

void exl3_dense_gemv(const std::uint16_t* xr, std::int32_t tokens, const Exl3Weight& w,
                     float* part, hipStream_t stream) {
    check_staged(w, tokens, "exl3_dense_gemv");
    if (xr == nullptr || part == nullptr) {
        throw std::invalid_argument("exl3_dense_gemv: null buffer");
    }
    if (w.mul1) {
        if (!mul1_tuned_bits(w)) {
            throw std::runtime_error("exl3_dense_gemv: mul1 bitrate not compiled (4/5/6 only)");
        }
        switch (w.k_bits) {
        case 4: launch_gemv<4, 2>(xr, tokens, w, part, stream); break;
        case 5: launch_gemv<5, 2>(xr, tokens, w, part, stream); break;
        default: launch_gemv<6, 2>(xr, tokens, w, part, stream); break;
        }
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("exl3_dense_gemv: launch failed");
        }
        return;
    }
    switch (w.k_bits) {
    case 1: launch_gemv<1>(xr, tokens, w, part, stream); break;
    case 2: launch_gemv<2>(xr, tokens, w, part, stream); break;
    case 3: launch_gemv<3>(xr, tokens, w, part, stream); break;
    case 4: launch_gemv<4>(xr, tokens, w, part, stream); break;
    case 5: launch_gemv<5>(xr, tokens, w, part, stream); break;
    case 6: launch_gemv<6>(xr, tokens, w, part, stream); break;
    case 7: launch_gemv<7>(xr, tokens, w, part, stream); break;
    default: launch_gemv<8>(xr, tokens, w, part, stream); break;
    }
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("exl3_dense_gemv: launch failed");
}

void exl3_dense_out_had(const float* part, std::int32_t tokens, const Exl3Weight& w,
                        const LinearEpilogueParams& ep, hipStream_t stream) {
    check_staged(w, tokens, "exl3_dense_out_had");
    check_epilogue(ep.kind, "exl3_dense_out_had");
    if (part == nullptr || ep.out == nullptr) {
        throw std::invalid_argument("exl3_dense_out_had: null buffer");
    }
    launch_out_had(part, tokens, w, gemv_slices(w.n, w.k), ep, stream);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_dense_out_had: launch failed");
    }
}

// ------------------------------------------------------------------- shared-expert T=1 fusion
// Fixed layout: every offset below is already a multiple of 256, so the workspace carve can hand
// this block out whole and make_exl3_shared_t1_workspace only adds the base pointer.
namespace {
constexpr std::size_t kStMaxT       = 8;  // covers T = 1..8 (1.6 MB total, 256-byte aligned)
constexpr std::size_t kSt1XrBytes   = kStMaxT * std::size_t(dims::kHidden) * sizeof(std::uint16_t);
constexpr std::size_t kSt1DnBytes   = kStMaxT * std::size_t(dims::kSharedInter) * sizeof(std::uint16_t);
constexpr std::size_t kSt1GuPlane   = kStMaxT * 32 * std::size_t(dims::kSharedInter) * sizeof(float);
constexpr std::size_t kSt1DnPlane   = kStMaxT * 8 * std::size_t(dims::kHidden) * sizeof(float);
constexpr std::size_t kSt1XrGateOff = 0;
constexpr std::size_t kSt1XrUpOff   = kSt1XrGateOff + kSt1XrBytes;
constexpr std::size_t kSt1XrDownOff = kSt1XrUpOff + kSt1XrBytes;
constexpr std::size_t kSt1PartGuOff = kSt1XrDownOff + kSt1DnBytes;
constexpr std::size_t kSt1PartDnOff = kSt1PartGuOff + 2 * kSt1GuPlane;
constexpr std::size_t kSt1CtrOff    = kSt1PartDnOff + kSt1DnPlane;
constexpr std::size_t kSt1Bytes     = kSt1CtrOff + 256;
static_assert((kSt1XrUpOff % 256) == 0 && (kSt1XrDownOff % 256) == 0 &&
                  (kSt1PartGuOff % 256) == 0 && (kSt1PartDnOff % 256) == 0 &&
                  (kSt1CtrOff % 256) == 0,
              "shared T=1..4 workspace offsets must stay 256-byte aligned");
}  // namespace

std::size_t exl3_shared_t1_workspace_bytes() { return kSt1Bytes; }

Exl3SharedT1Workspace make_exl3_shared_t1_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    Exl3SharedT1Workspace w;
    w.xr_gate  = reinterpret_cast<std::uint16_t*>(p + kSt1XrGateOff);
    w.xr_up    = reinterpret_cast<std::uint16_t*>(p + kSt1XrUpOff);
    w.xr_down  = reinterpret_cast<std::uint16_t*>(p + kSt1XrDownOff);
    w.part_gu  = reinterpret_cast<float*>(p + kSt1PartGuOff);
    w.part_down = reinterpret_cast<float*>(p + kSt1PartDnOff);
    w.ctr      = reinterpret_cast<std::uint32_t*>(p + kSt1CtrOff);
    return w;
}

std::int32_t exl3_shared_t1_pre(const Bf16* x, const float* gate_w, const Exl3Weight& gate,
                                const Exl3Weight& up, const Exl3Weight& down,
                                std::uint16_t* act_bf16, const Exl3SharedT1Workspace& ws,
                                float* gate_logit, hipStream_t stream) {
    constexpr const char* kOp = "exl3_shared_t1_pre";
    if (x == nullptr || gate_w == nullptr || act_bf16 == nullptr || gate_logit == nullptr ||
        ws.xr_gate == nullptr || ws.xr_up == nullptr || ws.xr_down == nullptr ||
        ws.part_gu == nullptr || ws.part_down == nullptr || ws.ctr == nullptr) {
        throw std::invalid_argument(std::string(kOp) + ": null buffer");
    }
    check_weight(gate, kOp);
    check_weight(up, kOp);
    check_weight(down, kOp);
    if (gate.k != dims::kHidden || gate.n != dims::kSharedInter ||
        up.k != dims::kHidden || up.n != dims::kSharedInter ||
        down.k != dims::kSharedInter || down.n != dims::kHidden) {
        throw std::invalid_argument(std::string(kOp) + ": shared-expert shape mismatch");
    }
    if (gate.k_bits != up.k_bits) {
        throw std::invalid_argument(std::string(kOp) + ": gate/up bitrates differ");
    }
    // The fused split geometry is fixed by the model dims (static_asserts above).
    const int dn_slices = kShexpDnSlices;

    // (1) rotate both GEMV inputs and run the shared-expert gate dot.
    const dim3 rgrid(static_cast<unsigned>(dims::kHidden / 128), 3u);
    shared_t1_rot_gate_kernel<<<rgrid, 32, 0, stream>>>(x, gate.suh, up.suh, gate_w,
                                                        ws.xr_gate, ws.xr_up, gate_logit);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": rotate launch failed");
    }

    // (2) 32-slice gate+up GEMV with the fused reduce/SwiGLU/down-rotate epilogue.
    const dim3 ggrid(static_cast<unsigned>(dims::kSharedInter / 128),
                     static_cast<unsigned>(kShexpUpSlices));
#define QWR_EXL3_SHARED_GU(B)                                                              \
    shared_t1_gate_up_kernel<B><<<ggrid, 256, 0, stream>>>(                                \
        ws.xr_gate, ws.xr_up, gate, up, ws.part_gu, ws.ctr, act_bf16, down.suh, ws.xr_down)
    switch (gate.k_bits) {
    case 1: QWR_EXL3_SHARED_GU(1); break;
    case 2: QWR_EXL3_SHARED_GU(2); break;
    case 3: QWR_EXL3_SHARED_GU(3); break;
    case 4: QWR_EXL3_SHARED_GU(4); break;
    case 5: QWR_EXL3_SHARED_GU(5); break;
    case 6: QWR_EXL3_SHARED_GU(6); break;
    case 7: QWR_EXL3_SHARED_GU(7); break;
    default: QWR_EXL3_SHARED_GU(8); break;
    }
#undef QWR_EXL3_SHARED_GU
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": gate/up launch failed");
    }

    // (3) 8-slice down GEMV into ws.part_down.
    const dim3 dgrid(static_cast<unsigned>(dims::kHidden / 128),
                     static_cast<unsigned>(kShexpDnSlices));
#define QWR_EXL3_SHARED_DN(B) \
    shared_t1_down_kernel<B><<<dgrid, 256, 0, stream>>>(ws.xr_down, down, ws.part_down)
    switch (down.k_bits) {
    case 1: QWR_EXL3_SHARED_DN(1); break;
    case 2: QWR_EXL3_SHARED_DN(2); break;
    case 3: QWR_EXL3_SHARED_DN(3); break;
    case 4: QWR_EXL3_SHARED_DN(4); break;
    case 5: QWR_EXL3_SHARED_DN(5); break;
    case 6: QWR_EXL3_SHARED_DN(6); break;
    case 7: QWR_EXL3_SHARED_DN(7); break;
    default: QWR_EXL3_SHARED_DN(8); break;
    }
#undef QWR_EXL3_SHARED_DN
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": down launch failed");
    }
    return dn_slices;
}

template <int TN>
std::int32_t launch_shared_tn_impl(const Bf16* x, const float* gate_w, const Exl3Weight& gate,
                                   const Exl3Weight& up, const Exl3Weight& down,
                                   std::uint16_t* act_bf16, const Exl3SharedT1Workspace& ws,
                                   float* gate_logit, hipStream_t stream) {
    constexpr const char* kOp = "exl3_shared_tn_pre";
    const dim3 rgrid(static_cast<unsigned>(dims::kHidden / 128), 3u);
    shared_tn_rot_gate_kernel<TN><<<rgrid, 32, 0, stream>>>(
        x, gate.suh, up.suh, gate_w, ws.xr_gate, ws.xr_up, gate_logit);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": rotate launch failed");
    }

    const dim3 ggrid(static_cast<unsigned>(dims::kSharedInter / 128),
                     static_cast<unsigned>(kShexpUpSlices));
#define QWR_EXL3_SHARED_TN_GU(B)                                                               \
    shared_tn_gate_up_kernel<B, TN><<<ggrid, 256, 0, stream>>>(                                \
        ws.xr_gate, ws.xr_up, gate, up, ws.part_gu, ws.ctr, act_bf16, down.suh, ws.xr_down)
    switch (gate.k_bits) {
    case 1: QWR_EXL3_SHARED_TN_GU(1); break;
    case 2: QWR_EXL3_SHARED_TN_GU(2); break;
    case 3: QWR_EXL3_SHARED_TN_GU(3); break;
    case 4: QWR_EXL3_SHARED_TN_GU(4); break;
    case 5: QWR_EXL3_SHARED_TN_GU(5); break;
    case 6: QWR_EXL3_SHARED_TN_GU(6); break;
    case 7: QWR_EXL3_SHARED_TN_GU(7); break;
    default: QWR_EXL3_SHARED_TN_GU(8); break;
    }
#undef QWR_EXL3_SHARED_TN_GU
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": gate/up launch failed");
    }

    const dim3 dgrid(static_cast<unsigned>(dims::kHidden / 128),
                     static_cast<unsigned>(kShexpDnSlices));
#define QWR_EXL3_SHARED_TN_DN(B) \
    shared_tn_down_kernel<B, TN><<<dgrid, 256, 0, stream>>>(ws.xr_down, down, ws.part_down)
    switch (down.k_bits) {
    case 1: QWR_EXL3_SHARED_TN_DN(1); break;
    case 2: QWR_EXL3_SHARED_TN_DN(2); break;
    case 3: QWR_EXL3_SHARED_TN_DN(3); break;
    case 4: QWR_EXL3_SHARED_TN_DN(4); break;
    case 5: QWR_EXL3_SHARED_TN_DN(5); break;
    case 6: QWR_EXL3_SHARED_TN_DN(6); break;
    case 7: QWR_EXL3_SHARED_TN_DN(7); break;
    default: QWR_EXL3_SHARED_TN_DN(8); break;
    }
#undef QWR_EXL3_SHARED_TN_DN
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": down launch failed");
    }
    return kShexpDnSlices;
}

std::int32_t exl3_shared_tn_pre(const Bf16* x, std::int32_t tokens, const float* gate_w,
                                const Exl3Weight& gate, const Exl3Weight& up,
                                const Exl3Weight& down, std::uint16_t* act_bf16,
                                const Exl3SharedT1Workspace& ws, float* gate_logit,
                                hipStream_t stream) {
    if (tokens == 1) {
        return exl3_shared_t1_pre(x, gate_w, gate, up, down, act_bf16, ws, gate_logit, stream);
    }
    constexpr const char* kOp = "exl3_shared_tn_pre";
    if (tokens < 2 || tokens > 4) {
        throw std::invalid_argument(std::string(kOp) + ": tokens must be in [1, 4]");
    }
    if (x == nullptr || gate_w == nullptr || act_bf16 == nullptr || gate_logit == nullptr ||
        ws.xr_gate == nullptr || ws.xr_up == nullptr || ws.xr_down == nullptr ||
        ws.part_gu == nullptr || ws.part_down == nullptr || ws.ctr == nullptr) {
        throw std::invalid_argument(std::string(kOp) + ": null buffer");
    }
    check_weight(gate, kOp);
    check_weight(up, kOp);
    check_weight(down, kOp);
    if (gate.k != dims::kHidden || gate.n != dims::kSharedInter || up.k != dims::kHidden ||
        up.n != dims::kSharedInter || down.k != dims::kSharedInter || down.n != dims::kHidden) {
        throw std::invalid_argument(std::string(kOp) + ": shared-expert shape mismatch");
    }
    if (gate.k_bits != up.k_bits) {
        throw std::invalid_argument(std::string(kOp) + ": gate/up bitrates differ");
    }
    switch (tokens) {
    case 2:
        return launch_shared_tn_impl<2>(x, gate_w, gate, up, down, act_bf16, ws, gate_logit,
                                        stream);
    case 3:
        return launch_shared_tn_impl<3>(x, gate_w, gate, up, down, act_bf16, ws, gate_logit,
                                        stream);
    default:
        return launch_shared_tn_impl<4>(x, gate_w, gate, up, down, act_bf16, ws, gate_logit,
                                        stream);
    }
}

template <int bits, int TN, int CB = 1>
std::int32_t launch_shared_sup6_impl(const Bf16* x, const Exl3Weight& gate, const Exl3Weight& up,
                                     const Exl3Weight& down, Bf16* act_bf16,
                                     const Exl3SharedT1Workspace& ws, hipStream_t stream) {
    const int gu_per    = gemv_kt_per_slice(gate.n, gate.k);  // 16
    const int gu_slices = gemv_slices(gate.n, gate.k);        // 8
    const bool use_tri  = CB == 2 && dense_fast_enabled();
    const dim3 gu_grid(static_cast<unsigned>(gate.n / (kSupWarps * 16)),
                       static_cast<unsigned>(gu_slices), 2u);
    if constexpr (bits == 6 || bits == 8) {
        if (c14_dense_shfl_enabled()) {
            gemv_sup_pair_kernel<bits, TN, true, CB><<<gu_grid, kSupThreads, 0, stream>>>(
                x, gate.suh, up.suh, gate.trellis, up.trellis, ws.part_gu, gate.k, gate.n, gu_per,
                gu_slices, use_tri);
        } else {
            gemv_sup_pair_kernel<bits, TN, false, CB><<<gu_grid, kSupThreads, 0, stream>>>(
                x, gate.suh, up.suh, gate.trellis, up.trellis, ws.part_gu, gate.k, gate.n, gu_per,
                gu_slices, use_tri);
        }
    } else {
        gemv_sup_pair_kernel<bits, TN, false, CB><<<gu_grid, kSupThreads, 0, stream>>>(
            x, gate.suh, up.suh, gate.trellis, up.trellis, ws.part_gu, gate.k, gate.n, gu_per,
            gu_slices, use_tri);
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_shared_sup6_pre: gate||up launch failed");
    }
    const dim3 sw_grid(static_cast<unsigned>(gate.n / 128), static_cast<unsigned>(TN));
    out_had_swiglu_kernel<<<sw_grid, 64, 0, stream>>>(ws.part_gu, gate.svh, up.svh, gate.n, TN,
                                                      gu_slices, act_bf16);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_shared_sup6_pre: out_had_swiglu launch failed");
    }
    const int dn_slices = gemv_slices(down.n, down.k);  // 2
    switch (down.k_bits) {
    case 5: launch_gemv_sup<5, 2, CB>(act_bf16, TN, down, ws.part_down, stream); break;
    case 6: launch_gemv_sup<6, 2, CB>(act_bf16, TN, down, ws.part_down, stream); break;
    case 7: if constexpr (CB == 1) launch_gemv_sup<7, 2, CB>(act_bf16, TN, down, ws.part_down, stream); else throw std::runtime_error("shared sup6: mul1 bitrate"); break;
    default: launch_gemv_sup<8, 2, CB>(act_bf16, TN, down, ws.part_down, stream); break;
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_shared_sup6_pre: down launch failed");
    }
    return dn_slices;
}

std::int32_t exl3_shared_sup6_pre(const Bf16* x, std::int32_t tokens, const Exl3Weight& gate,
                                  const Exl3Weight& up, const Exl3Weight& down, Bf16* act_bf16,
                                  const Exl3SharedT1Workspace& ws, hipStream_t stream) {
    const bool mul1 = gate.mul1 || up.mul1 || down.mul1;
    if (tokens < 2 || tokens > 8 || gate.k_bits < 5 || down.k_bits < 5 ||
        gate.k_bits != up.k_bits || gate.k_bits != down.k_bits ||
        gate.mul1 != up.mul1 || gate.mul1 != down.mul1 || gate.half_k || up.half_k ||
        down.half_k || (mul1 && gate.k_bits != 5 && gate.k_bits != 6)) {
        throw std::invalid_argument("exl3_shared_sup6_pre: unsupported shape/bits");
    }
#define QWR_SUP6_SH_DISPATCH(B, CB)                                                            \
    switch (tokens) {                                                                          \
    case 2: return launch_shared_sup6_impl<B, 2, CB>(x, gate, up, down, act_bf16, ws, stream); \
    case 3: return launch_shared_sup6_impl<B, 3, CB>(x, gate, up, down, act_bf16, ws, stream); \
    case 4: return launch_shared_sup6_impl<B, 4, CB>(x, gate, up, down, act_bf16, ws, stream); \
    case 5: return launch_shared_sup6_impl<B, 5, CB>(x, gate, up, down, act_bf16, ws, stream); \
    case 6: return launch_shared_sup6_impl<B, 6, CB>(x, gate, up, down, act_bf16, ws, stream); \
    case 7: return launch_shared_sup6_impl<B, 7, CB>(x, gate, up, down, act_bf16, ws, stream); \
    default: return launch_shared_sup6_impl<B, 8, CB>(x, gate, up, down, act_bf16, ws, stream); \
    }
    if (mul1) {
        switch (gate.k_bits) {
        case 5: QWR_SUP6_SH_DISPATCH(5, 2);
        default: QWR_SUP6_SH_DISPATCH(6, 2);
        }
    }
    switch (gate.k_bits) {
    case 5: QWR_SUP6_SH_DISPATCH(5, 1);
    case 6: QWR_SUP6_SH_DISPATCH(6, 1);
    case 7: QWR_SUP6_SH_DISPATCH(7, 1);
    default: QWR_SUP6_SH_DISPATCH(8, 1);
    }
#undef QWR_SUP6_SH_DISPATCH
}

void exl3_qsa_kv_cb2_sup(const Bf16* x, std::int32_t tokens, const Exl3Weight& wk,
                         const Exl3Weight& wv, Bf16* out_k, Bf16* out_v, void* workspace,
                         std::size_t workspace_bytes, hipStream_t stream) {
    check_dense_weight(wk, "exl3_qsa_kv_cb2_sup");
    check_dense_weight(wv, "exl3_qsa_kv_cb2_sup");
    if (tokens < 2 || tokens > 8) {
        throw std::invalid_argument("exl3_qsa_kv_cb2_sup: tokens must be 2..8");
    }
    if (!wk.mul1 || !wv.mul1 || wk.half_k || wv.half_k || wk.k_bits != 5 || wv.k_bits != 5 ||
        wk.k != dims::kHidden || wv.k != dims::kHidden ||
        wk.n != dims::kQsaKvHeads * dims::kQsaHeadDim ||
        wv.n != dims::kQsaKvHeads * dims::kQsaHeadDim) {
        throw std::invalid_argument("exl3_qsa_kv_cb2_sup: unsupported weights");
    }
    const int per    = 16;
    const int slices = 8;
    if (gemv_kt_per_slice(wk.n, wk.k) != per || gemv_kt_per_slice(wv.n, wv.k) != per ||
        gemv_slices(wk.n, wk.k) != slices || gemv_slices(wv.n, wv.k) != slices) {
        throw std::invalid_argument("exl3_qsa_kv_cb2_sup: slice geometry changed");
    }
    const std::size_t pk_elems = static_cast<std::size_t>(slices) * tokens * wk.n;
    const std::size_t pv_elems = static_cast<std::size_t>(slices) * tokens * wv.n;
    if (workspace == nullptr || (pk_elems + pv_elems) * sizeof(float) > workspace_bytes) {
        throw std::invalid_argument("exl3_qsa_kv_cb2_sup: workspace too small");
    }
    auto* part_k   = static_cast<float*>(workspace);
    auto* part_v   = part_k + pk_elems;
    const dim3 ggrid(static_cast<unsigned>((wk.n + wv.n) / (kSupWarps * 16)),
                     static_cast<unsigned>(slices));
#define QWR_QSA_KV_CB2_LAUNCH(Tok)                                                        \
    gemv_sup_kv_cb2_kernel<Tok><<<ggrid, kSupThreads, 0, stream>>>(                       \
        x, wk, wv, part_k, part_v, per, dense_fast_enabled())
    switch (tokens) {
    case 2: QWR_QSA_KV_CB2_LAUNCH(2); break;
    case 3: QWR_QSA_KV_CB2_LAUNCH(3); break;
    case 4: QWR_QSA_KV_CB2_LAUNCH(4); break;
    case 5: QWR_QSA_KV_CB2_LAUNCH(5); break;
    case 6: QWR_QSA_KV_CB2_LAUNCH(6); break;
    case 7: QWR_QSA_KV_CB2_LAUNCH(7); break;
    default: QWR_QSA_KV_CB2_LAUNCH(8); break;
    }
#undef QWR_QSA_KV_CB2_LAUNCH
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_qsa_kv_cb2_sup: gemv launch failed");
    }
    const dim3 ogrid(static_cast<unsigned>((wk.n + wv.n) / 128),
                     static_cast<unsigned>(tokens));
    out_had_kv_kernel<<<ogrid, 32, 0, stream>>>(part_k, part_v, wk.svh, wv.svh, wk.n, wv.n,
                                                tokens, slices, out_k, out_v);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_qsa_kv_cb2_sup: out_had launch failed");
    }
}

void exl3_qsa_kvi_sup7(const Bf16* x, std::int32_t tokens, const Exl3Weight& wk,
                       const Exl3Weight& wv, const Exl3Weight& widx, Bf16* out_k, Bf16* out_v,
                       Bf16* out_idx, void* workspace, std::size_t workspace_bytes,
                       hipStream_t stream) {
    if (wk.mul1 || wv.mul1 || widx.mul1 || wk.half_k || wv.half_k || widx.half_k) {
        throw std::invalid_argument("exl3_qsa_kvi_sup7: mul1/half-integer weights unsupported");
    }
    const int per    = gemv_kt_per_slice(wk.n, wk.k);  // 16
    const int slices = gemv_slices(wk.n, wk.k);        // 8
    const std::size_t pk_elems = static_cast<std::size_t>(slices) * tokens * wk.n;
    const std::size_t pv_elems = static_cast<std::size_t>(slices) * tokens * wv.n;
    const std::size_t pi_elems = static_cast<std::size_t>(slices) * tokens * widx.n;
    if ((pk_elems + pv_elems + pi_elems) * sizeof(float) > workspace_bytes) {
        throw std::invalid_argument("exl3_qsa_kvi_sup7: workspace too small");
    }
    auto* part_k   = static_cast<float*>(workspace);
    auto* part_v   = part_k + pk_elems;
    auto* part_idx = part_v + pv_elems;
    const unsigned bx_total = static_cast<unsigned>((wk.n + wv.n + widx.n) / (kSupWarps * 16));
    const dim3 ggrid(bx_total, static_cast<unsigned>(slices));
#define QWR_SUP7_KVI_LAUNCH(B, Tok)                                                            \
    gemv_sup_kvi_kernel<B, Tok><<<ggrid, kSupThreads, 0, stream>>>(                            \
        x, wk, wv, widx, part_k, part_v, part_idx, per)
#define QWR_SUP7_KVI_BITS(B)                                                                   \
    switch (tokens) {                                                                          \
    case 1: QWR_SUP7_KVI_LAUNCH(B, 1); break;                                                  \
    case 2: QWR_SUP7_KVI_LAUNCH(B, 2); break;                                                  \
    case 3: QWR_SUP7_KVI_LAUNCH(B, 3); break;                                                  \
    case 4: QWR_SUP7_KVI_LAUNCH(B, 4); break;                                                  \
    case 5: QWR_SUP7_KVI_LAUNCH(B, 5); break;                                                  \
    case 6: QWR_SUP7_KVI_LAUNCH(B, 6); break;                                                  \
    case 7: QWR_SUP7_KVI_LAUNCH(B, 7); break;                                                  \
    default: QWR_SUP7_KVI_LAUNCH(B, 8); break;                                                 \
    }
    switch (wk.k_bits) {
    case 5: QWR_SUP7_KVI_BITS(5); break;
    case 6: QWR_SUP7_KVI_BITS(6); break;
    case 7: QWR_SUP7_KVI_BITS(7); break;
    default: QWR_SUP7_KVI_BITS(8); break;
    }
#undef QWR_SUP7_KVI_BITS
#undef QWR_SUP7_KVI_LAUNCH
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_qsa_kvi_sup7: gemv launch failed");
    }
    const dim3 ogrid(static_cast<unsigned>((wk.n + wv.n + widx.n) / 128),
                     static_cast<unsigned>(tokens));
    out_had_kvi_kernel<<<ogrid, 32, 0, stream>>>(part_k, part_v, part_idx, wk.svh, wv.svh, widx.svh,
                                                 wk.n, wv.n, widx.n, tokens, slices, out_k, out_v,
                                                 out_idx);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_qsa_kvi_sup7: out_had launch failed");
    }
}

void exl3_gdn_qkvz_cb2_pair(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                            const Exl3Weight& wz, const float* w_ab, float* out_ab,
                            Bf16* out_qkvz, std::int32_t out_ld, void* workspace,
                            std::size_t workspace_bytes, hipStream_t stream) {
    constexpr const char* kOp = "exl3_gdn_qkvz_cb2_pair";
    check_dense_weight(wqkv, kOp);
    check_dense_weight(wz, kOp);
    if (tokens < 2 || tokens > 6) {
        throw std::invalid_argument(std::string(kOp) + ": tokens must be 2..6");
    }
    if (!wqkv.mul1 || !wz.mul1 || wqkv.half_k || wz.half_k || wqkv.k_bits != 5 ||
        wz.k_bits != 5 || wqkv.k != wz.k || wqkv.k != dims::kHidden ||
        wqkv.n != dims::kGdnConvChannels || wz.n != dims::kGdnValueDim ||
        x == nullptr || out_qkvz == nullptr || workspace == nullptr) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported shape/bits");
    }
    const int per_a    = gemv_kt_per_slice(wqkv.n, wqkv.k);
    const int slices_a = gemv_slices(wqkv.n, wqkv.k);
    const int per_b    = gemv_kt_per_slice(wz.n, wz.k);
    const int slices_b = gemv_slices(wz.n, wz.k);
    if (per_a != 26 || slices_a != 5 || per_b != 16 || slices_b != 8) {
        throw std::invalid_argument(std::string(kOp) + ": slice geometry changed");
    }
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    const std::size_t xr_bytes = align256(static_cast<std::size_t>(tokens) * wqkv.k * 2u);
    const std::size_t xr_b_off = xr_bytes;
    const std::size_t part_a_off = align256(xr_b_off + xr_bytes);
    const std::size_t part_a_bytes =
        static_cast<std::size_t>(slices_a) * tokens * wqkv.n * sizeof(float);
    const std::size_t part_b_off = align256(part_a_off + part_a_bytes);
    const std::size_t part_b_bytes =
        static_cast<std::size_t>(slices_b) * tokens * wz.n * sizeof(float);
    const std::size_t total = align256(part_b_off + part_b_bytes);
    if (total > workspace_bytes) {
        throw std::invalid_argument(std::string(kOp) + ": workspace too small");
    }
    auto* base = static_cast<std::uint8_t*>(workspace);
    auto* xr_a = reinterpret_cast<std::uint16_t*>(base);
    auto* xr_b = reinterpret_cast<std::uint16_t*>(base + xr_b_off);
    auto* part_a = reinterpret_cast<float*>(base + part_a_off);
    auto* part_b = reinterpret_cast<float*>(base + part_b_off);

    const dim3 rgrid(static_cast<unsigned>(wqkv.k / 128), static_cast<unsigned>(tokens));
    rot_rows_pair_kernel<<<rgrid, 32, 0, stream>>>(x, wqkv.suh, wz.suh, xr_a, xr_b, wqkv.k);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": rot_rows_pair failed");
    }
    const unsigned blocks = static_cast<unsigned>((wqkv.n + wz.n) / 128);
    const unsigned ygrid  = static_cast<unsigned>(std::max(slices_a, slices_b));
#define QWR_GDN_QKVZ_PAIR_LAUNCH(Tok)                                                        \
    gemv_rows_qkvz_had_pair_kernel<Tok><<<dim3(blocks, ygrid), 256, 0, stream>>>(           \
        xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n, per_a, \
        slices_a, per_b, slices_b, part_a, part_b, out_qkvz, out_ld, x, w_ab, out_ab,           \
        dense_fast_enabled())
    switch (tokens) {
    case 2: QWR_GDN_QKVZ_PAIR_LAUNCH(2); break;
    case 3: QWR_GDN_QKVZ_PAIR_LAUNCH(3); break;
    case 4: QWR_GDN_QKVZ_PAIR_LAUNCH(4); break;
    case 5: QWR_GDN_QKVZ_PAIR_LAUNCH(5); break;
    default: QWR_GDN_QKVZ_PAIR_LAUNCH(6); break;
    }
#undef QWR_GDN_QKVZ_PAIR_LAUNCH
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error(std::string(kOp) + ": gemv_had_pair launch failed");
    }
}

void exl3_gdn_qkvz_sup8(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                        const Exl3Weight& wz, Bf16* out_qkvz, std::int32_t out_ld,
                        void* workspace, std::size_t workspace_bytes, hipStream_t stream) {
    if (tokens < 2 || tokens > 8 || wqkv.k != wz.k || wqkv.k_bits != wz.k_bits ||
        wqkv.k_bits < 5 || (wqkv.n % 128) != 0 || (wz.n % 128) != 0 || wqkv.mul1 || wz.mul1 ||
        wqkv.half_k || wz.half_k) {
        throw std::invalid_argument("exl3_gdn_qkvz_sup8: unsupported shape/bits");
    }
    const std::size_t xr_bytes = static_cast<std::size_t>(tokens) * wqkv.k * sizeof(std::uint16_t);
    const std::size_t xr_stride = (xr_bytes + 255u) & ~std::size_t(255u);
    if (2u * xr_stride > workspace_bytes) {
        throw std::invalid_argument("exl3_gdn_qkvz_sup8: workspace too small");
    }
    auto* base = static_cast<std::uint8_t*>(workspace);
    auto* xr_a = reinterpret_cast<std::uint16_t*>(base);
    auto* xr_b = reinterpret_cast<std::uint16_t*>(base + xr_stride);
    const dim3 rgrid(static_cast<unsigned>(wqkv.k / 128), static_cast<unsigned>(tokens));
    rot_rows_pair_kernel<<<rgrid, 32, 0, stream>>>(x, wqkv.suh, wz.suh, xr_a, xr_b, wqkv.k);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gdn_qkvz_sup8: rot_rows_pair failed");
    }
    const unsigned blocks = static_cast<unsigned>((wqkv.n + wz.n) / 128);
#define QWR_SUP8_QKVZ_LAUNCH(B, Tok)                                                            \
    gemv_rows_had_pair_kernel<B, Tok><<<blocks, 256, 0, stream>>>(xr_a, xr_b, wqkv, wz,         \
                                                                  out_qkvz, out_ld)
#define QWR_SUP8_QKVZ_BITS(B)                                                                   \
    switch (tokens) {                                                                           \
    case 2: QWR_SUP8_QKVZ_LAUNCH(B, 2); break;                                                  \
    case 3: QWR_SUP8_QKVZ_LAUNCH(B, 3); break;                                                  \
    case 4: QWR_SUP8_QKVZ_LAUNCH(B, 4); break;                                                  \
    case 5: QWR_SUP8_QKVZ_LAUNCH(B, 5); break;                                                  \
    case 6: QWR_SUP8_QKVZ_LAUNCH(B, 6); break;                                                  \
    case 7: QWR_SUP8_QKVZ_LAUNCH(B, 7); break;                                                  \
    default: QWR_SUP8_QKVZ_LAUNCH(B, 8); break;                                                 \
    }
    switch (wqkv.k_bits) {
    case 5: QWR_SUP8_QKVZ_BITS(5); break;
    case 6: QWR_SUP8_QKVZ_BITS(6); break;
    case 7: QWR_SUP8_QKVZ_BITS(7); break;
    default: QWR_SUP8_QKVZ_BITS(8); break;
    }
#undef QWR_SUP8_QKVZ_BITS
#undef QWR_SUP8_QKVZ_LAUNCH
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gdn_qkvz_sup8: gemv_rows_had_pair failed");
    }
}

void exl3_gdn_pre_c14(const Bf16* x, std::int32_t tokens, const Exl3Weight& wqkv,
                      const Exl3Weight& wz, const float* w_ab, Bf16* out_qkvz, std::int32_t out_ld,
                      float* out_ab, void* workspace, std::size_t workspace_bytes,
                      bool fuse_qkvz, hipStream_t stream) {
    if (tokens != 4 || wqkv.k != 2048 || wz.k != 2048 || wqkv.k_bits != wz.k_bits ||
        wqkv.k_bits < 5 || (wqkv.n % 128) != 0 || (wz.n % 128) != 0 ||
        wqkv.mul1 != wz.mul1 || wqkv.half_k || wz.half_k ||
        (wqkv.mul1 && wqkv.k_bits != 5 && wqkv.k_bits != 6)) {
        throw std::invalid_argument("exl3_gdn_pre_c14: unsupported shape/bits");
    }
    const std::size_t xr_bytes  = static_cast<std::size_t>(tokens) * wqkv.k * sizeof(std::uint16_t);
    const std::size_t xr_stride = (xr_bytes + 255u) & ~std::size_t(255u);
    if (2u * xr_stride > workspace_bytes) {
        throw std::invalid_argument("exl3_gdn_pre_c14: workspace too small");
    }
    auto* base = static_cast<std::uint8_t*>(workspace);
    auto* xr_a = reinterpret_cast<std::uint16_t*>(base);
    auto* xr_b = reinterpret_cast<std::uint16_t*>(base + xr_stride);
    gdn_rot_ab_c14_kernel<4><<<32u, 128, 0, stream>>>(x, wqkv.suh, wz.suh, xr_a, xr_b, w_ab, out_ab,
                                                      wqkv.k);
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gdn_pre_c14: rot_ab failed");
    }
    if (fuse_qkvz) {
        const unsigned blocks = static_cast<unsigned>((wqkv.n + wz.n) / 128);
        if (wqkv.mul1) {
            if (wqkv.k_bits == 5) {
                gemv_rows_had_pair_raw_kernel<5, 4, false, 2><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            } else {
                gemv_rows_had_pair_raw_kernel<6, 4, false, 2><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            }
        } else switch (wqkv.k_bits) {
        case 5:
            gemv_rows_had_pair_raw_kernel<5, 4><<<blocks, 256, 0, stream>>>(
                xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                out_qkvz, out_ld);
            break;
        case 6:
            if (w18_head_mode() == 1) {
                gemv_rows_had_pair_raw_kernel<6, 4, true><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            } else {
                gemv_rows_had_pair_raw_kernel<6, 4, false><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            }
            break;
        case 7:
            gemv_rows_had_pair_raw_kernel<7, 4><<<blocks, 256, 0, stream>>>(
                xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                out_qkvz, out_ld);
            break;
        default:
            if (w18_head_mode() == 1) {
                gemv_rows_had_pair_raw_kernel<8, 4, true><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            } else {
                gemv_rows_had_pair_raw_kernel<8, 4, false><<<blocks, 256, 0, stream>>>(
                    xr_a, xr_b, wqkv.trellis, wqkv.svh, wz.trellis, wz.svh, wqkv.k, wqkv.n, wz.n,
                    out_qkvz, out_ld);
            }
            break;
        }
    } else {
        auto ep_a   = linear_store_bf16(out_qkvz);
        ep_a.out_ld = out_ld;
        auto ep_b   = linear_store_bf16(out_qkvz + wqkv.n);
        ep_b.out_ld = out_ld;
        const unsigned ba = static_cast<unsigned>(wqkv.n / 128);
        const unsigned bb = static_cast<unsigned>(wz.n / 128);
        switch (wqkv.k_bits) {
        case 5:
            gemv_rows_had_kernel<5, 4><<<ba, 256, 0, stream>>>(xr_a, wqkv.trellis, wqkv.svh, wqkv.k, wqkv.n, ep_a);
            gemv_rows_had_kernel<5, 4><<<bb, 256, 0, stream>>>(xr_b, wz.trellis, wz.svh, wz.k, wz.n, ep_b);
            break;
        case 6:
            gemv_rows_had_kernel<6, 4><<<ba, 256, 0, stream>>>(xr_a, wqkv.trellis, wqkv.svh, wqkv.k, wqkv.n, ep_a);
            gemv_rows_had_kernel<6, 4><<<bb, 256, 0, stream>>>(xr_b, wz.trellis, wz.svh, wz.k, wz.n, ep_b);
            break;
        case 7:
            gemv_rows_had_kernel<7, 4><<<ba, 256, 0, stream>>>(xr_a, wqkv.trellis, wqkv.svh, wqkv.k, wqkv.n, ep_a);
            gemv_rows_had_kernel<7, 4><<<bb, 256, 0, stream>>>(xr_b, wz.trellis, wz.svh, wz.k, wz.n, ep_b);
            break;
        default:
            gemv_rows_had_kernel<8, 4><<<ba, 256, 0, stream>>>(xr_a, wqkv.trellis, wqkv.svh, wqkv.k, wqkv.n, ep_a);
            gemv_rows_had_kernel<8, 4><<<bb, 256, 0, stream>>>(xr_b, wz.trellis, wz.svh, wz.k, wz.n, ep_b);
            break;
        }
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gdn_pre_c14: gemv failed");
    }
}

void exl3_gr_up_mix_sup8(const std::uint16_t* xr_up, std::int32_t tokens, const Exl3Weight& w_up,
                         const float* xn, Bf16* mix_out, hipStream_t stream) {
    if (tokens < 1 || tokens > 8 || w_up.k != 256 || w_up.n != 8192 || w_up.k_bits < 5 ||
        w_up.mul1 || w_up.half_k) {
        throw std::invalid_argument("exl3_gr_up_mix_sup8: unsupported shape/bits");
    }
    const dim3 grid(16u, static_cast<unsigned>(tokens));
    switch (w_up.k_bits) {
    case 5: gr_up_mix_sup8_kernel<5><<<grid, 256, 0, stream>>>(xr_up, w_up.trellis, w_up.svh, xn, mix_out); break;
    case 6: gr_up_mix_sup8_kernel<6><<<grid, 256, 0, stream>>>(xr_up, w_up.trellis, w_up.svh, xn, mix_out); break;
    case 7: gr_up_mix_sup8_kernel<7><<<grid, 256, 0, stream>>>(xr_up, w_up.trellis, w_up.svh, xn, mix_out); break;
    default: gr_up_mix_sup8_kernel<8><<<grid, 256, 0, stream>>>(xr_up, w_up.trellis, w_up.svh, xn, mix_out); break;
    }
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gr_up_mix_sup8: launch failed");
    }
}

void exl3_gr_up_mix_sup11(const std::uint16_t* xr_up, std::int32_t tokens, const Exl3Weight& w_up,
                          const float* xn, float* gr_scratch, Bf16* mix_out, hipStream_t stream) {
    if (tokens < 2 || tokens > 6 || w_up.k != 256 || w_up.n != 8192 || w_up.k_bits < 5 ||
        w_up.mul1 || w_up.half_k) {
        throw std::invalid_argument("exl3_gr_up_mix_sup11: unsupported shape/bits");
    }
    const dim3 grid(16u, 4u);
#define QWR_SUP11_GR_LAUNCH(B, Tok)                                                             \
    gr_up_mix_sup11_kernel<B, Tok><<<grid, 256, 0, stream>>>(xr_up, w_up.trellis, w_up.svh, xn, \
                                                             gr_scratch, mix_out)
#define QWR_SUP11_GR_BITS(B)                                                                    \
    switch (tokens) {                                                                           \
    case 2: QWR_SUP11_GR_LAUNCH(B, 2); break;                                                   \
    case 3: QWR_SUP11_GR_LAUNCH(B, 3); break;                                                   \
    case 4: QWR_SUP11_GR_LAUNCH(B, 4); break;                                                   \
    case 5: QWR_SUP11_GR_LAUNCH(B, 5); break;                                                   \
    default: QWR_SUP11_GR_LAUNCH(B, 6); break;                                                  \
    }
    switch (w_up.k_bits) {
    case 5: QWR_SUP11_GR_BITS(5); break;
    case 6: QWR_SUP11_GR_BITS(6); break;
    case 7: QWR_SUP11_GR_BITS(7); break;
    default: QWR_SUP11_GR_BITS(8); break;
    }
#undef QWR_SUP11_GR_BITS
#undef QWR_SUP11_GR_LAUNCH
    if (hipGetLastError() != hipSuccess) {
        throw std::runtime_error("exl3_gr_up_mix_sup11: launch failed");
    }
}
std::uint64_t exl3_gemv_pair_launch_count() noexcept {
    return g_gemv_pair_launches;
}

std::uint64_t exl3_gemv_deep_launch_count() noexcept {
    return g_gemv_deep_launches;
}

namespace {

// Host-only proof of the field math below: every (bits, lane) state pair must equal the legacy
// lane_states funnel over the same four cyclically wrapped tile words. Pure integer C++, so it
// runs without a GPU (test_exl3 --host-field-only) and pins the exact extraction order.
int gemv_pair_field_check_host() {
    std::uint32_t seed = 0x9e3779b9u;
    auto next = [&seed] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto alignbit = [](std::uint32_t hi, std::uint32_t lo, int s) -> std::uint32_t {
        return s == 0 ? lo : ((hi << (32 - s)) | (lo >> s));
    };
    auto extract = [&alignbit](std::uint32_t f0, std::uint32_t f1, std::uint32_t f2,
                               int off) -> std::uint32_t {
        if (off + 16 <= 32) return (f0 >> off) & 0xffffu;
        if (off < 32) return alignbit(f1, f0, off) & 0xffffu;
        if (off + 16 <= 64) return (f1 >> (off - 32)) & 0xffffu;
        if (off < 64) return alignbit(f2, f1, off - 32) & 0xffffu;
        return (f2 >> (off - 64)) & 0xffffu;
    };

    int mismatches = 0;
    for (int bits = 1; bits <= 8; ++bits) {
        const int words      = 8 * bits;
        const int field_bits = 7 * bits + 16;
        for (int trial = 0; trial < 64; ++trial) {
            std::uint32_t tile[64];
            for (int w = 0; w < words; ++w) tile[w] = next();
            for (int lane = 0; lane < 32; ++lane) {
                const int at = lane * 8 * bits + bits - 16;
                const int i0 = at >> 5;  // floor; may be -1 (window wraps into the last word)
                const int o0 = at & 31;
                std::uint32_t w[4];
                for (int q = 0; q < 4; ++q) {
                    int idx = (i0 + q) % words;
                    if (idx < 0) idx += words;
                    w[q] = tile[idx];
                }
                // Legacy lane_states (exl3_mcg.cuh): the reference.
                std::uint64_t p01 = (std::uint64_t(w[0]) << 32) | w[1];
                std::uint64_t p12 = (std::uint64_t(w[1]) << 32) | w[2];
                std::uint64_t p23 = (std::uint64_t(w[2]) << 32) | w[3];
                std::uint32_t ref[8];
                for (int j = 0; j < 8; ++j) {
                    const int q = o0 + j * bits;
                    const int base = q >> 5;
                    const int o = q & 31;
                    const std::uint64_t z = base == 0 ? p01 : (base == 1 ? p12 : p23);
                    ref[j] = static_cast<std::uint32_t>(z >> (48 - o)) & 0xffffu;
                }

                std::uint32_t got[8];
                if (bits <= 4) {
                    const int a  = at >> 5;
                    const int sh = 64 - (at & 31) - field_bits;
                    const int r0 = a < 0 ? a + words : a;
                    const int r1 = (a + 1 >= words) ? a + 1 - words : a + 1;
                    const std::uint64_t pair = (std::uint64_t(tile[r0]) << 32) | tile[r1];
                    const std::uint32_t lo = static_cast<std::uint32_t>(pair >> sh);
                    const std::uint32_t hi = field_bits > 32 ? (tile[r0] >> sh) : 0u;
                    for (int j = 0; j < 8; ++j) got[j] = extract(lo, hi, 0u, (7 - j) * bits);
                } else {
                    const int r0 = at >> 5;
                    const int o0b = at & 31;
                    int p = r0 & ~1;
                    if (p < 0) p += words;
                    int q = p + 2;
                    if (q >= words) q -= words;
                    const bool odd = (r0 & 1) != 0;
                    const std::uint32_t a0 = tile[p], a1 = tile[(p + 1) % words];
                    const std::uint32_t b0 = tile[q], b1 = tile[(q + 1) % words];
                    std::uint32_t w0, w1, w2;
                    if (odd) {
                        w0 = a1;
                        w1 = b0;
                        w2 = b1;
                    } else {
                        w0 = a0;
                        w1 = a1;
                        w2 = b0;
                    }
                    const int qsh = 80 - o0b - 7 * bits;
                    std::uint32_t f0, f1, f2;
                    if (qsh == 0) {
                        f0 = w2;
                        f1 = w1;
                        f2 = w0;
                    } else if (qsh < 32) {
                        f0 = alignbit(w1, w2, qsh);
                        f1 = alignbit(w0, w1, qsh);
                        f2 = w0 >> qsh;
                    } else {
                        const int d = qsh - 32;
                        f0 = alignbit(w0, w1, d);
                        f1 = w0 >> d;
                        f2 = 0;
                    }
                    for (int j = 0; j < 8; ++j) got[7 - j] = extract(f0, f1, f2, j * bits);
                }
                for (int j = 0; j < 8; ++j) mismatches += got[j] != ref[j];
            }
        }
    }
    return mismatches;
}

int gemv_pair_selftest_impl() {
    int failures = 0;
    std::printf("[5] T=1 GEMV variants (QWR_EXL3_GEMV_PAIR / QWR_EXL3_T1_DEEP)\n");
    const int host_bad = gemv_pair_field_check_host();
    std::printf("    host field math: bits 1..8 x 32 lanes x 64 tiles, %d mismatches\n", host_bad);
    failures += host_bad;

    // Small grid (8 CTAs): the pair kernel (depth 2 and 4) and the legacy depth-4 kernel are all
    // exercised. The T=2 run proves the flags leave every other token count on the legacy kernel.
    const int k = 512, n = 256;
    const std::size_t out_max = 4u * static_cast<std::size_t>(n) * sizeof(float);
    for (int bits : {2, 3, 4, 6, 8}) {
        std::mt19937 rng(static_cast<unsigned>(0x7100 + bits));
        const std::size_t tiles =
            static_cast<std::size_t>(k / 16) * static_cast<std::size_t>(n / 16);
        std::vector<std::uint16_t> tr(tiles * static_cast<std::size_t>(16 * bits));
        for (auto& v : tr) v = static_cast<std::uint16_t>(rng());
        std::vector<std::uint16_t> suh(static_cast<std::size_t>(k));
        std::vector<std::uint16_t> svh(static_cast<std::size_t>(n));
        for (auto& v : suh) v = (rng() & 1u) != 0 ? 0x3c00u : 0xbc00u;
        for (auto& v : svh) v = (rng() & 1u) != 0 ? 0x3c00u : 0xbc00u;
        std::vector<Bf16> x(static_cast<std::size_t>(k));
        for (auto& v : x) v = float_to_bf16(0.5f + static_cast<float>(rng() % 1000u) / 1000.0f);

        void *dtr = nullptr, *dsuh = nullptr, *dsvh = nullptr, *dx = nullptr, *dout = nullptr,
             *dws = nullptr;
        bool ok = hipMalloc(&dtr, tr.size() * 2) == hipSuccess &&
                  hipMalloc(&dsuh, suh.size() * 2) == hipSuccess &&
                  hipMalloc(&dsvh, svh.size() * 2) == hipSuccess &&
                  hipMalloc(&dx, x.size() * 2) == hipSuccess;
        if (ok) {
            ok = hipMemcpy(dtr, tr.data(), tr.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dsuh, suh.data(), suh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dsvh, svh.data(), svh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) == hipSuccess;
        }
        const Exl3Weight w{static_cast<const std::uint16_t*>(dtr),
                           reinterpret_cast<const __half*>(dsuh),
                           reinterpret_cast<const __half*>(dsvh), bits, n, k};
        const std::size_t ws2 = exl3_linear_workspace_bytes(w, 4);  // sized for the T=4 SUP2 check
        ok = ok && hipMalloc(&dout, out_max) == hipSuccess && hipMalloc(&dws, ws2) == hipSuccess;
        if (!ok) {
            std::printf("    bits=%d FAIL: device allocation/copy\n", bits);
            ++failures;
            if (dtr) (void)hipFree(dtr);
            if (dsuh) (void)hipFree(dsuh);
            if (dsvh) (void)hipFree(dsvh);
            if (dx) (void)hipFree(dx);
            if (dout) (void)hipFree(dout);
            if (dws) (void)hipFree(dws);
            continue;
        }

        auto run = [&](int tokens, bool pair, bool deep, std::vector<float>& out) -> bool {
            try {
                g_gemv_pair_force = pair;
                g_gemv_deep_force = deep;
                const std::uint64_t pair_before = exl3_gemv_pair_launch_count();
                const std::uint64_t deep_before = exl3_gemv_deep_launch_count();
                const Bf16* input = static_cast<const Bf16*>(dx);
                exl3_linear(input, tokens, w, linear_store_f32(static_cast<float*>(dout)), dws,
                            ws2, nullptr);
                const bool took_pair = exl3_gemv_pair_launch_count() > pair_before;
                const bool took_deep = exl3_gemv_deep_launch_count() > deep_before;
                g_gemv_pair_force = false;
                g_gemv_deep_force = false;
                if (tokens == 1) {
                    const bool want_pair = pair;
                    const bool want_deep = deep && !pair;  // pair+deep is the pair kernel at D=4
                    if (took_pair != want_pair || took_deep != want_deep) {
                        std::printf("    bits=%d dispatch: pair=%d deep=%d wanted pair=%d deep=%d\n",
                                    bits, took_pair ? 1 : 0, took_deep ? 1 : 0,
                                    want_pair ? 1 : 0, want_deep ? 1 : 0);
                        return false;
                    }
                } else if (took_pair || took_deep) {
                    std::printf("    bits=%d T=%d: variant launched on a non-T=1 path\n", bits,
                                tokens);
                    return false;
                }
                if (hipDeviceSynchronize() != hipSuccess ||
                    hipMemcpy(out.data(), dout, out.size() * sizeof(float), hipMemcpyDeviceToHost) !=
                        hipSuccess) {
                    return false;
                }
                return true;
            } catch (const std::exception& e) {
                std::printf("    bits=%d T=%d FAIL: %s\n", bits, tokens, e.what());
                g_gemv_pair_force = false;
                g_gemv_deep_force = false;
                return false;
            }
        };

        std::vector<float> legacy1(static_cast<std::size_t>(n));
        const bool r0 = run(1, false, false, legacy1);
        const struct {
            bool pair, deep;
            const char* name;
        } modes[] = {{true, false, "pair"}, {false, true, "deep"}, {true, true, "pair+deep"}};
        bool eq_all = r0;
        for (const auto& m : modes) {
            std::vector<float> got(static_cast<std::size_t>(n));
            const bool r = run(1, m.pair, m.deep, got);
            const bool eq = r && std::memcmp(got.data(), legacy1.data(), got.size() * 4) == 0;
            std::printf("    bits=%d T=1 %-9s launch=%d bit_identical=%s\n", bits, m.name,
                        r ? 1 : 0, eq ? "yes" : "NO");
            eq_all = eq_all && eq;
        }
        std::vector<float> legacy2(2u * static_cast<std::size_t>(n));
        std::vector<float> variant2(legacy2.size());
        const bool r2 = run(2, false, false, legacy2) && run(2, true, true, variant2);
        const bool eq2 = r2 && std::memcmp(variant2.data(), legacy2.data(), variant2.size() * 4) == 0;
        std::printf("    bits=%d T=2 flags-off-identical=%s\n", bits, eq2 ? "yes" : "NO");
        failures += (!eq_all) + (!eq2);

        // QWR_SUP2_DENSE_UINT4 (T = 2..4): the uint4 coalesced double-buffered LDS reader must fill
        // the same [slice][token][n] partial plane as the master launch, so the whole output is
        // memcmp'd for every row count the kernel instantiates (the force hook keeps the env flag
        // out of the comparison: reference run has the reader off, variant run has it on).
        if (bits >= 4) {
            for (int tk : {2, 3, 4}) {
                const std::size_t rows = static_cast<std::size_t>(tk) * static_cast<std::size_t>(n);
                std::vector<float> ref(rows), got(rows);
                const bool ra = run(tk, false, false, ref);
                g_sup2_dense_force = true;
                const bool rb = run(tk, false, false, got);
                g_sup2_dense_force = false;
                const bool eq = ra && rb && std::memcmp(got.data(), ref.data(), rows * 4) == 0;
                std::printf("    bits=%d T=%d sup2_uint4 bit_identical=%s\n", bits, tk,
                            eq ? "yes" : "NO");
                failures += !eq;
            }
        }

        g_gemv_pair_force = false;
        g_gemv_deep_force = false;
        g_sup2_dense_force = false;
        (void)hipFree(dtr);
        (void)hipFree(dsuh);
        (void)hipFree(dsvh);
        (void)hipFree(dx);
        (void)hipFree(dout);
        (void)hipFree(dws);
    }

    // Large grid (2048x2048 / b6 = 256 CTAs): the deep flag must NOT select the deep kernel.
    {
        const int k = 2048, n = 2048, bits = 6;
        std::mt19937 rng(0x7206);
        const std::size_t tiles =
            static_cast<std::size_t>(k / 16) * static_cast<std::size_t>(n / 16);
        std::vector<std::uint16_t> tr(tiles * static_cast<std::size_t>(16 * bits));
        for (auto& v : tr) v = static_cast<std::uint16_t>(rng());
        std::vector<std::uint16_t> suh(static_cast<std::size_t>(k), 0x3c00u);
        std::vector<std::uint16_t> svh(static_cast<std::size_t>(n), 0x3c00u);
        std::vector<Bf16> x(static_cast<std::size_t>(k));
        for (auto& v : x) v = float_to_bf16(0.5f + static_cast<float>(rng() % 1000u) / 1000.0f);
        void *dtr = nullptr, *dsuh = nullptr, *dsvh = nullptr, *dx = nullptr, *dout = nullptr,
             *dws = nullptr;
        bool ok = hipMalloc(&dtr, tr.size() * 2) == hipSuccess &&
                  hipMalloc(&dsuh, suh.size() * 2) == hipSuccess &&
                  hipMalloc(&dsvh, svh.size() * 2) == hipSuccess &&
                  hipMalloc(&dx, x.size() * 2) == hipSuccess;
        if (ok) {
            ok = hipMemcpy(dtr, tr.data(), tr.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dsuh, suh.data(), suh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dsvh, svh.data(), svh.size() * 2, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) == hipSuccess;
        }
        const Exl3Weight w{static_cast<const std::uint16_t*>(dtr),
                           reinterpret_cast<const __half*>(dsuh),
                           reinterpret_cast<const __half*>(dsvh), bits, n, k};
        const std::size_t ws = exl3_linear_workspace_bytes(w, 1);
        ok = ok && hipMalloc(&dout, static_cast<std::size_t>(n) * 4) == hipSuccess &&
             hipMalloc(&dws, ws) == hipSuccess;
        if (ok) {
            std::vector<float> a(static_cast<std::size_t>(n)), b(a.size());
            auto run1 = [&](bool deep, std::vector<float>& out) {
                g_gemv_pair_force = false;
                g_gemv_deep_force = deep;
                const std::uint64_t before = exl3_gemv_deep_launch_count();
                const Bf16* input = static_cast<const Bf16*>(dx);
                exl3_linear(input, 1, w, linear_store_f32(static_cast<float*>(dout)), dws, ws,
                            nullptr);
                const bool took = exl3_gemv_deep_launch_count() > before;
                g_gemv_deep_force = false;
                if (hipDeviceSynchronize() != hipSuccess) return false;
                if (hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost) !=
                    hipSuccess)
                    return false;
                return !took;
            };
            const bool gate = run1(false, a) && run1(true, b);
            const bool eq = gate && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
            std::printf("    bits=6 large-grid (256 CTAs) deep-gated=%s\n", eq ? "yes" : "NO");
            failures += !eq;
        } else {
            std::printf("    bits=6 large-grid FAIL: device allocation/copy\n");
            ++failures;
        }
        g_gemv_deep_force = false;
        if (dtr) (void)hipFree(dtr);
        if (dsuh) (void)hipFree(dsuh);
        if (dsvh) (void)hipFree(dsvh);
        if (dx) (void)hipFree(dx);
        if (dout) (void)hipFree(dout);
        if (dws) (void)hipFree(dws);
    }

    g_gemv_pair_force = false;
    g_gemv_deep_force = false;
    std::printf("    %s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures;
}

}  // namespace

int exl3_gemv_pair_selftest() { return gemv_pair_selftest_impl(); }

int exl3_gemv_pair_field_selftest_host() {
    const int bad = gemv_pair_field_check_host();
    std::printf("gemv pair field math: bits 1..8 x 32 lanes x 64 tiles, %d mismatches\n", bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace qwr::kernels


