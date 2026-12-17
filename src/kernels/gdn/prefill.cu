// GDN prefill recurrence: an FP32-accurate chunked (WY) form over the leading T - T%64 tokens and
// the per-token recurrent kernel for the tail.
//
// Per chunk of 64 tokens and value head h (Q/K head h/2), with G_t = sum_{s<=t} g_s:
//   L[i][j]   = beta_i e^{G_i-G_j} (k_i . k_j)          (i > j)
//   Aqk[i][j] = e^{G_i-G_j} (q_i . k_j)                 (i >= j)
//   (I + L) [U | W] = [beta v | beta e^{G} k]           (forward substitution)
//   v_new     = U - W S^T
//   o_t       = scale * ((q_t e^{G_t}) S^T + sum_{s<=t} Aqk[t][s] v_new_s)
//   S         = S e^{G_63} + sum_t v_new_t (k_t e^{G_63-G_t})^T
// with S stored [v][k], q/k L2-normalized in FP32, and every intermediate FP32.
//
// LDS budget: stage 1 stages K only (q is read straight from the workspace; the 16 lanes that share
// a q row hit the same address, so the broadcast costs one transaction per row) because K + Q + L
// would exceed 64 KiB. Stage 2 keeps only the state tile, Aqk and v_new resident (~30 KiB), so two
// of its CTAs fit one CU; W, q and the decayed keys stream from the workspace with the same
// one-address-per-row pattern.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"
#include "kernels/common/mma_w32.cuh"

#include "core/device.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace gdn {

// ---------------------------------------------------------------------------------------------
// Direct per-token form for the prefill tail and short prefills (any width, eager). q/k are the
// raw BF16 columns of the conv output and are L2-normalized in-kernel.
// ---------------------------------------------------------------------------------------------
struct DirectParams {
    const hip_bfloat16* q;
    const hip_bfloat16* k;
    std::int64_t qk_ld;
    const hip_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    hip_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const hip_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) key[c] = raw.value[c] * scale;
}

static __global__ void __launch_bounds__(kThreads, 2) gdn_direct_kernel(const DirectParams p) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head % kQkHeadCount;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * kValueHeadCount + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = bf16_to_f32(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                           owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kWaveMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                to_bf16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

}  // namespace gdn

namespace {

using namespace gdn_dims;
using namespace gdn;

constexpr int kBT      = 64;       // chunk tokens
constexpr int kD       = 128;      // head dim
constexpr int kPad     = kD + 4;   // padded FP32 row stride of the [64][128] LDS tiles
constexpr int kApad    = kBT + 4;  // padded row stride of the [64][64] LDS tiles
constexpr int kPrefThreads = 256;
constexpr std::size_t kAlign = 256;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(std::string("gdn_prefill: ") + message);
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

struct ChunkBuffers {
    float* qn;     // [Tf][16][128] L2-normalized q
    float* kn;     // [Tf][16][128] L2-normalized k
    float* U;      // [Tf][32][128]
    float* W;      // [Tf][32][128]
    float* aqk;    // [C][32][64][64]
    float* eg;     // [Tf][32]  e^{G_t}
    float* ekd;    // [Tf][32]  e^{G_63 - G_t}
    float* dlast;  // [C][32]   e^{G_63}
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

PrefillLayout plan_prefill(std::int32_t tokens) {
    PrefillLayout layout{};
    const std::size_t full = static_cast<std::size_t>(tokens / kChunk * kChunk);
    if (full == 0) return layout;
    const std::size_t chunks = full / kChunk;
    gdn::LayoutBuilder b;
    layout.qn    = b.add(full * kKeyDim * sizeof(float), kAlign, "GDN normalized q");
    layout.kn    = b.add(full * kKeyDim * sizeof(float), kAlign, "GDN normalized k");
    layout.U     = b.add(full * kValueDim * sizeof(float), kAlign, "GDN U");
    layout.W     = b.add(full * kValueDim * sizeof(float), kAlign, "GDN W");
    layout.aqk   = b.add(chunks * kValueHeads * kBT * kBT * sizeof(float), kAlign, "GDN Aqk");
    layout.eg    = b.add(full * kValueHeads * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(full * kValueHeads * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

__device__ __forceinline__ float4 ld4(const float* p) { return load_vec<float4>(p); }
__device__ __forceinline__ void st4(float* p, float4 v) { store_vec<float4>(p, v); }
__device__ __forceinline__ float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}
// acc + a . b over 4 lanes, in order.
__device__ __forceinline__ float dot4(float4 a, float4 b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    return fmaf(a.w, b.w, acc);
}

// One wave per 128-wide head row; rows [0, Tf*16) are q heads, [Tf*16, 2*Tf*16) are k heads.
static __global__ void __launch_bounds__(256)
    l2norm_qk_kernel(const hip_bfloat16* __restrict__ conv_out, float* __restrict__ qn,
                     float* __restrict__ kn, std::int64_t head_rows) {
    const int lane         = static_cast<int>(threadIdx.x) & (kWaveSize - 1);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * 8 + threadIdx.x / kWaveSize;
    if (row >= 2 * head_rows) return;
    const bool is_key    = row >= head_rows;
    const std::int64_t r = is_key ? row - head_rows : row;
    const std::int64_t t = r / kQkHeads;
    const std::int64_t h = r - t * kQkHeads;
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    const RawQkLane raw   = load_raw_qk_lane(
        conv_out + t * kConvChannels + (is_key ? kKeyDim : 0) + h * kHeadDim, d);
    const float scale = head_l2_scale(lane_sumsq(raw.value), lane);
    st4((is_key ? kn : qn) + r * kHeadDim + d,
        make_float4(raw.value[0] * scale, raw.value[1] * scale, raw.value[2] * scale,
                    raw.value[3] * scale));
}

// One column of the WY forward substitution (I + L) x = rhs over the chunk's 64 rows, fully
// unrolled so every x[] index is a compile-time constant and the array stays in registers. The
// right-hand side is a template parameter rather than a runtime flag: a `c ? a : b` seed makes the
// compiler branch per row, which turns x[] into an addressable local array (272 B of stack, 800
// spill slots) and costs most of this kernel's time.
template <bool kValueSide, int kKStride = kPad>
__device__ __forceinline__ void wy_solve_column(const float* __restrict__ L,
                                                const float* __restrict__ scale,
                                                const float* __restrict__ kcol,
                                                const hip_bfloat16* __restrict__ vcol,
                                                float* __restrict__ dst) {
    float x[kBT];
#pragma unroll
    for (int i = 0; i < kBT; ++i) {
        const float seed =
            kValueSide ? bf16_to_f32(vcol[static_cast<std::int64_t>(i) * kConvChannels])
                       : kcol[i * kKStride];
        const float* __restrict__ li = L + i * kBT;
        float rhs = scale[i] * seed;
#pragma unroll
        for (int j = 0; j < i / 4; ++j) {
            const float4 l = ld4(li + 4 * j);
            rhs           = fmaf(-l.x, x[4 * j + 0], rhs);
            rhs           = fmaf(-l.y, x[4 * j + 1], rhs);
            rhs           = fmaf(-l.z, x[4 * j + 2], rhs);
            rhs           = fmaf(-l.w, x[4 * j + 3], rhs);
        }
#pragma unroll
        for (int j = (i / 4) * 4; j < i; ++j) rhs = fmaf(-li[j], x[j], rhs);
        x[i] = rhs;
    }
#pragma unroll
    for (int i = 0; i < kBT; ++i) dst[static_cast<std::int64_t>(i) * kValueDim] = x[i];
}

// Stage 1, one CTA per (chunk, value head): decays, L, Aqk and the WY solve for U and W.
constexpr int kPrepareSmemFloats = kBT * kPad + kBT * kBT + 3 * kBT;
static_assert(kPrepareSmemFloats * static_cast<int>(sizeof(float)) <= 64 * 1024,
              "prefill stage-1 LDS budget");

static __global__ void __launch_bounds__(kPrefThreads)
    chunk_prepare_kernel(const hip_bfloat16* __restrict__ v, const float* __restrict__ g,
                         const float* __restrict__ beta, ChunkBuffers ws) {
    extern __shared__ float4 smem4[];
    float* const Ks   = reinterpret_cast<float*>(smem4);  // [64][kPad]
    float* const L    = Ks + kBT * kPad;                  // [64][64]
    float* const G    = L + kBT * kBT;                    // [64]
    float* const Bt   = G + kBT;                          // [64] beta
    float* const BtEg = Bt + kBT;                         // [64] beta e^{G}

    const int tid         = static_cast<int>(threadIdx.x);
    const int chunk       = static_cast<int>(blockIdx.x);
    const int h           = static_cast<int>(blockIdx.y);
    const int qh          = h % kQkHeads;
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

    for (int i = tid; i < kBT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        const std::int64_t src = ((t0 + r) * kQkHeads + qh) * kD + c4;
        st4(Ks + r * kPad + c4, ld4(ws.kn + src));
    }
    if (tid < kBT) {
        Bt[tid] = beta[(t0 + tid) * kValueHeads + h];
        G[tid]  = g[(t0 + tid) * kValueHeads + h];
    }
    __syncthreads();
    if (tid == 0) {
        float running = 0.0f;
        for (int t = 0; t < kBT; ++t) {
            running += G[t];
            G[t] = running;
        }
    }
    __syncthreads();
    if (tid < kBT) {
        const float eg = expf(G[tid]);
        BtEg[tid]      = Bt[tid] * eg;
        ws.eg[(t0 + tid) * kValueHeads + h]  = eg;
        ws.ekd[(t0 + tid) * kValueHeads + h] = expf(G[kBT - 1] - G[tid]);
        if (tid == 0) ws.dlast[chunk * kValueHeads + h] = expf(G[kBT - 1]);
    }

    // K K^T and Q K^T: thread (ti, tj) owns rows ti + 16a and columns tj + 16b.
    {
        const int ti = tid / 16;
        const int tj = tid % 16;
        float kk[4][4] = {};
        float qk[4][4] = {};
        for (int c = 0; c < kD; c += 4) {
            float4 ki[4], qi[4], kj[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                ki[a] = ld4(Ks + (ti + 16 * a) * kPad + c);
                // q is read straight from the normalized workspace: the 16 threads that share a
                // row and c hit one address, so this is a single broadcast transaction.
                qi[a] = ld4(ws.qn + ((t0 + ti + 16 * a) * kQkHeads + qh) * kD + c);
                kj[a] = ld4(Ks + (tj + 16 * a) * kPad + c);
            }
#pragma unroll
            for (int a = 0; a < 4; ++a) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    kk[a][b] = dot4(ki[a], kj[b], kk[a][b]);
                    qk[a][b] = dot4(qi[a], kj[b], qk[a][b]);
                }
            }
        }
        float* const aqk =
            ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int i       = ti + 16 * a;
                const int j       = tj + 16 * b;
                // Select rather than multiply: e^{G_i - G_j} may overflow above the diagonal.
                const float decay = i >= j ? expf(G[i] - G[j]) : 0.0f;
                L[i * kBT + j]    = i > j ? Bt[i] * kk[a][b] * decay : 0.0f;
                aqk[i * kBT + j]  = i >= j ? qk[a][b] * decay : 0.0f;
            }
        }
    }
    __syncthreads();

    // Forward substitution, one column per thread: columns 0..127 solve U, 128..255 solve W. The
    // group is warp-uniform (128 is a multiple of the wave size), so branching once here keeps the
    // column loops branch-free.
    const int col = tid & (kD - 1);
    const hip_bfloat16* vcol = v + t0 * kConvChannels + static_cast<std::int64_t>(h) * kD + col;
    float* const dst = (tid < kD ? ws.U : ws.W) + (t0 * kValueHeads + h) * kD + col;
    if (tid < kD) {
        wy_solve_column<true>(L, Bt, Ks + col, vcol, dst);
    } else {
        wy_solve_column<false>(L, BtEg, Ks + col, vcol, dst);
    }
}

// Stage 2, one CTA per (value head, kVT-row value tile), sequential over chunks: v_new, outputs and
// the state update. Only the state tile, Aqk and v_new are resident in LDS (~30 KiB at kVT = 16,
// ~24 KiB at kVT = 8), so two of these CTAs fit one CU. W, q e^G and the decayed keys stream from
// the workspace: every lane group that shares a row hits one address, so a wave's load touches
// kBT / threads-per-token 16-byte segments.
template <int kVT>
struct ScanTile {
    static constexpr int kPerToken = kPrefThreads / kBT;  // threads that share a token
    static constexpr int kRows     = kVT / kPerToken;     // value rows per thread (phases a, b)
    static constexpr int kRowsC    = kVT / 4;             // value rows per thread (phase c)
    static constexpr int kFloats   = kVT * kPad + kBT * kApad + kBT * kVT + 2 * kBT;
    static_assert(kVT % kPerToken == 0, "scan tile rows must divide the thread groups");
    static_assert(kVT % 4 == 0, "scan tile row count must divide the phase-c thread groups");
};

template <int kVT>
static __global__ void __launch_bounds__(kPrefThreads)
    chunk_scan_kernel(const float* state_in, float* state_out, hip_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks) {
    using Tile = ScanTile<kVT>;
    extern __shared__ float4 smem4[];
    float* const S   = reinterpret_cast<float*>(smem4);  // [kVT][kPad] state rows v0..v0+kVT-1
    float* const A   = S + kVT * kPad;                   // [64][kApad] Aqk copy
    float* const Vn  = A + kBT * kApad;                  // [64][kVT] v_new
    float* const eg  = Vn + kBT * kVT;                   // [64]
    float* const ekd = eg + kBT;                         // [64]

    const int tid  = static_cast<int>(threadIdx.x);
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h % kQkHeads;
    const int v0   = static_cast<int>(blockIdx.y) * kVT;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    for (int i = tid; i < kVT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(S + r * kPad + c4, ld4(state_in + state_base + r * kD + c4));
    }

    // Phases a/b: thread (t, vg) owns token t and value rows vg + kPerToken * r (phase c has its
    // own tiling).
    const int t  = tid / Tile::kPerToken;
    const int vg = tid % Tile::kPerToken;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;
        if (tid < kBT) {
            eg[tid]  = ws.eg[(t0 + tid) * kValueHeads + h];
            ekd[tid] = ws.ekd[(t0 + tid) * kValueHeads + h];
        }
        const std::int64_t row = (t0 + t) * kValueHeads + h;
        const float* const wrow = ws.W + row * kD;
        const float* const qrow = ws.qn + ((t0 + t) * kQkHeads + qh) * kD;
        const float* const aqk =
            ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
        float acc[Tile::kRows];
#pragma unroll
        for (int r = 0; r < Tile::kRows; ++r)
            acc[r] = ws.U[row * kD + v0 + vg + Tile::kPerToken * r];
        for (int i = tid; i < kBT * (kBT / 4); i += kPrefThreads) {
            const int r  = i / (kBT / 4);
            const int c4 = (i % (kBT / 4)) * 4;
            st4(A + r * kApad + c4, ld4(aqk + r * kBT + c4));
        }
        __syncthreads();

        // (a) v_new = U - W S^T.
        for (int c = 0; c < kD; c += 4) {
            const float4 w = ld4(wrow + c);
#pragma unroll
            for (int r = 0; r < Tile::kRows; ++r) {
                const float4 s = ld4(S + (vg + Tile::kPerToken * r) * kPad + c);
                acc[r] = fmaf(-w.x, s.x, acc[r]);
                acc[r] = fmaf(-w.y, s.y, acc[r]);
                acc[r] = fmaf(-w.z, s.z, acc[r]);
                acc[r] = fmaf(-w.w, s.w, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < Tile::kRows; ++r) Vn[t * kVT + vg + Tile::kPerToken * r] = acc[r];
        __syncthreads();

        // (b) outputs from the pre-chunk state and the intra-chunk term.
        float o[Tile::kRows] = {};
        const float egt      = eg[t];
        for (int c = 0; c < kD; c += 4) {
            const float4 q = scale4(ld4(qrow + c), egt);
#pragma unroll
            for (int r = 0; r < Tile::kRows; ++r) {
                o[r] = dot4(q, ld4(S + (vg + Tile::kPerToken * r) * kPad + c), o[r]);
            }
        }
        for (int s = 0; s <= t; s += 4) {
            const float4 a = ld4(A + t * kApad + s);
#pragma unroll
            for (int r = 0; r < Tile::kRows; ++r) {
                const int vr = vg + Tile::kPerToken * r;
                o[r] = fmaf(a.x, Vn[(s + 0) * kVT + vr], o[r]);
                o[r] = fmaf(a.y, Vn[(s + 1) * kVT + vr], o[r]);
                o[r] = fmaf(a.z, Vn[(s + 2) * kVT + vr], o[r]);
                o[r] = fmaf(a.w, Vn[(s + 3) * kVT + vr], o[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < Tile::kRows; ++r) {
            out[(t0 + t) * kValueDim + static_cast<std::int64_t>(h) * kD + v0 + vg +
                Tile::kPerToken * r] = to_bf16(o[r] * kOutputScale);
        }
        __syncthreads();

        // (c) S = S e^{G_63} + sum_t v_new_t (k_t e^{G_63 - G_t})^T.
        const float dl = ws.dlast[chunk * kValueHeads + h];
        {
            // Thread (vq, kq, half): state rows kRowsC*vq.., key columns 4kq..4kq+3, tokens
            // [32 half, 32 half + 32). The upper half's partial sums go through A (free after
            // phase b) and the lower half adds them after its own tokens.
            constexpr int kRc = Tile::kRowsC;
            const int vq      = tid / 64;
            const int kq      = (tid / 2) % 32;
            const int half    = tid % 2;
            const int r0      = kRc * vq;
            float4 st[kRc];
#pragma unroll
            for (int r = 0; r < kRc; ++r) {
                st[r] = half == 0 ? scale4(ld4(S + (r0 + r) * kPad + 4 * kq), dl)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const float* const kbase =
                ws.kn + ((t0 + half * (kBT / 2)) * kQkHeads + qh) * kD + 4 * kq;
#pragma unroll 4
            for (int i = 0; i < kBT / 2; ++i) {
                const int tt    = half * (kBT / 2) + i;
                const float4 kd = scale4(
                    ld4(kbase + static_cast<std::int64_t>(i) * kQkHeads * kD), ekd[tt]);
                float vr[kRc];
                if constexpr (kRc == 4) {
                    const float4 vn = ld4(Vn + tt * kVT + r0);
                    vr[0]           = vn.x;
                    vr[1]           = vn.y;
                    vr[2]           = vn.z;
                    vr[3]           = vn.w;
                } else {
                    const float2 vn = load_vec<float2>(Vn + tt * kVT + r0);
                    vr[0]           = vn.x;
                    vr[1]           = vn.y;
                }
#pragma unroll
                for (int r = 0; r < kRc; ++r) {
                    st[r].x = fmaf(kd.x, vr[r], st[r].x);
                    st[r].y = fmaf(kd.y, vr[r], st[r].y);
                    st[r].z = fmaf(kd.z, vr[r], st[r].z);
                    st[r].w = fmaf(kd.w, vr[r], st[r].w);
                }
            }
            float* const partial = A;  // [kVT][128]
            if (half == 1) {
#pragma unroll
                for (int r = 0; r < kRc; ++r) st4(partial + (r0 + r) * kD + 4 * kq, st[r]);
            }
            __syncthreads();
            if (half == 0) {
#pragma unroll
                for (int r = 0; r < kRc; ++r) {
                    const float4 pp = ld4(partial + (r0 + r) * kD + 4 * kq);
                    st4(S + (r0 + r) * kPad + 4 * kq,
                        make_float4(st[r].x + pp.x, st[r].y + pp.y, st[r].z + pp.z,
                                    st[r].w + pp.w));
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < kVT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(state_out + state_base + r * kD + c4, ld4(S + r * kPad + c4));
    }
}

// Value rows per scan CTA. The kernel is written for any kVT that divides the 4 threads-per-token
// groups and the 4 phase-c row groups; 16 puts four value rows on every thread (fewest LDS
// transactions per FMA) and makes each CTA read every W / Aqk row of its chunk once and every q / k
// row twice. kVT = 8 also builds (24.0 KiB) and doubles the CTA count for a shorter tail wave, but
// it doubles the redundant reads and llvm currently gives it 142 VGPRs, which drops it back to one
// CTA per CU, so 16 is the tile that actually reaches two CTAs per CU.
constexpr int kScanVTile = 16;

template <int kVT>
constexpr int scan_smem_bytes() {
    return ScanTile<kVT>::kFloats * static_cast<int>(sizeof(float));
}
static_assert(scan_smem_bytes<kScanVTile>() <= 64 * 1024, "prefill stage-2 LDS budget");
static_assert(2 * scan_smem_bytes<kScanVTile>() <= 64 * 1024,
              "prefill stage-2 must fit two CTAs per CU");

// QWR_C14_GDN_PREFILL_WMMA=1 (default OFF): RDNA3 16x16x16 BF16 WMMA for GDN prefill recurrence.
// Replaces scalar FP32 dot4 matmuls in chunk_prepare (K K^T, Q K^T) and chunk_scan (W S^T,
// (q e^G) S^T, Aqk Vn, Vn^T (k e^{G_63-G_t})) with Wave32 BF16 WMMA while keeping the recurrent
// state S in FP32 across chunks.
static __global__ void __launch_bounds__(kPrefThreads)
    chunk_prepare_wmma_kernel(const hip_bfloat16* __restrict__ v, const float* __restrict__ g,
                              const float* __restrict__ beta, ChunkBuffers ws) {
    // Overlay Kb[64][128] + Qb[64][128] (32 KiB) with FP32 Ks[64][128] (32 KiB) used after WMMA.
    __shared__ __align__(16) union {
        struct {
            hip_bfloat16 Kb[kBT][kD];
            hip_bfloat16 Qb[kBT][kD];
        } bf;
        float Ks[kBT][kD];
    } u;
    __shared__ __align__(16) float L[kBT * kBT];
    __shared__ float G[kBT];
    __shared__ float Bt[kBT];
    __shared__ float BtEg[kBT];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int chunk       = static_cast<int>(blockIdx.x);
    const int h           = static_cast<int>(blockIdx.y);
    const int qh          = h % kQkHeads;
    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

    // Load K and Q as BF16 into LDS (coalesced float4 loads).
    for (int i = tid; i < kBT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        const std::int64_t src = ((t0 + r) * kQkHeads + qh) * kD + c4;
        const float4 kf        = ld4(ws.kn + src);
        const float4 qf        = ld4(ws.qn + src);
        u.bf.Kb[r][c4 + 0]     = to_bf16(kf.x);
        u.bf.Kb[r][c4 + 1]     = to_bf16(kf.y);
        u.bf.Kb[r][c4 + 2]     = to_bf16(kf.z);
        u.bf.Kb[r][c4 + 3]     = to_bf16(kf.w);
        u.bf.Qb[r][c4 + 0]     = to_bf16(qf.x);
        u.bf.Qb[r][c4 + 1]     = to_bf16(qf.y);
        u.bf.Qb[r][c4 + 2]     = to_bf16(qf.z);
        u.bf.Qb[r][c4 + 3]     = to_bf16(qf.w);
    }
    if (tid < kBT) {
        Bt[tid] = beta[(t0 + tid) * kValueHeads + h];
        G[tid]  = g[(t0 + tid) * kValueHeads + h];
    }
    __syncthreads();
    if (tid == 0) {
        float running = 0.0f;
        for (int t = 0; t < kBT; ++t) {
            running += G[t];
            G[t] = running;
        }
    }
    __syncthreads();
    if (tid < kBT) {
        const float eg = expf(G[tid]);
        BtEg[tid]      = Bt[tid] * eg;
        ws.eg[(t0 + tid) * kValueHeads + h]  = eg;
        ws.ekd[(t0 + tid) * kValueHeads + h] = expf(G[kBT - 1] - G[tid]);
        if (tid == 0) ws.dlast[chunk * kValueHeads + h] = expf(G[kBT - 1]);
    }

    // 8 warps cover the 4x4 grid of 16x16 tiles (2 tiles per warp). Skip strictly upper tiles.
    float* const aqk =
        ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
    const int ti = warp >> 1;          // 0..3
    const int tj0 = (warp & 1) * 2;    // 0 or 2
    const int i0  = ti * 16;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int tj = tj0 + sub;
        const int j0 = tj * 16;
        if (ti < tj) {
            const int i = i0 + wmma::c_row(lane);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int j      = j0 + wmma::c_col(l, lane);
                L[i * kBT + j]   = 0.0f;
                aqk[i * kBT + j] = 0.0f;
            }
            continue;
        }
        wmma::FragmentC acc_kk{};
        wmma::FragmentC acc_qk{};
#pragma unroll
        for (int c = 0; c < kD; c += 16) {
            wmma::FragmentAB<hip_bfloat16> fkj, fki, fqi;
            wmma::load_ldmatrix(fkj, &u.bf.Kb[j0][c], kD);
            wmma::load_ldmatrix(fki, &u.bf.Kb[i0][c], kD);
            wmma::load_ldmatrix(fqi, &u.bf.Qb[i0][c], kD);
            wmma::mma_f32(acc_kk, fkj, fki);
            wmma::mma_f32(acc_qk, fkj, fqi);
        }
        const int i   = i0 + wmma::c_row(lane);
        const float gi = G[i];
        const float bi = Bt[i];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int j       = j0 + wmma::c_col(l, lane);
            const float decay = i >= j ? expf(gi - G[j]) : 0.0f;
            L[i * kBT + j]    = i > j ? bi * acc_kk.x[l] * decay : 0.0f;
            aqk[i * kBT + j]  = i >= j ? acc_qk.x[l] * decay : 0.0f;
        }
    }
    __syncthreads();

    // Reload FP32 K into u.Ks (L2 hot) for exact FP32 WY forward substitution.
    for (int i = tid; i < kBT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        const std::int64_t src = ((t0 + r) * kQkHeads + qh) * kD + c4;
        st4(&u.Ks[r][c4], ld4(ws.kn + src));
    }
    __syncthreads();

    const int col            = tid & (kD - 1);
    const hip_bfloat16* vcol = v + t0 * kConvChannels + static_cast<std::int64_t>(h) * kD + col;
    float* const dst         = (tid < kD ? ws.U : ws.W) + (t0 * kValueHeads + h) * kD + col;
    if (tid < kD) {
        wy_solve_column<true, kD>(L, Bt, &u.Ks[0][col], vcol, dst);
    } else {
        wy_solve_column<false, kD>(L, BtEg, &u.Ks[0][col], vcol, dst);
    }
}

// Stage 2 WMMA: 26.5 KiB LDS (fits 2 CTAs/CU on gfx1101), FP32 state S across chunks, BF16 WMMA
// for W S^T, (q e^G) S^T, Aqk Vn, and Vn^T (k e^{G_63-G_t}).
static __global__ void __launch_bounds__(kPrefThreads, 2)
    chunk_scan_wmma_kernel(const float* __restrict__ state_in, float* __restrict__ state_out,
                           hip_bfloat16* __restrict__ out, ChunkBuffers ws, int chunks) {
    constexpr int kVT = 16;
    __shared__ __align__(16) float S[kVT][kD];             // 8 KiB (FP32 state)
    __shared__ __align__(16) hip_bfloat16 Sb[kVT][kD];     // 4 KiB (BF16 shadow of S)
    __shared__ __align__(16) hip_bfloat16 VnT[kVT][kBT];   // 2 KiB (transposed BF16 v_new)
    __shared__ __align__(16) union {
        hip_bfloat16 m64[kBT][64];     // [64][64] for W, Q*eg, Aqk (8 KiB)
        hip_bfloat16 kt[kD][32];       // [128][32] for transposed K*ekd (8 KiB)
    } tile;
    __shared__ float eg[kBT];
    __shared__ float ekd[kBT];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h % kQkHeads;
    const int v0   = static_cast<int>(blockIdx.y) * kVT;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    for (int i = tid; i < kVT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(&S[r][c4], ld4(state_in + state_base + r * kD + c4));
    }
    __syncthreads();

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;
        // Cast FP32 S -> BF16 Sb + load chunk decays.
        for (int i = tid; i < kVT * (kD / 4); i += kPrefThreads) {
            const int r    = i / (kD / 4);
            const int c4   = (i % (kD / 4)) * 4;
            const float4 s = ld4(&S[r][c4]);
            Sb[r][c4 + 0]  = to_bf16(s.x);
            Sb[r][c4 + 1]  = to_bf16(s.y);
            Sb[r][c4 + 2]  = to_bf16(s.z);
            Sb[r][c4 + 3]  = to_bf16(s.w);
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[(t0 + tid) * kValueHeads + h];
            ekd[tid] = ws.ekd[(t0 + tid) * kValueHeads + h];
        }
        __syncthreads();

        // (a) v_new = U - W S^T: warps 0..3 own token tiles [0..15]..[48..63].
        wmma::FragmentC acc_ws{};
        for (int k0 = 0; k0 < kD; k0 += 64) {
            for (int i = tid; i < kBT * 16; i += kPrefThreads) {
                const int r  = i >> 4;
                const int c4 = (i & 15) * 4;
                const std::int64_t row = (t0 + r) * kValueHeads + h;
                const float4 wv        = ld4(ws.W + row * kD + k0 + c4);
                tile.m64[r][c4 + 0]    = to_bf16(wv.x);
                tile.m64[r][c4 + 1]    = to_bf16(wv.y);
                tile.m64[r][c4 + 2]    = to_bf16(wv.z);
                tile.m64[r][c4 + 3]    = to_bf16(wv.w);
            }
            __syncthreads();
            if (warp < 4) {
                const int wt0 = warp * 16;
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::FragmentAB<hip_bfloat16> fs, fw;
                    wmma::load_ldmatrix(fs, &Sb[0][k0 + kk], kD);
                    wmma::load_ldmatrix(fw, &tile.m64[wt0][kk], 64);
                    wmma::mma_f32(acc_ws, fs, fw);
                }
            }
            __syncthreads();
        }
        if (warp < 4) {
            const int t            = warp * 16 + wmma::c_row(lane);
            const std::int64_t row = (t0 + t) * kValueHeads + h;
            const float* urow      = ws.U + row * kD + v0;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int vr = wmma::c_col(l, lane);
                VnT[vr][t]   = to_bf16(urow[vr] - acc_ws.x[l]);
            }
        }
        __syncthreads();

        // (b1) o = (q e^G) S^T: warps 0..3 own token tiles [0..15]..[48..63].
        wmma::FragmentC acc_o{};
        for (int k0 = 0; k0 < kD; k0 += 64) {
            for (int i = tid; i < kBT * 16; i += kPrefThreads) {
                const int r  = i >> 4;
                const int c4 = (i & 15) * 4;
                const float egt = eg[r];
                const float4 qv = scale4(ld4(ws.qn + ((t0 + r) * kQkHeads + qh) * kD + k0 + c4), egt);
                tile.m64[r][c4 + 0] = to_bf16(qv.x);
                tile.m64[r][c4 + 1] = to_bf16(qv.y);
                tile.m64[r][c4 + 2] = to_bf16(qv.z);
                tile.m64[r][c4 + 3] = to_bf16(qv.w);
            }
            __syncthreads();
            if (warp < 4) {
                const int wt0 = warp * 16;
#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::FragmentAB<hip_bfloat16> fs, fq;
                    wmma::load_ldmatrix(fs, &Sb[0][k0 + kk], kD);
                    wmma::load_ldmatrix(fq, &tile.m64[wt0][kk], 64);
                    wmma::mma_f32(acc_o, fs, fq);
                }
            }
            __syncthreads();
        }

        // (b2) o += Aqk * Vn: load Aqk[64][64] BF16 into tile.m64.
        const float* const aqk =
            ws.aqk + (static_cast<std::int64_t>(chunk) * kValueHeads + h) * kBT * kBT;
        for (int i = tid; i < kBT * 16; i += kPrefThreads) {
            const int r         = i >> 4;
            const int c4        = (i & 15) * 4;
            const float4 av     = ld4(aqk + r * kBT + c4);
            tile.m64[r][c4 + 0] = to_bf16(av.x);
            tile.m64[r][c4 + 1] = to_bf16(av.y);
            tile.m64[r][c4 + 2] = to_bf16(av.z);
            tile.m64[r][c4 + 3] = to_bf16(av.w);
        }
        __syncthreads();
        if (warp < 4) {
            const int wt0 = warp * 16;
#pragma unroll
            for (int ss = 0; ss < kBT; ss += 16) {
                wmma::FragmentAB<hip_bfloat16> fv, fa;
                wmma::load_ldmatrix(fv, &VnT[0][ss], kBT);
                wmma::load_ldmatrix(fa, &tile.m64[wt0][ss], 64);
                wmma::mma_f32(acc_o, fv, fa);
            }
            const int t = wt0 + wmma::c_row(lane);
            hip_bfloat16* dst =
                out + (t0 + t) * kValueDim + static_cast<std::int64_t>(h) * kD + v0;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int vr = wmma::c_col(l, lane);
                dst[vr]      = to_bf16(acc_o.x[l] * kOutputScale);
            }
        }
        __syncthreads();

        // (c) S = S * dl + Vn^T * (K * ekd): all 8 warps own 16 key columns each (kc = warp * 16).
        const float dl = ws.dlast[chunk * kValueHeads + h];
        wmma::FragmentC acc_s{};
        const int kc = warp * 16;
        for (int tt0 = 0; tt0 < kBT; tt0 += 32) {
            for (int i = tid; i < 32 * (kD / 4); i += kPrefThreads) {
                const int tr     = i / (kD / 4);
                const int c4     = (i % (kD / 4)) * 4;
                const float ekdt = ekd[tt0 + tr];
                const float4 kv  = scale4(
                    ld4(ws.kn + ((t0 + tt0 + tr) * kQkHeads + qh) * kD + c4), ekdt);
                tile.kt[c4 + 0][tr] = to_bf16(kv.x);
                tile.kt[c4 + 1][tr] = to_bf16(kv.y);
                tile.kt[c4 + 2][tr] = to_bf16(kv.z);
                tile.kt[c4 + 3][tr] = to_bf16(kv.w);
            }
            __syncthreads();
#pragma unroll
            for (int ss = 0; ss < 32; ss += 16) {
                wmma::FragmentAB<hip_bfloat16> fk, fv;
                wmma::load_ldmatrix(fk, &tile.kt[kc][ss], 32);
                wmma::load_ldmatrix(fv, &VnT[0][tt0 + ss], kBT);
                wmma::mma_f32(acc_s, fk, fv);
            }
            __syncthreads();
        }
        const int vr = wmma::c_row(lane);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int kcol = kc + wmma::c_col(l, lane);
            S[vr][kcol]    = fmaf(S[vr][kcol], dl, acc_s.x[l]);
        }
        __syncthreads();
    }

    for (int i = tid; i < kVT * (kD / 4); i += kPrefThreads) {
        const int r  = i / (kD / 4);
        const int c4 = (i % (kD / 4)) * 4;
        st4(state_out + state_base + r * kD + c4, ld4(&S[r][c4]));
    }
}

// Dynamic LDS above 48 KiB needs an explicit opt-in; prefill is eager, so this is never inside a
// graph capture.
void configure_smem(const void* kernel, int bytes) {
    (void)hipFuncSetAttribute(kernel, hipFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

template <int kVT>
void launch_scan(const float* state_in, float* state_out, hip_bfloat16* core,
                 const ChunkBuffers& ws, int chunks, hipStream_t stream) {
    constexpr int smem = scan_smem_bytes<kVT>();
    configure_smem((const void*)chunk_scan_kernel<kVT>, smem);
    chunk_scan_kernel<kVT>
        <<<dim3(kValueHeads, kHeadDim / kVT), kPrefThreads, smem, stream>>>(state_in, state_out,
                                                                          core, ws, chunks);
    QWR_HIP_CHECK(hipGetLastError());
}

}  // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens) {
    require(tokens >= 1, "tokens must be positive");
    return plan_prefill(tokens).total;
}

void gdn_prefill(const hip_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, hip_bfloat16* core, std::int32_t tokens,
                 void* workspace, std::size_t workspace_bytes, hipStream_t stream) {
    require(tokens >= 1, "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "invalid tensor pointer");
    const PrefillLayout layout = plan_prefill(tokens);
    const std::int32_t full    = tokens / kChunk * kChunk;
    const std::int32_t tail    = tokens - full;

    if (full > 0) {
        require(workspace_bytes >= layout.total, "workspace too small");
        ChunkBuffers ws{};
        ws.qn    = static_cast<float*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn    = static_cast<float*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U     = static_cast<float*>(layout.U.bind(workspace, workspace_bytes));
        ws.W     = static_cast<float*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk   = static_cast<float*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));
        const int chunks = full / kChunk;

        const std::int64_t head_rows = static_cast<std::int64_t>(full) * kQkHeads;
        static const bool split = std::getenv("QWR_GDN_SPLIT") != nullptr;
        static hipEvent_t se[4] = {};
        if (split && se[0] == nullptr) {
            for (auto& e : se) (void)hipEventCreate(&e);
        }
        if (split) (void)hipEventRecord(se[0], stream);
        l2norm_qk_kernel<<<static_cast<unsigned>((2 * head_rows + 7) / 8), 256, 0, stream>>>(
            conv_out, ws.qn, ws.kn, head_rows);
        QWR_HIP_CHECK(hipGetLastError());
        if (split) (void)hipEventRecord(se[1], stream);

        static const bool c14_gdn_wmma = [] {
            const char* v = std::getenv("QWR_C14_GDN_PREFILL_WMMA");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (c14_gdn_wmma) {
            chunk_prepare_wmma_kernel<<<dim3(chunks, kValueHeads), kPrefThreads, 0, stream>>>(
                conv_out + 2 * kKeyDim, g, beta, ws);
            QWR_HIP_CHECK(hipGetLastError());
            if (split) (void)hipEventRecord(se[2], stream);
            chunk_scan_wmma_kernel<<<dim3(kValueHeads, kHeadDim / 16), kPrefThreads, 0, stream>>>(
                state_in, state_out, core, ws, chunks);
            QWR_HIP_CHECK(hipGetLastError());
        } else {
            constexpr int prepare_smem = kPrepareSmemFloats * static_cast<int>(sizeof(float));
            configure_smem((const void*)chunk_prepare_kernel, prepare_smem);
            chunk_prepare_kernel<<<dim3(chunks, kValueHeads), kPrefThreads, prepare_smem, stream>>>(
                conv_out + 2 * kKeyDim, g, beta, ws);
            QWR_HIP_CHECK(hipGetLastError());
            if (split) (void)hipEventRecord(se[2], stream);

            launch_scan<kScanVTile>(state_in, state_out, core, ws, chunks, stream);
        }
        if (split) {
            (void)hipEventRecord(se[3], stream);
            (void)hipStreamSynchronize(stream);
            float t[3];
            for (int i = 0; i < 3; ++i) (void)hipEventElapsedTime(&t[i], se[i], se[i + 1]);
            std::printf("[gdn.split] T=%d l2norm=%.2f prepare=%.2f scan=%.2f ms\n", tokens, t[0],
                        t[1], t[2]);
        }
    }

    if (tail > 0) {
        gdn::DirectParams p{};
        const hip_bfloat16* rows = conv_out + static_cast<std::int64_t>(full) * kConvChannels;
        p.q           = rows;
        p.k           = rows + kKeyDim;
        p.qk_ld       = kConvChannels;
        p.v           = rows + 2 * kKeyDim;
        p.v_ld        = kConvChannels;
        p.g           = g + static_cast<std::int64_t>(full) * kValueHeads;
        p.beta        = beta + static_cast<std::int64_t>(full) * kValueHeads;
        // After full chunks the running state lives in state_out.
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + static_cast<std::int64_t>(full) * kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<<<dim3(kValueHeads, 1, kHeadDim / gdn::kBlockDv),
                                 dim3(kWaveSize, gdn::kNumWarps), 0, stream>>>(p);
        QWR_HIP_CHECK(hipGetLastError());
    }
}

}  // namespace qwr::kernels
