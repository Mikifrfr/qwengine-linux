// MoE decode/verify expert kernels (Q4 blueprint §3.5.3, §5.7 QR3 deliverables 2).
//
// Three launches per layer, all hipGraph-capture safe (no allocation, no sync):
//   moe_quant_act_kernel     act (bf16) -> q8_1, once per step instead of once per down block
//   moe_up_kernel            fused gate+up+SwiGLU
//   moe_down_kernel          fused down + weighted combine + shared expert + 4-stream GR write
//
// Expert deduplication: `moe_route_decode` produced the (unique expert, slot mask) list. A block
// only runs for one entry of that list and then decodes each weight row once, dotting it against
// every token of the mask. With T=8 that is ~55 weight streams instead of 64.
//
// OPT3 (RDNA3 speed pass) changes, all measured on RX 7800 XT / gfx1101:
//   * the gate/up and down decodes are compile-time specialised on the ggml type (no runtime
//     `switch` inside the unrolled group loops), the IQ formats skip the zero min term and the
//     256-value block header (d, dmin) is converted once per block instead of once per group;
//   * byte signs are folded with a carry-free per-byte xor + increment (all IQ lattice
//     magnitudes are 1..62, so `(mag ^ smask) + (smask & 0x01010101)` is byte-exact twos
//     complement and replaces ~16 ALU ops per 4 values with 3);
//   * the gate/up pass runs one output row per warp (lane = 4 * superblock + group-pair) and
//     reads the q8_1 activations straight from the (L1-resident) xq rows instead of staging
//     18 KB in LDS. The row-per-warp mapping is what unlocked the pass: the previous
//     8-rows-per-warp mapping pulled a 32 B sector for every 4 B dword and lost ~4x on DRAM
//     (verified by aliasing all experts onto one L2-resident expert in the microbenchmark);
//   * both passes specialise the dominant one-token-per-expert case (55..61 of 64 slots even
//     at M = 8) into a scalar double-accumulator loop with no predicated token iterations;
//   * the down pass reads the activation q8_1 blocks from a once-quantized global plane (`aq`,
//     carved out of the decode workspace tail) instead of having every block re-quantize all
//     64*16 blocks, so its LDS footprint is just the s_y tile and its geometry shrank to four
//     output channels per 128-thread block.
//
// Weight rows are consumed by one lane group (4 lanes per row for gate/up, 8 for down) and
// dotted with q8_1 activations through V_DOT4_I32_IU8.

#include "kernels/moe/moe.h"

#include "kernels/common/pdl.cuh"
#include "kernels/moe/moe_dot.cuh"

#include <stdexcept>
#include <string>

namespace qwr::kernels {
namespace {

using namespace moe_quant;

// One 8-bit token byte out of an expert-major slot mask (`kMoeMaskWords` uint64 words; word w
// holds tokens 8w..8w+7). The old single-word reads were undefined for tokens 8..15.
__device__ __forceinline__ std::uint32_t slot_mask_byte(std::uint64_t mw0, std::uint64_t mw1,
                                                        int t) {
    const std::uint64_t w = (t < 8) ? mw0 : mw1;
    return static_cast<std::uint32_t>((w >> (8 * (t & 7))) & 0xffull);
}

// ------------------------------------------------------------------------------ gate/up pass
// One output row per warp: lane = 4 * superblock + group-pair (b = lane >> 2, t = lane & 3).
// That keeps the whole 528..1152 B weight row of a warp inside two cache lines' worth of
// in-flight sectors and lets the 32 lanes fetch the row as one contiguous run, which is what
// the scattered (8 rows x 4 lane-groups) mapping of the previous version got wrong: it pulled
// a 32 B sector for every 4 B dword and re-fetched them from L2/DRAM, so the pass ran at ~90 of
// 624 GB/s. `hot` microbenchmarks (all experts aliased onto one L2-resident expert) show the
// old mapping losing 4x on DRAM while the new one stays latency bound.
constexpr int kUpWarps        = 4;
constexpr int kUpRowsPerBlock = kUpWarps;   // one row per warp
constexpr int kUpRowTiles     = kMoeInter / kUpRowsPerBlock;      // 128

// ---------------------------------------------------------------------------------- down pass
// Geometry measured on gfx1101 (M = 1 and M = 8, IQ2_XXS / IQ2_S): four output channels per
// block (one 4-row warp group, four experts in flight) is ~2x faster than the original
// 16-channel / 16-warp tile. The combine phase at the end only runs kDownTile * kMoeMaxTokens
// threads, so a narrower tile keeps that tail short while the 128-thread blocks leave the
// s_y tile and the occupancy budget free.
constexpr int kDownGroups      = 1;   // 4-channel column groups of W2 per expert
constexpr int kDownPar         = 8;   // experts in flight per round
constexpr int kDownWarps       = kDownGroups * kDownPar;
constexpr int kDownTile        = 4 * kDownGroups;   // output channels per block
constexpr int kDownBlocks      = kMoeHidden / kDownTile;   // 512
constexpr int kDownLanesPerRow = 8;   // 64 reduction values per lane (K = 512)
constexpr int kDownAqBlocks    = kMoeSlots * kMoeActBlocks;  // 128 slots x 16 q8_1 blocks

// ------------------------------------------------------------------------- weight stream binds
// A "stream" is one projection's ggml type, bound either at compile time (the fast path: gate
// and up of this model carry the same type) or at runtime (the rare mixed-type layer).
template <QType T>
struct TypedStream {
    struct Head {
        BlockHead<T> h;
    };
    static constexpr bool kMin = has_min_term(T);
    static constexpr int kBytes = block_bytes(T);
    __device__ __forceinline__ static Head head(std::uint32_t, const std::uint8_t* b) {
        return Head{block_head<T>(b)};
    }
    __device__ __forceinline__ static void load(const Head& h, int g, WGroup& o) {
        load_group_t<T>(h.h, g, o);
    }
    __device__ __forceinline__ static float dot(const Head&, const WGroup& w, const Q8Reg& q) {
        return dot_q8_reg<T>(w, q);
    }
};

struct RuntimeStream {
    struct Head {
        const std::uint8_t* b;
        std::uint32_t rt;
    };
    static constexpr bool kMin = true;  // the type (hence the min term) is only known at run time
    static constexpr int kBytes = 0;
    __device__ __forceinline__ static Head head(std::uint32_t rt, const std::uint8_t* b) {
        return Head{b, rt};
    }
    __device__ __forceinline__ static void load(const Head& h, int g, WGroup& o) {
        load_group(h.rt, h.b, g, o);
    }
    __device__ __forceinline__ static float dot(const Head& h, const WGroup& w, const Q8Reg& q) {
        int a0 = dp4a(w.w[0], q.w[0], 0);
        a0 = dp4a(w.w[1], q.w[1], a0);
        a0 = dp4a(w.w[2], q.w[2], a0);
        a0 = dp4a(w.w[3], q.w[3], a0);
        int a1 = dp4a(w.w[4], q.w[4], 0);
        a1 = dp4a(w.w[5], q.w[5], a1);
        a1 = dp4a(w.w[6], q.w[6], a1);
        a1 = dp4a(w.w[7], q.w[7], a1);
        const float r = q.d * (w.d[0] * static_cast<float>(a0) + w.d[1] * static_cast<float>(a1));
        const QType t = static_cast<QType>(h.rt);
        if (t == QType::Q2_K || t == QType::Q4_K) {
            return r + q.d * (w.bias[0] * q.s0 + w.bias[1] * q.s1);
        }
        return r;
    }
};

// ------------------------------------------------------------------------------------ up work
// One warp per output row: lane = 4 * superblock + group-pair (b = lane >> 2, t = lane & 3).
// The 32 lanes of a warp walk the row as one contiguous 528..1152 B run, so every 32 B sector
// the DRAM/L2 hands out is consumed by the instructions of the same warp while it is hot.
template <bool Single, class GS, class US>
__device__ __forceinline__ void up_row(const std::uint8_t* gbase, const std::uint8_t* ubase,
                                       std::uint32_t gt, std::uint32_t ut, int b, int t,
                                       unsigned tb, const MoeQ8_1* __restrict__ xq,
                                       float (&acc_g)[Single ? 1 : kMoeMaxTokens],
                                       float (&acc_u)[Single ? 1 : kMoeMaxTokens]) {
    constexpr int N = Single ? 1 : kMoeMaxTokens;
    const int gbs = GS::kBytes != 0 ? GS::kBytes : block_bytes(static_cast<QType>(gt));
    const int ubs = US::kBytes != 0 ? US::kBytes : block_bytes(static_cast<QType>(ut));
    const int s0 = __ffs(static_cast<int>(tb)) - 1;
    const MoeQ8_1* qbase = xq + (Single ? s0 * kMoeXqBlocks : 0);
    const typename GS::Head gh = GS::head(gt, gbase + static_cast<std::size_t>(b) * gbs);
    const typename US::Head uh = US::head(ut, ubase + static_cast<std::size_t>(b) * ubs);

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int g32 = 2 * t + q;
        const int qslot = b * 8 + g32;
        if constexpr (Single) {
            // Two independent decode chains (gate, up) in flight, one q8 block for both.
            WGroup wg;
            GS::load(gh, g32, wg);
            WGroup wu;
            US::load(uh, g32, wu);
            Q8Reg qr;
            load_q8_reg<GS::kMin || US::kMin>(qbase + qslot, qr);
            acc_g[0] += GS::dot(gh, wg, qr);
            acc_u[0] += US::dot(uh, wu, qr);
        } else {
            WGroup w;
            GS::load(gh, g32, w);
#pragma unroll 1
            for (int i = 0; i < N; ++i) {
                if ((tb & (1u << i)) == 0u) continue;
                Q8Reg qr;
                load_q8_reg<GS::kMin || US::kMin>(qbase + i * kMoeXqBlocks + qslot, qr);
                acc_g[i] += GS::dot(gh, w, qr);
            }
            US::load(uh, g32, w);
#pragma unroll 1
            for (int i = 0; i < N; ++i) {
                if ((tb & (1u << i)) == 0u) continue;
                Q8Reg qr;
                load_q8_reg<GS::kMin || US::kMin>(qbase + i * kMoeXqBlocks + qslot, qr);
                acc_u[i] += US::dot(uh, w, qr);
            }
        }
    }
}

// Row reduction: first the four group pairs of a superblock, then the eight superblocks.
template <int N>
__device__ __forceinline__ void up_reduce(float (&acc_g)[N], float (&acc_u)[N]) {
#pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            acc_g[i] += __shfl_xor(acc_g[i], o);
            acc_u[i] += __shfl_xor(acc_u[i], o);
        }
    }
}

template <class GS, class US>
__device__ __forceinline__ void moe_up_body(IqExperts experts,
                                            const std::int32_t* __restrict__ uniq,
                                            const std::uint64_t* __restrict__ uniq_mask,
                                            const std::int32_t* __restrict__ uniq_n,
                                            const MoeQ8_1* __restrict__ xq,
                                            std::uint16_t* __restrict__ act) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b    = lane >> 2;  // 256-value superblock of the row
    const int t    = lane & 3;   // group pair inside that superblock
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= *uniq_n) return;

    const std::uint64_t mw0 = uniq_mask[kMoeMaskWords * slot];
    const std::uint64_t mw1 = uniq_mask[kMoeMaskWords * slot + 1];
    const std::int32_t e = uniq[slot];

    // Which token rows of xq this expert's slot mask touches (one bit per token).
    unsigned tb = 0;
#pragma unroll
    for (int s = 0; s < kMoeMaxTokens; ++s) {
        tb |= (slot_mask_byte(mw0, mw1, s) != 0u) ? (1u << s) : 0u;
    }
    if (tb == 0u) return;

    const int row = static_cast<int>(blockIdx.x) * kUpRowsPerBlock + warp;
    const std::uint8_t* gbase =
        experts.gate + static_cast<std::size_t>(e) * experts.gate_expert_bytes +
        static_cast<std::size_t>(row) * experts.gate_row_bytes;
    const std::uint8_t* ubase =
        experts.up + static_cast<std::size_t>(e) * experts.up_expert_bytes +
        static_cast<std::size_t>(row) * experts.up_row_bytes;
    const std::uint32_t gt = static_cast<std::uint32_t>(experts.gate_type);
    const std::uint32_t ut = static_cast<std::uint32_t>(experts.up_type);

    // One active token (the common case at every M: 55 of 64 slots even at M = 8) gets a scalar
    // double-accumulator path; more than one uses the general predicated loop.
    if ((tb & (tb - 1u)) == 0u) {
        float acc_g[1] = {0.0f};
        float acc_u[1] = {0.0f};
        up_row<true, GS, US>(gbase, ubase, gt, ut, b, t, tb, xq, acc_g, acc_u);
        up_reduce<1>(acc_g, acc_u);
        if (lane != 0) return;
        const int s = __ffs(static_cast<int>(tb)) - 1;
        const std::uint16_t value = f32_to_bf16(silu(acc_g[0]) * acc_u[0]);
        std::uint32_t km = slot_mask_byte(mw0, mw1, s);
        while (km != 0u) {
            const int k = __ffs(static_cast<int>(km)) - 1;
            km &= km - 1u;
            act[(static_cast<std::size_t>(s) * kMoeTopK + k) * kMoeInter + row] = value;
        }
        return;
    }

    float acc_g[kMoeMaxTokens];
    float acc_u[kMoeMaxTokens];
#pragma unroll
    for (int s = 0; s < kMoeMaxTokens; ++s) {
        acc_g[s] = 0.0f;
        acc_u[s] = 0.0f;
    }
    up_row<false, GS, US>(gbase, ubase, gt, ut, b, t, tb, xq, acc_g, acc_u);
    up_reduce<kMoeMaxTokens>(acc_g, acc_u);
    if (lane != 0) return;
#pragma unroll
    for (int s = 0; s < kMoeMaxTokens; ++s) {
        if ((tb & (1u << s)) == 0u) continue;
        const std::uint16_t value = f32_to_bf16(silu(acc_g[s]) * acc_u[s]);
        std::uint32_t km = slot_mask_byte(mw0, mw1, s);
        while (km != 0u) {
            const int k = __ffs(static_cast<int>(km)) - 1;
            km &= km - 1u;
            act[(static_cast<std::size_t>(s) * kMoeTopK + k) * kMoeInter + row] = value;
        }
    }
}

template <QType GT, QType UT>
__global__ void __launch_bounds__(kUpWarps * 32) moe_up_kernel(
    IqExperts experts, const std::int32_t* __restrict__ uniq,
    const std::uint64_t* __restrict__ uniq_mask, const std::int32_t* __restrict__ uniq_n,
    const MoeQ8_1* __restrict__ xq, std::uint16_t* __restrict__ act) {
    moe_up_body<TypedStream<GT>, TypedStream<UT>>(experts, uniq, uniq_mask, uniq_n, xq, act);
}

__global__ void __launch_bounds__(kUpWarps * 32) moe_up_kernel_mixed(
    IqExperts experts, const std::int32_t* __restrict__ uniq,
    const std::uint64_t* __restrict__ uniq_mask, const std::int32_t* __restrict__ uniq_n,
    const MoeQ8_1* __restrict__ xq, std::uint16_t* __restrict__ act) {
    moe_up_body<RuntimeStream, RuntimeStream>(experts, uniq, uniq_mask, uniq_n, xq, act);
}

// ---------------------------------------------------------------------------------- down pass
// act (bf16) -> q8_1, exactly once per step: kDownAqBlocks blocks of 32 values.
__global__ void __launch_bounds__(256) moe_quant_act_kernel(
    const std::uint16_t* __restrict__ act, MoeQ8_1* __restrict__ aq, int nblocks) {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < nblocks;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        quantize_bf16_32(act + static_cast<std::size_t>(i) * 32, aq[i]);
    }
}

template <class DS>
__device__ __forceinline__ void moe_down_body(
    IqExperts experts, std::int32_t M, const float* __restrict__ wts,
    const MoeQ8_1* __restrict__ aq, const float* __restrict__ y_shared,
    const float* __restrict__ sh_gate, const float* __restrict__ inj, float* __restrict__ X,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n) {
    __shared__ float s_y[kMoeMaxTokens][kMoeTopK][kDownTile];
    static_assert(sizeof(s_y) <= 64 * 1024, "moe_down_decode LDS budget");

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    constexpr int kThreads = kDownWarps * 32;

    for (int i = tid; i < kMoeMaxTokens * kMoeTopK * kDownTile; i += kThreads) {
        reinterpret_cast<float*>(s_y)[i] = 0.0f;
    }
    __syncthreads();

    const int row    = lane / kDownLanesPerRow;  // 0..3 channel inside the warp's group of 4
    const int kslice = lane % kDownLanesPerRow;  // 0..7: 64 reduction values
    const int ch     = tile * kDownTile + (warp % kDownGroups) * 4 + row;
    const int dbs    = DS::kBytes != 0 ? DS::kBytes : block_bytes(static_cast<QType>(experts.down_type));
    const std::uint32_t dt = static_cast<std::uint32_t>(experts.down_type);
    const int U = *uniq_n;

    for (int base = 0; base < U; base += kDownPar) {
        const int u = base + warp / kDownGroups;
        float acc[kMoeMaxTokens];
#pragma unroll
        for (int s = 0; s < kMoeMaxTokens; ++s) acc[s] = 0.0f;
        const std::uint64_t mw0 = u < U ? uniq_mask[kMoeMaskWords * u] : 0ull;
        const std::uint64_t mw1 = u < U ? uniq_mask[kMoeMaskWords * u + 1] : 0ull;
        unsigned tb = 0;
#pragma unroll
        for (int s = 0; s < kMoeMaxTokens; ++s) {
            tb |= (slot_mask_byte(mw0, mw1, s) != 0u) ? (1u << s) : 0u;
        }
        if (u < U && tb != 0u) {
            const std::int32_t e = uniq[u];
            const std::uint8_t* rp =
                experts.down + static_cast<std::size_t>(e) * experts.down_expert_bytes +
                static_cast<std::size_t>(ch) * experts.down_row_bytes;
            const int g0 = 2 * kslice;
            if ((tb & (tb - 1u)) == 0u) {
                // One token on this expert (55..61 of 64 slots even at M = 8): no predicated
                // token loop, no inactive accumulators.
                const int s0 = __ffs(static_cast<int>(tb)) - 1;
                const int k0 = __ffs(static_cast<int>(slot_mask_byte(mw0, mw1, s0))) - 1;
                const MoeQ8_1* aqp = aq + (s0 * kMoeTopK + k0) * kMoeActBlocks;
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                    const int gq = g0 + gg;
                    const typename DS::Head dh =
                        DS::head(dt, rp + static_cast<std::size_t>(gq / 8) * dbs);
                    WGroup wd;
                    DS::load(dh, gq % 8, wd);
                    Q8Reg qr;
                    load_q8_reg<DS::kMin>(aqp + gq, qr);
                    acc[s0] += DS::dot(dh, wd, qr);
                }
            } else {
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                    const int gq = g0 + gg;
                    const typename DS::Head dh =
                        DS::head(dt, rp + static_cast<std::size_t>(gq / 8) * dbs);
                    WGroup wd;
                    DS::load(dh, gq % 8, wd);
#pragma unroll 1
                    for (int s = 0; s < kMoeMaxTokens; ++s) {
                        if ((tb & (1u << s)) == 0u) continue;
                        const std::uint32_t km = slot_mask_byte(mw0, mw1, s);
                        const int k = __ffs(static_cast<int>(km)) - 1;
                        Q8Reg qr;
                        load_q8_reg<DS::kMin>(aq + (s * kMoeTopK + k) * kMoeActBlocks + gq, qr);
                        acc[s] += DS::dot(dh, wd, qr);
                    }
                }
            }
        }
#pragma unroll
        for (int o = 1; o <= 4; o <<= 1) {
#pragma unroll
            for (int s = 0; s < kMoeMaxTokens; ++s) {
                if ((tb & (1u << s)) == 0u) continue;  // tb is warp uniform
                acc[s] += __shfl_xor(acc[s], o);
            }
        }
        if (u < U && kslice == 0) {
            const int c = (warp % kDownGroups) * 4 + row;
#pragma unroll
            for (int s = 0; s < kMoeMaxTokens; ++s) {
                if ((tb & (1u << s)) == 0u) continue;
                std::uint32_t km = slot_mask_byte(mw0, mw1, s);
                while (km != 0u) {
                    const int k = __ffs(static_cast<int>(km)) - 1;
                    km &= km - 1u;
                    s_y[s][k][c] = acc[s];
                }
            }
        }
    }
    __syncthreads();

    // Combine: sum_k wts * y_k + sigmoid(shared gate) * y_shared, then the 4-stream GR write.
    if (tid < kDownTile * kMoeMaxTokens) {
        const int c = tid % kDownTile;
        const int n = tid / kDownTile;
        if (n < M) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < kMoeTopK; ++k) acc = fmaf(wts[n * kMoeTopK + k], s_y[n][k][c], acc);
            const int channel = tile * kDownTile + c;
            if (y_shared != nullptr) acc += sh_gate[n] * y_shared[static_cast<std::size_t>(n) * kMoeHidden + channel];
            float* xb = X + static_cast<std::size_t>(n) * kMoeStreamHidden + channel;
            const float* ib = inj + static_cast<std::size_t>(n) * kMoeStreams;
#pragma unroll
            for (int s = 0; s < kMoeStreams; ++s) {
                xb[s * kMoeHidden] = fmaf(ib[s], acc, xb[s * kMoeHidden]);
            }
        }
    }
}

template <QType DT>
__global__ void __launch_bounds__(kDownWarps * 32) moe_down_kernel(
    IqExperts experts, std::int32_t M, const float* __restrict__ wts,
    const MoeQ8_1* __restrict__ aq, const float* __restrict__ y_shared,
    const float* __restrict__ sh_gate, const float* __restrict__ inj, float* __restrict__ X,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n) {
    moe_down_body<TypedStream<DT>>(experts, M, wts, aq, y_shared, sh_gate, inj, X, uniq,
                                   uniq_mask, uniq_n);
}

__global__ void __launch_bounds__(kDownWarps * 32) moe_down_kernel_mixed(
    IqExperts experts, std::int32_t M, const float* __restrict__ wts,
    const MoeQ8_1* __restrict__ aq, const float* __restrict__ y_shared,
    const float* __restrict__ sh_gate, const float* __restrict__ inj, float* __restrict__ X,
    const std::int32_t* __restrict__ uniq, const std::uint64_t* __restrict__ uniq_mask,
    const std::int32_t* __restrict__ uniq_n) {
    moe_down_body<RuntimeStream>(experts, M, wts, aq, y_shared, sh_gate, inj, X, uniq, uniq_mask,
                                 uniq_n);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

bool experts_ready(const IqExperts& e) {
    return e.gate != nullptr && e.up != nullptr && e.down != nullptr &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.gate_type)) &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.up_type)) &&
           moe_quant::supported_ggml_type(static_cast<std::uint32_t>(e.down_type)) &&
           e.gate_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.gate_type), kMoeHidden) &&
           e.up_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.up_type), kMoeHidden) &&
           e.down_row_bytes == moe_quant::row_bytes(static_cast<moe_quant::QType>(e.down_type), kMoeInter) &&
           e.gate_expert_bytes == static_cast<std::uint32_t>(kMoeInter) * e.gate_row_bytes &&
           e.up_expert_bytes == static_cast<std::uint32_t>(kMoeInter) * e.up_row_bytes &&
           e.down_expert_bytes == static_cast<std::uint32_t>(kMoeHidden) * e.down_row_bytes;
}

}  // namespace

// The down pass reads the once-quantized activations from a tail region of the decode workspace
// (right after `uniq_n`, which is the last declared field). `moe_decode_workspace_bytes()` and
// `make_moe_decode_workspace()` below are the only two places that know about it, so the public
// `MoeDecodeWorkspace` layout and every call site stay untouched.
namespace {
inline MoeQ8_1* decode_ws_aq(const MoeDecodeWorkspace& ws) {
    return reinterpret_cast<MoeQ8_1*>(reinterpret_cast<std::uint8_t*>(ws.uniq_n) + 256);
}
}  // namespace

std::size_t moe_decode_workspace_bytes() {
    auto up = [](std::size_t v) { return (v + 255) / 256 * 256; };
    std::size_t off = 0;
    off += up(sizeof(std::int32_t) * kMoeMaxTokens * kMoeTopK);   // idx
    off += up(sizeof(float) * kMoeMaxTokens * kMoeTopK);          // wts
    off += up(sizeof(std::uint16_t) * kMoeSlots * kMoeInter);     // act
    off += up(sizeof(float) * kMoeMaxTokens);                     // sh_gate
    off += up(sizeof(MoeQ8_1) * kMoeMaxTokens * kMoeXqBlocks);    // xq
    off += up(sizeof(std::int32_t) * kMoeSlots);                  // uniq
    off += up(sizeof(std::uint64_t) * kMoeSlots * kMoeMaskWords); // uniq_mask
    off += up(sizeof(std::int32_t));                              // uniq_n
    off += up(sizeof(MoeQ8_1) * kDownAqBlocks);                   // aq (down-pass q8_1 plane)
    return off;
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    auto up = [](std::size_t v) { return (v + 255) / 256 * 256; };
    MoeDecodeWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * kMoeMaxTokens * kMoeTopK);
    ws.wts = reinterpret_cast<float*>(p + off);
    off += up(sizeof(float) * kMoeMaxTokens * kMoeTopK);
    ws.act = reinterpret_cast<std::uint16_t*>(p + off);
    off += up(sizeof(std::uint16_t) * kMoeSlots * kMoeInter);
    ws.sh_gate = reinterpret_cast<float*>(p + off);
    off += up(sizeof(float) * kMoeMaxTokens);
    ws.xq = reinterpret_cast<MoeQ8_1*>(p + off);
    off += up(sizeof(MoeQ8_1) * kMoeMaxTokens * kMoeXqBlocks);
    ws.uniq = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t) * kMoeSlots);
    ws.uniq_mask = reinterpret_cast<std::uint64_t*>(p + off);
    off += up(sizeof(std::uint64_t) * kMoeSlots * kMoeMaskWords);
    ws.uniq_n = reinterpret_cast<std::int32_t*>(p + off);
    off += up(sizeof(std::int32_t));
    // off .. off + kDownAqBlocks: the `aq` plane, reachable through decode_ws_aq(ws).
    return ws;
}

void moe_up_decode(std::int32_t M, const IqExperts& experts, const MoeDecodeWorkspace& ws,
                   bool /*pdl*/, hipStream_t stream) {
    require(M >= 1 && M <= kMoeMaxTokens, "moe_up_decode: M must be in 1..16");
    require(experts_ready(experts), "moe_up_decode: expert binding is inconsistent");
    require(ws.act != nullptr && ws.xq != nullptr && ws.idx != nullptr && ws.uniq != nullptr &&
                ws.uniq_mask != nullptr && ws.uniq_n != nullptr,
            "moe_up_decode: null workspace");
    // uniq_n <= M * top_k: 64 blocks at M=8 (unchanged) and all 128 at M=16.
    const dim3 grid(kUpRowTiles, static_cast<unsigned>(M * kMoeTopK));
    const int threads = kUpWarps * 32;
    if (experts.gate_type == experts.up_type) {
        switch (static_cast<QType>(experts.gate_type)) {
#define QWR_MOE_UP_TYPED(T)                                                                    \
    case QType::T:                                                                             \
        moe_up_kernel<QType::T, QType::T>                                                      \
            <<<grid, threads, 0, stream>>>(experts, ws.uniq, ws.uniq_mask, ws.uniq_n, ws.xq,   \
                                           ws.act);                                            \
        return;
        QWR_MOE_UP_TYPED(IQ2_XXS)
        QWR_MOE_UP_TYPED(IQ2_XS)
        QWR_MOE_UP_TYPED(IQ2_S)
        QWR_MOE_UP_TYPED(IQ3_XXS)
        QWR_MOE_UP_TYPED(Q2_K)
        QWR_MOE_UP_TYPED(Q4_K)
#undef QWR_MOE_UP_TYPED
        default:
            break;
        }
    }
    moe_up_kernel_mixed<<<grid, threads, 0, stream>>>(experts, ws.uniq, ws.uniq_mask, ws.uniq_n,
                                                     ws.xq, ws.act);
}

void moe_down_combine_decode(std::int32_t M, const IqExperts& experts, const float* y_shared,
                             const float* inj, float* X, const MoeDecodeWorkspace& ws,
                             bool /*pdl*/, hipStream_t stream) {
    require(M >= 1 && M <= kMoeMaxTokens, "moe_down_combine_decode: M must be in 1..16");
    require(experts_ready(experts), "moe_down_combine_decode: expert binding is inconsistent");
    require(ws.act != nullptr && ws.wts != nullptr && ws.sh_gate != nullptr && inj != nullptr &&
                X != nullptr && ws.uniq != nullptr && ws.uniq_mask != nullptr &&
                ws.uniq_n != nullptr,
            "moe_down_combine_decode: null pointer");
    MoeQ8_1* aq = decode_ws_aq(ws);
    const int nq = M * kMoeTopK * kMoeActBlocks;
    moe_quant_act_kernel<<<(nq + 255) / 256, 256, 0, stream>>>(ws.act, aq, nq);

    const int threads = kDownWarps * 32;
    if (M <= kMoeMaxTokens) {
        switch (static_cast<QType>(experts.down_type)) {
#define QWR_MOE_DOWN_TYPED(T)                                                                  \
    case QType::T:                                                                             \
        moe_down_kernel<QType::T><<<kDownBlocks, threads, 0, stream>>>(                        \
            experts, M, ws.wts, aq, y_shared, ws.sh_gate, inj, X, ws.uniq, ws.uniq_mask,       \
            ws.uniq_n);                                                                        \
        return;
        QWR_MOE_DOWN_TYPED(IQ2_XXS)
        QWR_MOE_DOWN_TYPED(IQ2_XS)
        QWR_MOE_DOWN_TYPED(IQ2_S)
        QWR_MOE_DOWN_TYPED(IQ3_XXS)
        QWR_MOE_DOWN_TYPED(Q2_K)
        QWR_MOE_DOWN_TYPED(Q4_K)
#undef QWR_MOE_DOWN_TYPED
        default:
            break;
        }
    }
    moe_down_kernel_mixed<<<kDownBlocks, threads, 0, stream>>>(
        experts, M, ws.wts, aq, y_shared, ws.sh_gate, inj, X, ws.uniq, ws.uniq_mask, ws.uniq_n);
}

}  // namespace qwr::kernels
